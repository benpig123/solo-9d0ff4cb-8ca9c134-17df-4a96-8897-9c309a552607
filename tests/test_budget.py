"""工作区额度与分批计算自测。

覆盖：
- 额度按 24 字节/行领用、归还、峰值统计；
- 24 字节极限额度下长线分批算完，均值/缺陷/窗口数与参考实现一致；
- 单批额度不足时两条路径都分批，且每条三点暂存数组都不超额度；
- 余量够短线先拿时，短线可在长线算完前开算；
- 计划路径与失败回退直算并发共用一份额度；
- 计算报错也会归还额度；
- HTTP 快照暴露上限/当前领用/峰值。

运行：
    PYTHONPATH=. python -m unittest -v tests.test_budget
"""

from __future__ import annotations

import threading
import time
import unittest

import numpy as np

from app.budget import BYTES_PER_ROW, WorkspaceBudget
from app.planner import (
    STATUS_FALLBACK,
    PlanRegistry,
    build_plan,
    direct_means_batched,
    plan_means_batched,
)
from app.routes import create_app


def brute_force_means(x: np.ndarray) -> np.ndarray:
    n = x.size
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - 1)
        hi = min(n, i + 2)
        out[i] = x[lo:hi].mean()
    return out


class BudgetUnitTests(unittest.TestCase):
    def test_min_limit_is_one_row_24_bytes(self):
        self.assertEqual(BYTES_PER_ROW, 24)
        b = WorkspaceBudget(24)
        self.assertEqual(b.snapshot()["limit_bytes"], 24)
        with self.assertRaises(ValueError):
            WorkspaceBudget(23)

    def test_lease_and_release_accounting(self):
        b = WorkspaceBudget(5 * BYTES_PER_ROW)
        with b.lease_rows(5) as rows:
            self.assertEqual(rows, 5)
            self.assertEqual(b.used_bytes, 5 * BYTES_PER_ROW)
            self.assertEqual(b.peak_bytes, 5 * BYTES_PER_ROW)
        self.assertEqual(b.used_bytes, 0)
        # 峰值保留，不随归还回落
        self.assertEqual(b.peak_bytes, 5 * BYTES_PER_ROW)

    def test_partial_grant_when_insufficient(self):
        b = WorkspaceBudget(3 * BYTES_PER_ROW)
        with b.lease_rows(10) as rows:
            self.assertEqual(rows, 3)  # 只放得下 3 行
            self.assertEqual(b.used_bytes, 3 * BYTES_PER_ROW)
        self.assertEqual(b.used_bytes, 0)

    def test_release_on_exception(self):
        b = WorkspaceBudget(2 * BYTES_PER_ROW)
        with self.assertRaises(RuntimeError):
            with b.lease_rows(2):
                raise RuntimeError("boom")
        self.assertEqual(b.used_bytes, 0)

    def test_over_release_rejected(self):
        b = WorkspaceBudget(4 * BYTES_PER_ROW)
        with self.assertRaises(RuntimeError):
            b.release(1)

    def test_blocking_acquire_until_released(self):
        b = WorkspaceBudget(1 * BYTES_PER_ROW)
        got = threading.Event()
        with b.lease_rows(1):
            def worker():
                # 额度被占满，应阻塞到主线程释放
                with b.lease_rows(1):
                    got.set()
            t = threading.Thread(target=worker)
            t.start()
            self.assertFalse(got.wait(timeout=0.3))
        self.assertTrue(got.wait(timeout=2))
        t.join()
        self.assertEqual(b.used_bytes, 0)


class BatchingCorrectnessTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def _check(self, n: int, limit_rows: int):
        x = self.rng.integers(0, 1024, n).astype(np.float64)
        expected = brute_force_means(x)
        budget = WorkspaceBudget(limit_rows * BYTES_PER_ROW)

        # 直算路径
        means_d, batches_d = direct_means_batched(x, budget)
        np.testing.assert_allclose(means_d, expected)
        self.assertEqual(budget.used_bytes, 0)

        # 计划路径
        plan = build_plan(n)
        means_p, plan_w, direct_w, batches_p = plan_means_batched(x, plan, budget)
        np.testing.assert_allclose(means_p, expected)
        self.assertEqual(plan_w + direct_w, n)
        self.assertEqual(budget.used_bytes, 0)
        return batches_d, batches_p

    def test_24_byte_limit_long_line_batches_one_row_at_a_time(self):
        # 极限额度：每批只能 1 行，内部点 19998 个 → 19998 批
        n = 20000
        b_d, b_p = self._check(n, limit_rows=1)
        self.assertEqual(b_d, n - 2)
        self.assertEqual(b_p, n - 2)

    def test_various_lengths_and_limits(self):
        for n in (1, 2, 3, 4, 5, 17, 100, 999, 5000):
            for limit_rows in (1, 2, 7, 64):
                b_d, b_p = self._check(n, limit_rows)
                interior = max(0, n - 2)
                if interior:
                    # 批次数满足 ceil(interior / limit_rows)，且至少 1 批
                    self.assertGreaterEqual(b_d, (interior + limit_rows - 1) // limit_rows)
                    self.assertGreaterEqual(b_p, (interior + limit_rows - 1) // limit_rows)
                else:
                    self.assertEqual((b_d, b_p), (0, 0))

    def test_registry_inspect_under_24_bytes(self):
        reg = PlanRegistry(budget=WorkspaceBudget(24))
        x = self.rng.integers(0, 1024, 3000).astype(np.float64)
        r = reg.inspect(x, threshold=500.0)
        expected = brute_force_means(x)
        np.testing.assert_allclose(np.array(r["means"]), expected)
        self.assertEqual(
            r["defects"], np.flatnonzero(expected < 500.0).tolist()
        )
        self.assertEqual(r["window_count"], 3000)
        self.assertEqual(r["workspace_batches"], 2998)
        self.assertEqual(reg.budget.used_bytes, 0)
        self.assertEqual(reg.budget.peak_bytes, 24)

    def test_fallback_path_batches_under_small_budget(self):
        reg = PlanRegistry(budget=WorkspaceBudget(2 * BYTES_PER_ROW))
        x = np.arange(1000.0)
        r = reg.inspect(x, threshold=500.0, sim={"fail": True})
        self.assertEqual(r["plan_status"], STATUS_FALLBACK)
        self.assertEqual(r["direct_windows"], 1000)
        np.testing.assert_allclose(np.array(r["means"]), brute_force_means(x))
        # 998 个内部点、每批最多 2 行 → 499 批
        self.assertEqual(r["workspace_batches"], 499)
        self.assertEqual(reg.budget.used_bytes, 0)

    def test_peak_tracks_max_concurrent_hold(self):
        b = WorkspaceBudget(8 * BYTES_PER_ROW)
        reg = PlanRegistry(budget=b)
        x = np.arange(100.0)
        reg.inspect(x, 1.0)
        # 单批装 98 行的需求受 8 行上限约束，峰值即额度上限
        self.assertEqual(b.peak_bytes, 8 * BYTES_PER_ROW)
        self.assertEqual(b.used_bytes, 0)


class ConcurrencyTests(unittest.TestCase):
    def test_quota_never_exceeded_under_concurrency(self):
        # 4 条不同长度的线并发，额度仅 16 行；任何时刻领用都不得超限
        b = WorkspaceBudget(16 * BYTES_PER_ROW)
        reg = PlanRegistry(budget=b)
        rng = np.random.default_rng(11)
        lengths = [500, 1200, 777, 3000]
        errors = []

        def worker(n):
            try:
                x = rng.integers(0, 1024, n).astype(np.float64)
                r = reg.inspect(x, threshold=512.0)
                expected = brute_force_means(x)
                np.testing.assert_allclose(np.array(r["means"]), expected)
                self.assertEqual(r["window_count"], n)
            except BaseException as exc:  # noqa: BLE001 - 测试线程内收集
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(n,)) for n in lengths]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        self.assertEqual(errors, [])
        self.assertEqual(b.used_bytes, 0)
        self.assertLessEqual(b.peak_bytes, 16 * BYTES_PER_ROW)

    def test_short_line_starts_before_long_line_finishes(self):
        # 24 字节额度：长线每批一行、需要大量批次；
        # 短线在长线释放出额度的间隙应能插进来先跑完。
        # 用带领用延迟的预算模拟真实扫描节奏，避免纯 NumPy 计算过快、
        # 长线在短线启动前就跑完（测不到交错）。
        class SlowBudget(WorkspaceBudget):
            def acquire_rows(self, wanted_rows, *, reacquire=False):  # type: ignore[override]
                rows = super().acquire_rows(wanted_rows, reacquire=reacquire)
                time.sleep(0.002)
                return rows

        b = SlowBudget(BYTES_PER_ROW)
        reg = PlanRegistry(budget=b)
        order = []
        order_lock = threading.Lock()
        long_n = 2000
        short_n = 10

        def long_worker():
            with order_lock:
                order.append("long_start")
            reg.inspect(np.arange(float(long_n)), 1.0)
            with order_lock:
                order.append("long_end")

        def short_worker():
            # 等长线先占住额度进入分批循环
            time.sleep(0.15)
            with order_lock:
                order.append("short_start")
            reg.inspect(np.arange(float(short_n)) + 100, 1.0)
            with order_lock:
                order.append("short_end")

        t_long = threading.Thread(target=long_worker)
        t_short = threading.Thread(target=short_worker)
        t_long.start()
        t_short.start()
        t_short.join(timeout=15)
        t_long.join(timeout=30)

        self.assertIn("short_start", order)
        self.assertLess(order.index("short_end"), order.index("long_end"))
        self.assertEqual(b.used_bytes, 0)

    def test_plan_and_fallback_paths_share_budget_concurrently(self):
        # 两条路径同时跑：一条正常走计划，一条失败回退直算
        b = WorkspaceBudget(4 * BYTES_PER_ROW)
        reg = PlanRegistry(budget=b)
        results = {}

        def plan_path():
            x = np.arange(2000.0)
            results["plan"] = reg.inspect(x, threshold=1000.0)

        def fallback_path():
            time.sleep(0.05)
            x = np.arange(1500.0) + 0.5
            results["fallback"] = reg.inspect(
                x, threshold=1000.0, sim={"fail": True}
            )

        t1 = threading.Thread(target=plan_path)
        t2 = threading.Thread(target=fallback_path)
        t1.start()
        t2.start()
        t1.join(timeout=30)
        t2.join(timeout=30)

        self.assertEqual(set(results), {"plan", "fallback"})
        rp, rf = results["plan"], results["fallback"]
        np.testing.assert_allclose(
            np.array(rp["means"]), brute_force_means(np.arange(2000.0))
        )
        np.testing.assert_allclose(
            np.array(rf["means"]),
            brute_force_means(np.arange(1500.0) + 0.5),
        )
        self.assertEqual(rf["plan_status"], STATUS_FALLBACK)
        self.assertEqual(rp["window_count"], 2000)
        self.assertEqual(rf["window_count"], 1500)
        self.assertEqual(b.used_bytes, 0)
        self.assertLessEqual(b.peak_bytes, 4 * BYTES_PER_ROW)

    def test_error_during_computation_releases_quota(self):
        b = WorkspaceBudget(2 * BYTES_PER_ROW)
        reg = PlanRegistry(budget=b)
        plan = build_plan(10)
        x = np.arange(10.0)

        # 用一个会在分批中途抛错的预算：第二次领用直接报错
        class FailingBudget(WorkspaceBudget):
            def __init__(self):
                super().__init__(2 * BYTES_PER_ROW)
                self.calls = 0

            def acquire_rows(self, wanted_rows, *, reacquire=False):  # type: ignore[override]
                self.calls += 1
                if self.calls >= 2:
                    raise RuntimeError("simulated budget failure")
                return super().acquire_rows(wanted_rows, reacquire=reacquire)

        failing = FailingBudget()
        with self.assertRaises(RuntimeError):
            plan_means_batched(x, plan, failing)
        # 首批领用的额度必须已归还
        self.assertEqual(failing.used_bytes, 0)
        # 原注册表预算未受影响、仍可正常使用
        r = reg.inspect(x, 1.0)
        self.assertEqual(r["window_count"], 10)
        self.assertEqual(b.used_bytes, 0)


class HttpWorkspaceTests(unittest.TestCase):
    def setUp(self):
        app = create_app()
        app.testing = True
        self.client = app.test_client()
        self.client.post("/api/reset")

    def test_workspace_snapshot_exposed(self):
        snap = self.client.get("/api/plans").get_json()
        ws = snap["workspace"]
        for key in (
            "limit_bytes",
            "used_bytes",
            "peak_bytes",
            "available_bytes",
            "waiter_count",
            "bytes_per_row",
        ):
            self.assertIn(key, ws)
        self.assertEqual(ws["used_bytes"], 0)
        self.assertEqual(ws["bytes_per_row"], 24)

    def test_inspect_reports_batches_and_page_renders(self):
        payload = {"pixels": [200, 180, 90, 160, 170, 50, 190], "threshold": 120}
        r = self.client.post("/api/inspect", json=payload).get_json()
        self.assertIn("workspace_batches", r)
        page = self.client.get("/").get_data(as_text=True)
        self.assertIn("三点像素工作区额度", page)
        self.assertIn("字节上限", page)
        self.assertIn("启动以来峰值", page)
        # 跑完后当前领用归零
        ws = self.client.get("/api/plans").get_json()["workspace"]
        self.assertEqual(ws["used_bytes"], 0)
        self.assertGreaterEqual(ws["peak_bytes"], 24)


if __name__ == "__main__":
    unittest.main(verbosity=2)
