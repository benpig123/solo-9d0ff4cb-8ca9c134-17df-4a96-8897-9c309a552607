"""质检逻辑自测：长短线、计划复用/共用、并发、生成失败、HTTP 接口。

运行：
    PYTHONPATH=. python -m unittest -v
"""

from __future__ import annotations

import threading
import unittest

import numpy as np

from app.planner import (
    STATUS_CREATED,
    STATUS_FALLBACK,
    STATUS_REUSED,
    PlanRegistry,
    build_plan,
    direct_means,
    plan_means,
)
from app.routes import create_app


def brute_force_means(x: np.ndarray) -> np.ndarray:
    """最直白的参考实现，用于校验向量化计算。"""
    n = x.size
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - 1)
        hi = min(n, i + 2)  # 切片上界，含 i+1
        out[i] = x[lo:hi].mean()
    return out


class CorrectnessTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)

    def test_direct_means_matches_brute_force(self):
        for n in (1, 2, 3, 4, 5, 17, 100, 999):
            x = self.rng.integers(0, 256, n).astype(np.float64)
            np.testing.assert_allclose(direct_means(x), brute_force_means(x))

    def test_plan_means_matches_brute_force_exact_and_shared(self):
        x = self.rng.integers(0, 256, 10).astype(np.float64)
        plan = build_plan(10)
        means, plan_w, direct_w = plan_means(x, plan)
        np.testing.assert_allclose(means, brute_force_means(x))
        self.assertEqual((plan_w, direct_w), (8, 2))

        # 用长度 10 的计划处理长度 7、8、9 的短线（容差共用）
        for n in (7, 8, 9):
            means, plan_w, direct_w = plan_means(x[:n], plan)
            np.testing.assert_allclose(means, brute_force_means(x[:n]))
            self.assertEqual((plan_w, direct_w), (n - 2, 2))

    def test_long_line_20000(self):
        x = self.rng.integers(0, 1024, 20000).astype(np.float64)
        reg = PlanRegistry()
        r = reg.inspect(x, threshold=500.0)
        self.assertEqual(r["length"], 20000)
        self.assertEqual(r["plan_windows"], 19998)
        self.assertEqual(r["direct_windows"], 2)
        expected = brute_force_means(x)
        np.testing.assert_allclose(np.array(r["means"]), expected)
        self.assertEqual(
            r["defects"], np.flatnonzero(expected < 500.0).tolist()
        )

    def test_per_request_sim_overrides(self):
        reg = PlanRegistry()
        # 单次失败：回退，且不产生计划、不改变全局开关
        r_fail = reg.inspect(np.arange(5.0), 2.0, sim={"fail": True})
        self.assertEqual(r_fail["plan_status"], STATUS_FALLBACK)
        self.assertEqual(reg.snapshot()["plan_lengths"], [])
        self.assertFalse(reg.snapshot()["settings"]["fail"])
        # 单次延迟：应实际等待
        import time as _time

        t0 = _time.perf_counter()
        reg.inspect(np.arange(5.0), 2.0, sim={"delay_ms": 200})
        self.assertGreaterEqual(_time.perf_counter() - t0, 0.18)
        self.assertEqual(reg.snapshot()["settings"]["delay_ms"], 0)
        # 单次容差：长度 4 共用长度 5 的计划
        r_shared = reg.inspect(np.arange(4.0), 2.0, sim={"share_tolerance": 1})
        self.assertEqual(r_shared["plan_status"], STATUS_REUSED)
        self.assertTrue(r_shared["shared"])
        self.assertEqual(r_shared["base_length"], 5)
        self.assertEqual(reg.snapshot()["settings"]["share_tolerance"], 0)

    def test_short_lines_1_and_2(self):
        x1 = np.array([42.0])
        np.testing.assert_allclose(direct_means(x1), [42.0])
        plan1 = build_plan(1)
        means, plan_w, direct_w = plan_means(x1, plan1)
        np.testing.assert_allclose(means, [42.0])
        self.assertEqual((plan_w, direct_w), (0, 1))

        x2 = np.array([10.0, 20.0])
        plan2 = build_plan(2)
        means, plan_w, direct_w = plan_means(x2, plan2)
        np.testing.assert_allclose(means, [15.0, 15.0])
        self.assertEqual((plan_w, direct_w), (0, 2))

    def test_defect_positions_manual_case(self):
        # 手算：x = [200,180,90,160,170,50,190]
        # 均值: 190, 156.67, 143.33, 140, 126.67, 136.67, 120
        # 阈值 150 → 低于阈值的下标为 2,3,4,5,6
        x = np.array([200, 180, 90, 160, 170, 50, 190], dtype=float)
        reg = PlanRegistry()
        result = reg.inspect(x, threshold=150.0)
        self.assertEqual(result["defects"], [2, 3, 4, 5, 6])
        self.assertEqual(result["window_count"], 7)
        self.assertEqual(result["plan_status"], STATUS_CREATED)
        self.assertEqual(result["plan_windows"] + result["direct_windows"], 7)

        # 再来一次同长度：复用，缺陷一致
        result2 = reg.inspect(x, threshold=150.0)
        self.assertEqual(result2["plan_status"], STATUS_REUSED)
        self.assertFalse(result2["shared"])
        self.assertEqual(result2["defects"], [2, 3, 4, 5, 6])


class ReuseAndShareTests(unittest.TestCase):
    def test_exact_reuse(self):
        reg = PlanRegistry()
        r1 = reg.inspect(np.arange(6.0), 3.0)
        r2 = reg.inspect(np.arange(6.0) + 1, 3.0)
        self.assertEqual(r1["plan_status"], STATUS_CREATED)
        self.assertEqual(r2["plan_status"], STATUS_REUSED)
        self.assertFalse(r2["shared"])
        self.assertEqual(reg.snapshot()["plan_lengths"], [6])

    def test_shared_plan_within_tolerance(self):
        reg = PlanRegistry()
        reg.update_settings(share_tolerance=3)
        reg.inspect(np.arange(10.0), 3.0)  # 先建长度 10 的计划

        r = reg.inspect(np.arange(8.0), 3.0)  # 8 与 10 相差 2 ≤ 3
        self.assertEqual(r["plan_status"], STATUS_REUSED)
        self.assertTrue(r["shared"])
        self.assertEqual(r["base_length"], 10)
        self.assertEqual(r["plan_windows"], 6)
        self.assertEqual(r["direct_windows"], 2)
        # 没有为长度 8 新建计划
        self.assertEqual(reg.snapshot()["plan_lengths"], [10])

    def test_out_of_tolerance_generates_new_plan(self):
        reg = PlanRegistry()
        reg.update_settings(share_tolerance=1)
        reg.inspect(np.arange(10.0), 3.0)
        r = reg.inspect(np.arange(8.0), 3.0)  # 相差 2 > 1
        self.assertEqual(r["plan_status"], STATUS_CREATED)
        self.assertEqual(r["base_length"], 8)

    def test_exact_hit_preferred_over_shared(self):
        reg = PlanRegistry()
        # 先在容差关闭时建长度 8 的精确计划
        reg.inspect(np.arange(8.0), 3.0)
        # 再开启容差建长度 10；此时 8 同时有精确计划和可共用的 10 号计划
        reg.update_settings(share_tolerance=5)
        reg.inspect(np.arange(10.0), 3.0)
        self.assertEqual(reg.snapshot()["plan_lengths"], [8, 10])
        r = reg.inspect(np.arange(8.0) + 2, 3.0)
        self.assertEqual(r["plan_status"], STATUS_REUSED)
        self.assertFalse(r["shared"])
        self.assertEqual(r["base_length"], 8)


class ConcurrencyTests(unittest.TestCase):
    def test_single_flight_generates_only_once(self):
        reg = PlanRegistry()
        reg.update_settings(delay_ms=300)
        n_threads = 12
        results = [None] * n_threads
        barrier = threading.Barrier(n_threads)

        def worker(i):
            barrier.wait()
            results[i] = reg.inspect(np.arange(50.0), 10.0)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        statuses = [r["plan_status"] for r in results]
        self.assertEqual(statuses.count(STATUS_CREATED), 1)
        self.assertEqual(statuses.count(STATUS_REUSED), n_threads - 1)
        self.assertEqual(reg.snapshot()["stats"]["created"], 1)
        self.assertEqual(reg.snapshot()["plan_lengths"], [50])

    def test_existing_plan_requests_do_not_wait(self):
        reg = PlanRegistry()
        reg.update_settings(delay_ms=500)
        reg.inspect(np.arange(20.0), 5.0)  # 预热长度 20

        events = []

        def slow_new_length():
            # 长度 30 缺失，触发慢生成
            events.append(("start30", threading.get_ident()))
            reg.inspect(np.arange(30.0), 5.0)
            events.append(("end30", threading.get_ident()))

        def fast_existing():
            events.append(("start20", threading.get_ident()))
            r = reg.inspect(np.arange(20.0), 5.0)
            events.append(("end20", threading.get_ident()))
            self.assertEqual(r["plan_status"], STATUS_REUSED)

        t_slow = threading.Thread(target=slow_new_length)
        t_fast = threading.Thread(target=fast_existing)
        t_slow.start()
        # 让慢请求先进入生成
        threading.Event().wait(0.1)
        t_fast.start()
        t_fast.join(timeout=5)
        t_slow.join(timeout=10)

        # 快请求必须在慢请求结束前完成
        end20 = next(i for i, e in enumerate(events) if e[0] == "end20")
        end30 = next(i for i, e in enumerate(events) if e[0] == "end30")
        self.assertLess(end20, end30)

    def test_different_lengths_generate_in_parallel(self):
        reg = PlanRegistry()
        reg.update_settings(delay_ms=300)
        done = []
        lock = threading.Lock()

        def worker(n):
            reg.inspect(np.arange(float(n)), 1.0)
            with lock:
                done.append(n)

        threads = [threading.Thread(target=worker, args=(n,)) for n in (41, 42, 43)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        self.assertEqual(sorted(done), [41, 42, 43])
        self.assertEqual(reg.snapshot()["stats"]["created"], 3)


class FailureTests(unittest.TestCase):
    def test_failure_falls_back_direct(self):
        reg = PlanRegistry()
        reg.update_settings(fail=True)
        r = reg.inspect(np.arange(12.0), 5.0)
        self.assertEqual(r["plan_status"], STATUS_FALLBACK)
        self.assertEqual(r["plan_windows"], 0)
        self.assertEqual(r["direct_windows"], 12)
        np.testing.assert_allclose(r["means"], brute_force_means(np.arange(12.0)))
        self.assertEqual(reg.snapshot()["plan_lengths"], [])

    def test_waiters_fall_back_when_leader_fails(self):
        reg = PlanRegistry()
        reg.update_settings(delay_ms=300, fail=True)
        n_threads = 8
        results = [None] * n_threads
        barrier = threading.Barrier(n_threads)

        def worker(i):
            barrier.wait()
            results[i] = reg.inspect(np.arange(25.0), 5.0)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        self.assertTrue(all(r["plan_status"] == STATUS_FALLBACK for r in results))
        stats = reg.snapshot()["stats"]
        self.assertEqual(stats["generations_failed"], 1)
        self.assertEqual(stats["fallback"], n_threads)

    def test_existing_plan_still_usable_under_fail_mode(self):
        reg = PlanRegistry()
        reg.inspect(np.arange(9.0), 3.0)  # 先建好长度 9
        reg.update_settings(fail=True)
        r = reg.inspect(np.arange(9.0) + 4, 3.0)
        self.assertEqual(r["plan_status"], STATUS_REUSED)
        self.assertEqual(reg.snapshot()["stats"]["generations_failed"], 0)

    def test_recover_after_fail_toggle_off(self):
        reg = PlanRegistry()
        reg.update_settings(fail=True)
        r_fail = reg.inspect(np.arange(7.0), 3.0)
        self.assertEqual(r_fail["plan_status"], STATUS_FALLBACK)
        reg.update_settings(fail=False)
        r_ok = reg.inspect(np.arange(7.0), 3.0)
        self.assertEqual(r_ok["plan_status"], STATUS_CREATED)
        r_reuse = reg.inspect(np.arange(7.0), 3.0)
        self.assertEqual(r_reuse["plan_status"], STATUS_REUSED)


class HttpApiTests(unittest.TestCase):
    def setUp(self):
        app = create_app()
        app.testing = True
        self.client = app.test_client()
        self.client.post("/api/reset")

    def test_inspect_ok_and_reuse(self):
        payload = {"pixels": [200, 180, 90, 160, 170, 50, 190], "threshold": 120}
        r1 = self.client.post("/api/inspect", json=payload)
        self.assertEqual(r1.status_code, 200)
        body1 = r1.get_json()
        self.assertEqual(body1["plan_status"], STATUS_CREATED)
        self.assertEqual(body1["defect_count"], len(body1["defects"]))

        r2 = self.client.post("/api/inspect", json=payload)
        self.assertEqual(r2.get_json()["plan_status"], STATUS_REUSED)

    def test_validation_errors(self):
        self.assertEqual(
            self.client.post("/api/inspect", json={"pixels": [], "threshold": 1}).status_code,
            400,
        )
        self.assertEqual(
            self.client.post(
                "/api/inspect", json={"pixels": [1, "x"], "threshold": 1}
            ).status_code,
            400,
        )
        self.assertEqual(
            self.client.post(
                "/api/inspect", json={"pixels": [1, 2], "threshold": "bad"}
            ).status_code,
            400,
        )
        self.assertEqual(
            self.client.post(
                "/api/inspect", json={"pixels": [float("nan")], "threshold": 1}
            ).status_code,
            400,
        )

    def test_per_request_fail_override_does_not_change_globals(self):
        before = self.client.get("/api/plans").get_json()["settings"]
        r = self.client.post(
            "/api/inspect",
            json={"pixels": [1.0, 2.0, 3.0], "threshold": 9, "fail": True},
        )
        self.assertEqual(r.get_json()["plan_status"], STATUS_FALLBACK)
        after = self.client.get("/api/plans").get_json()["settings"]
        self.assertEqual(before, after)

        # 全局失败开关仍关闭，下次新建应成功
        r2 = self.client.post(
            "/api/inspect", json={"pixels": [1.0, 2.0, 3.0], "threshold": 9}
        )
        self.assertEqual(r2.get_json()["plan_status"], STATUS_CREATED)

    def test_settings_plans_reset_endpoints(self):
        r = self.client.post(
            "/api/settings", json={"delay_ms": 120, "fail": True, "share_tolerance": 2}
        )
        self.assertEqual(r.status_code, 200)
        snap = self.client.get("/api/plans").get_json()
        self.assertEqual(
            snap["settings"],
            {"delay_ms": 120, "fail": True, "share_tolerance": 2},
        )
        r2 = self.client.post("/api/reset")
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.get_json()["state"]["plan_lengths"], [])

    def test_index_renders(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("线扫相机质检试跑页", r.get_data(as_text=True))


if __name__ == "__main__":
    unittest.main(verbosity=2)
