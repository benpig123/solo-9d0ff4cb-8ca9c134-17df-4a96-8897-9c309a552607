"""取样计划注册表与三点窗口均值计算。

业务背景
--------
线扫相机换规格后每行像素长度不一。质检规则：对一行像素逐点取
「自身 + 左右邻点」的均值，两端只统计实际存在的像素（窗口长度
分别为 2，单行时为 1），均值低于阈值即判为缺陷点。

取样计划（Plan）
----------------
对基准长度 L 预生成内部点（i=1..L-2）的三点索引数组，形状
(L-2, 3)。重复出现相同长度时直接复用；开启长度容差后，相近的
较短长度可共用同一份计划（取其前 n-2 行索引，边界窗口直算）。

并发模型
--------
- 每个缺失长度同一时刻只允许一个生成者（single-flight），其余
  请求在 Event 上等待；
- 已有可用计划（精确命中或容差共用）的请求不加等待、照常完成；
- 模拟生成失败时，等待该计划的所有请求回退为 NumPy 直接计算，
  已缓存的其他计划不受影响、继续可用。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np

# 计划状态：新建 / 复用 / 回退（直接计算）
STATUS_CREATED = "created"
STATUS_REUSED = "reused"
STATUS_FALLBACK = "fallback"


@dataclass(frozen=True)
class Plan:
    """一份取样计划：基准长度与内部点三点索引。"""

    length: int
    # 第 k 行对应位置 k+1 的窗口 [k, k+1, k+2]
    interior_indices: np.ndarray


def build_plan(length: int) -> Plan:
    """为指定长度生成取样计划。"""
    if length < 1:
        raise ValueError("plan length must be >= 1")
    if length >= 3:
        interior_indices = np.column_stack(
            (
                np.arange(0, length - 2, dtype=np.intp),
                np.arange(1, length - 1, dtype=np.intp),
                np.arange(2, length, dtype=np.intp),
            )
        )
    else:
        # 长度 1/2 没有内部三点窗口，只保留空数组占位
        interior_indices = np.empty((0, 3), dtype=np.intp)
    return Plan(length=length, interior_indices=interior_indices)


def direct_means(x: np.ndarray) -> np.ndarray:
    """无计划时的 NumPy 直接计算（回退路径）。"""
    n = x.size
    if n == 1:
        return x.astype(np.float64).copy()
    if n == 2:
        return np.array([x.mean(), x.mean()], dtype=np.float64)
    # 内部点：x[i-1], x[i], x[i+1] 三组切片堆叠后逐行求均值
    interior = np.stack((x[:-2], x[1:-1], x[2:]), axis=1).mean(axis=1)
    return np.concatenate(
        ([x[:2].mean()], interior, [x[-2:].mean()])
    )


def plan_means(x: np.ndarray, plan: Plan) -> tuple[np.ndarray, int, int]:
    """按计划计算窗口均值。

    返回 (均值数组, 走计划的窗口数, 直接计算的窗口数)。
    目标长度 n 小于计划基准长度时，只取前 n-2 行内部索引
    （其索引上界为 n-1，不会越界），两个边界窗口直算。
    """
    n = x.size
    if n == 1:
        return x.astype(np.float64).copy(), 0, 1
    if n == 2:
        m = x.mean()
        return np.array([m, m], dtype=np.float64), 0, 2

    used = plan.interior_indices[: n - 2]
    if used.size and used.max() >= n:  # 防御性校验，理论不会触发
        raise RuntimeError("shared plan index out of target line range")
    interior = x[used].mean(axis=1)
    means = np.concatenate(
        ([x[:2].mean()], interior, [x[-2:].mean()])
    )
    plan_windows = int(used.shape[0])
    return means, plan_windows, n - plan_windows


class PlanRegistry:
    """线程安全的取样计划注册表。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._plans: dict[int, Plan] = {}
        self._inflight: dict[int, threading.Event] = {}
        # 模拟参数：生成延迟毫秒、是否模拟失败、相近长度共用容差
        self._delay_ms = 0
        self._fail = False
        self._share_tolerance = 0
        self._stats = {
            "created": 0,
            "reused_exact": 0,
            "reused_shared": 0,
            "fallback": 0,
            "generations_failed": 0,
        }

    # ------------------------------------------------------------------ 设置
    def update_settings(
        self,
        delay_ms: int | None = None,
        fail: bool | None = None,
        share_tolerance: int | None = None,
    ) -> dict:
        with self._lock:
            if delay_ms is not None:
                self._delay_ms = max(0, int(delay_ms))
            if fail is not None:
                self._fail = bool(fail)
            if share_tolerance is not None:
                self._share_tolerance = max(0, int(share_tolerance))
            return self._settings_snapshot_locked()

    def _effective_settings_locked(self, sim: dict | None) -> tuple[int, bool, int]:
        """合并全局设置与单次请求覆盖（覆盖项仅本次调用生效）。"""
        delay_ms = self._delay_ms
        fail = self._fail
        tolerance = self._share_tolerance
        if sim:
            if sim.get("delay_ms") is not None:
                delay_ms = max(0, int(sim["delay_ms"]))
            if sim.get("fail") is not None:
                fail = bool(sim["fail"])
            if sim.get("share_tolerance") is not None:
                tolerance = max(0, int(sim["share_tolerance"]))
        return delay_ms, fail, tolerance

    def _settings_snapshot_locked(self) -> dict:
        return {
            "delay_ms": self._delay_ms,
            "fail": self._fail,
            "share_tolerance": self._share_tolerance,
        }

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "settings": self._settings_snapshot_locked(),
                "plan_lengths": sorted(self._plans),
                "inflight_lengths": sorted(self._inflight),
                "stats": dict(self._stats),
            }

    def reset(self) -> None:
        with self._lock:
            self._plans.clear()
            self._inflight.clear()
            for key in self._stats:
                self._stats[key] = 0

    # -------------------------------------------------------------- 计划查找
    def _find_plan_locked(
        self, n: int, tolerance: int
    ) -> tuple[Plan | None, bool]:
        """精确命中优先；否则在容差范围内找最小的可用长计划。"""
        plan = self._plans.get(n)
        if plan is not None:
            return plan, False
        if tolerance > 0 and self._plans:
            candidates = [L for L in self._plans if n <= L <= n + tolerance]
            if candidates:
                base = min(candidates)
                return self._plans[base], True
        return None, False

    # -------------------------------------------------------------- 获取计划
    def acquire(
        self, n: int, sim: dict | None = None
    ) -> tuple[Plan | None, str, bool, int | None]:
        """返回 (计划或None, 状态, 是否近似共用, 基准长度或None)。

        sim 中的 delay_ms / fail / share_tolerance 仅本次调用生效，
        不修改注册表的全局设置。
        """
        with self._lock:
            _delay_ms, _fail, tolerance = self._effective_settings_locked(sim)
            plan, shared = self._find_plan_locked(n, tolerance)
            if plan is not None:
                self._count_reuse_locked(shared)
                return plan, STATUS_REUSED, shared, plan.length

            event = self._inflight.get(n)
            if event is None:
                event = threading.Event()
                self._inflight[n] = event
                leader = True
            else:
                leader = False

        if not leader:
            # 等待同长度的唯一生成者，期间不持锁、不阻塞其他长度
            event.wait()
            with self._lock:
                _d, _f, tolerance = self._effective_settings_locked(sim)
                plan, shared = self._find_plan_locked(n, tolerance)
                if plan is not None:
                    self._count_reuse_locked(shared)
                    return plan, STATUS_REUSED, shared, plan.length
                # 生成失败：回退直算
                self._stats["fallback"] += 1
                return None, STATUS_FALLBACK, False, None

        # 唯一生成者：读快照后在锁外模拟耗时，避免阻塞其他请求
        with self._lock:
            delay_ms, fail, _tolerance = self._effective_settings_locked(sim)
        if delay_ms:
            time.sleep(delay_ms / 1000.0)

        if fail:
            with self._lock:
                self._inflight.pop(n, None)
                self._stats["generations_failed"] += 1
            event.set()
            with self._lock:
                self._stats["fallback"] += 1
            return None, STATUS_FALLBACK, False, None

        plan = build_plan(n)
        with self._lock:
            self._plans[n] = plan
            self._inflight.pop(n, None)
            self._stats["created"] += 1
        event.set()
        return plan, STATUS_CREATED, False, n

    def _count_reuse_locked(self, shared: bool) -> None:
        if shared:
            self._stats["reused_shared"] += 1
        else:
            self._stats["reused_exact"] += 1

    # -------------------------------------------------------------- 完整质检
    def inspect(self, pixels: np.ndarray, threshold: float, sim: dict | None = None) -> dict:
        x = np.asarray(pixels, dtype=np.float64)
        n = x.size
        plan, status, shared, base_length = self.acquire(n, sim)

        if plan is None:
            means = direct_means(x)
            plan_windows, direct_windows = 0, n
        else:
            means, plan_windows, direct_windows = plan_means(x, plan)

        defects = np.flatnonzero(means < threshold).tolist()
        return {
            "length": n,
            "threshold": float(threshold),
            "means": [round(float(v), 6) for v in means.tolist()],
            "defects": [int(i) for i in defects],
            "defect_count": len(defects),
            "window_count": n,
            "plan_windows": plan_windows,
            "direct_windows": direct_windows,
            "plan_status": status,
            "shared": shared,
            "base_length": base_length,
        }
