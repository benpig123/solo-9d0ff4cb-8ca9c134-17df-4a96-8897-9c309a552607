"""三点像素暂存工作区的字节额度（线程安全）。

背景
----
多条长扫描线可能同时试跑。无论走「取样计划」还是「生成失败后的
直算」，窗口均值计算都要把三点像素叠成形状 (k, 3) 的 float64
临时 NumPy 数组。每条线各自开一个全长临时数组，并发时内存随
扫描线条数线性放大。

做法
----
所有计算路径共用一份字节额度（WorkspaceBudget）：

- 每条三点窗口行固定占 ``3 * 8 = 24`` 字节（float64），额度按
  ``24 字节`` 为一个最小单位领用；
- 单条线一次性领用不下时，按能放下的最大行数分批计算，批与批
  之间归还再领用；
- 额度被占满时调用方阻塞等待；为避免新到的长线反复插队饿死
  排队者，存在等待者时每轮最多只放行一行（24 字节）；
- 因此额度低至 24 字节也能跑完任意长度的线，只是批次变多；
- 计算结束或抛错都通过 ``release`` / ``lease_rows`` 上下文
  管理器归还额度；
- 另记录进程启动以来的领用峰值，便于页面展示。

额度只计「暂存三点像素的 NumPy 数组」本身（``arr.nbytes``）；
取样计划里的整数索引数组属于可复用缓存，不计入工作区。
"""

from __future__ import annotations

import threading
from contextlib import contextmanager

import numpy as np

# 一行三点窗口：3 个 float64 像素
BYTES_PER_ROW = 3 * np.dtype(np.float64).itemsize  # 24


class WorkspaceBudget:
    """全进程共用的三点像素工作区额度。"""

    def __init__(self, limit_bytes: int) -> None:
        limit_bytes = int(limit_bytes)
        if limit_bytes < BYTES_PER_ROW:
            raise ValueError(
                f"工作区额度至少需要 {BYTES_PER_ROW} 字节（一行三点 float64），"
                f"当前仅 {limit_bytes} 字节"
            )
        self._limit = limit_bytes
        self._used = 0
        self._peak = 0
        # 等待额度的调用方数量：非 0 时新领用每轮最多放行一行，
        # 防止新到的长批次抢走余量、饿死等待中的短线。
        self._waiters = 0
        # 分批循环中「释放后重新领用」的等待者数量。重领者必须给
        # 新请求让路，否则释放-立即重领会在等待者被唤醒前抢回额度，
        # 造成短线饥饿；重领者之间不互相让路，避免活锁。
        self._reacquire_waiters = 0
        self._cond = threading.Condition()

    # ------------------------------------------------------------------ 只读
    @property
    def limit_bytes(self) -> int:
        return self._limit

    @property
    def used_bytes(self) -> int:
        with self._cond:
            return self._used

    @property
    def peak_bytes(self) -> int:
        with self._cond:
            return self._peak

    @property
    def waiter_count(self) -> int:
        with self._cond:
            return self._waiters

    @property
    def bytes_per_row(self) -> int:
        return BYTES_PER_ROW

    def fit_rows(self) -> int:
        """当前余量能容纳的行数（不阻塞、不领用）。"""
        with self._cond:
            return max(0, (self._limit - self._used) // BYTES_PER_ROW)

    def snapshot(self) -> dict:
        with self._cond:
            return {
                "limit_bytes": self._limit,
                "used_bytes": self._used,
                "peak_bytes": self._peak,
                "available_bytes": self._limit - self._used,
                "waiter_count": self._waiters,
                "reacquire_waiter_count": self._reacquire_waiters,
                "bytes_per_row": BYTES_PER_ROW,
            }

    # ------------------------------------------------------------------ 领用
    def acquire_rows(self, wanted_rows: int, *, reacquire: bool = False) -> int:
        """领用不超过 ``wanted_rows`` 行的额度，阻塞到至少拿到一行。

        返回实际放行的行数（>=1）。

        - 有其他等待者时每轮最多放行一行，让排队的短线有机会先拿到
          余量开算；
        - ``reacquire=True`` 表示分批循环释放后的再次领用：只要还有
          新请求在等就继续排队（重领者之间不互相让路，按一轮一行
          交替推进），避免「释放-立即重领」抢在被唤醒者前面形成
          饥饿，也避免重领者互相让路形成活锁。
        """
        if wanted_rows < 1:
            raise ValueError("wanted_rows must be >= 1")
        with self._cond:
            self._waiters += 1
            if reacquire:
                self._reacquire_waiters += 1
            try:
                while True:
                    new_waiters = self._waiters - self._reacquire_waiters
                    free_rows = (self._limit - self._used) // BYTES_PER_ROW
                    # 重新领用者只给新请求让路；重领者之间按一轮一行
                    # 交替推进，避免互相让路形成活锁。
                    if reacquire and new_waiters > 0:
                        self._cond.wait()
                        continue
                    if free_rows > 0:
                        rows = min(wanted_rows, free_rows)
                        if self._waiters > 1:
                            # 还有同优先级排队者：只放行一行，余量留给对方
                            rows = 1
                        self._used += rows * BYTES_PER_ROW
                        if self._used > self._peak:
                            self._peak = self._used
                        return rows
                    self._cond.wait()
            finally:
                self._waiters -= 1
                if reacquire:
                    self._reacquire_waiters -= 1

    def release(self, rows: int) -> None:
        """归还 ``rows`` 行额度并唤醒等待者重新竞争。"""
        if rows < 0:
            raise ValueError("rows must be >= 0")
        if rows == 0:
            return
        with self._cond:
            amount = rows * BYTES_PER_ROW
            if amount > self._used:
                raise RuntimeError("workspace release exceeds outstanding quota")
            self._used -= amount
            self._cond.notify_all()

    @contextmanager
    def lease_rows(self, rows: int, *, reacquire: bool = False):
        """上下文管理器：退出（含异常）时自动归还领用的行数。"""
        granted = self.acquire_rows(rows, reacquire=reacquire)
        try:
            yield granted
        finally:
            self.release(granted)


class UnlimitedBudget(WorkspaceBudget):
    """测试与本地直连用的无限额度：永不阻塞、永不分批。"""

    def __init__(self) -> None:
        super().__init__(BYTES_PER_ROW)
        self._limit = 0  # 0 仅作哨兵，acquire 已被覆写

    @property
    def limit_bytes(self) -> int:
        return 0  # 0 表示不限制

    def fit_rows(self) -> int:
        return 10**12

    def acquire_rows(self, wanted_rows: int, *, reacquire: bool = False) -> int:
        if wanted_rows < 1:
            raise ValueError("wanted_rows must be >= 1")
        with self._cond:
            self._used += wanted_rows * BYTES_PER_ROW
            if self._used > self._peak:
                self._peak = self._used
            return wanted_rows

    def snapshot(self) -> dict:
        with self._cond:
            return {
                "limit_bytes": 0,
                "used_bytes": self._used,
                "peak_bytes": self._peak,
                "available_bytes": 0,
                "waiter_count": 0,
                "reacquire_waiter_count": 0,
                "bytes_per_row": BYTES_PER_ROW,
            }
