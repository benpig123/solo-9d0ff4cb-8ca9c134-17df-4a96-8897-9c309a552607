"""对运行中的 Flask 服务做端到端冒烟（仅用标准库）。

运行：python3 tests/e2e_smoke.py
"""

from __future__ import annotations

import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "http://127.0.0.1:8000"


def call(path: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        BASE + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def expect(name: str, cond: bool, detail: str = "") -> None:
    print(("PASS" if cond else "FAIL"), "-", name, detail)
    if not cond:
        raise SystemExit(1)


def main() -> None:
    call("/api/reset", {})

    # 1) 短线（长度 1、2）与常规线
    r1 = call("/api/inspect", {"pixels": [80], "threshold": 100})
    expect("长度1 单点窗口", r1["defects"] == [0] and r1["window_count"] == 1, str(r1["defects"]))

    r2 = call("/api/inspect", {"pixels": [80, 120], "threshold": 105})
    expect("长度2 两端两点均值", r2["defects"] == [0, 1], str(r2["defects"]))

    r3 = call(
        "/api/inspect",
        {"pixels": [200, 180, 90, 160, 170, 50, 190], "threshold": 150},
    )
    expect("长度7 首建+缺陷位", r3["plan_status"] == "created" and r3["defects"] == [2, 3, 4, 5, 6])

    # 2) 同长度复用
    r4 = call("/api/inspect", {"pixels": [1, 2, 3, 4, 5, 6, 7], "threshold": 150})
    expect("长度7 复用", r4["plan_status"] == "reused" and r4["shared"] is False)

    # 3) 长行（20000 像素）
    big = [i % 1000 for i in range(20000)]
    t0 = time.perf_counter()
    r5 = call("/api/inspect", {"pixels": big, "threshold": 10})
    dt = time.perf_counter() - t0
    expect(
        "长行20000 新建且窗口数正确",
        r5["plan_status"] == "created"
        and r5["plan_windows"] == 19998
        and r5["direct_windows"] == 2
        and r5["window_count"] == 20000,
        f"耗时 {dt:.3f}s",
    )

    # 4) 容差共用（长度 19998 共用 20000 的计划，容差 2）
    r6 = call(
        "/api/inspect",
        {"pixels": big[:19998], "threshold": 10, "share_tolerance": 2},
    )
    expect(
        "相近长度共用计划",
        r6["plan_status"] == "reused" and r6["shared"] is True and r6["base_length"] == 20000,
        f"base={r6['base_length']}",
    )

    # 5) 并发：16 个请求同时打一个新长度，仅 1 次新建
    new_len = 333
    payload = {"pixels": list(range(new_len)), "threshold": 999999, "delay_ms": 400}
    with ThreadPoolExecutor(max_workers=16) as pool:
        rs = list(pool.map(lambda _: call("/api/inspect", payload), range(16)))
    created = sum(r["plan_status"] == "created" for r in rs)
    reused = sum(r["plan_status"] == "reused" for r in rs)
    expect("并发 single-flight 只建一次", created == 1 and reused == 15, f"created={created} reused={reused}")

    # 6) 生成失败：全部回退直算，结果仍正确，注册表无该计划
    fail_len = 777
    payload_fail = {"pixels": list(range(fail_len)), "threshold": 0.5, "fail": True, "delay_ms": 200}
    with ThreadPoolExecutor(max_workers=8) as pool:
        rf = list(pool.map(lambda _: call("/api/inspect", payload_fail), range(8)))
    expect(
        "失败时等待者全部回退",
        all(r["plan_status"] == "fallback" for r in rf)
        and all(r["direct_windows"] == fail_len and r["plan_windows"] == 0 for r in rf),
    )
    # 缺陷结果与直算一致（阈值 0.5，下标 0 的均值 0.5 不低于阈值，下标? 验证数值非空且有序）
    expect("回退结果可用", len(rf[0]["means"]) == fail_len and rf[0]["defects"] == [])

    snap = call("/api/plans")
    expect("失败计划未入缓存", 777 not in snap["plan_lengths"])
    expect("失败计数为1（只生成一次）", snap["stats"]["generations_failed"] == 1, str(snap["stats"]))

    # 7) 失败模式下已有计划照常可用
    r7 = call("/api/inspect", {"pixels": [1, 2, 3, 4, 5, 6, 7], "threshold": 150, "fail": True})
    expect("已建计划在失败模式下仍复用", r7["plan_status"] == "reused")

    # 8) 全局设置接口 + 校验
    r8 = call("/api/settings", {"delay_ms": 50, "share_tolerance": 3})
    expect("全局设置生效", r8["settings"] == {"delay_ms": 50, "fail": False, "share_tolerance": 3})
    call("/api/reset", {})
    snap2 = call("/api/plans")
    expect("重置清空", snap2["plan_lengths"] == [] and snap2["stats"]["created"] == 0)

    print("\n全部端到端冒烟通过 ✔")


if __name__ == "__main__":
    main()
