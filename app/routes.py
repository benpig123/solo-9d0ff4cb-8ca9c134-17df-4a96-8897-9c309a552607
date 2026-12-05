"""Flask 路由：质检试跑、模拟控制与计划查看。"""

from __future__ import annotations

import os
import threading

import numpy as np
from flask import Flask, jsonify, render_template, request

from .budget import WorkspaceBudget
from .planner import PlanRegistry


def _build_registry() -> PlanRegistry:
    """按环境变量 WORKSPACE_BUDGET_BYTES 构建共享工作区额度。

    未配置时给一个足够大的默认额度；配置值低于一行（24 字节）
    时直接报错，避免服务以不可用状态启动。
    """
    raw = os.environ.get("WORKSPACE_BUDGET_BYTES")
    if raw is None or str(raw).strip() == "":
        budget = WorkspaceBudget(64 * 1024 * 1024)
    else:
        try:
            limit = int(raw)
        except ValueError as exc:
            raise ValueError(
                "WORKSPACE_BUDGET_BYTES 必须是整数（字节）"
            ) from exc
        budget = WorkspaceBudget(limit)
    return PlanRegistry(budget=budget)


registry = _build_registry()


def create_app() -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def index():
        snap = registry.snapshot()
        return render_template(
            "index.html",
            settings=snap["settings"],
            workspace=snap["workspace"],
        )

    @app.post("/api/inspect")
    def inspect():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "请求体必须是 JSON 对象"}), 400

        pixels = data.get("pixels")
        if not isinstance(pixels, list) or not pixels:
            return jsonify({"error": "pixels 必须是非空数组"}), 400
        try:
            x = np.asarray([float(v) for v in pixels], dtype=np.float64)
        except (TypeError, ValueError):
            return jsonify({"error": "pixels 中存在无法解析为数字的值"}), 400
        if x.ndim != 1:
            return jsonify({"error": "pixels 必须是一维数组"}), 400
        if not np.isfinite(x).all():
            return jsonify({"error": "pixels 不能包含 NaN 或无穷大"}), 400

        threshold = data.get("threshold")
        try:
            threshold = float(threshold)
        except (TypeError, ValueError):
            return jsonify({"error": "threshold 必须是数字"}), 400
        if not np.isfinite(threshold):
            return jsonify({"error": "threshold 不能是 NaN 或无穷大"}), 400

        # 单次请求可临时覆盖全局模拟参数（仅本次调用生效，不改全局设置）
        sim = {}
        if data.get("delay_ms") is not None:
            sim["delay_ms"] = _as_int(data["delay_ms"], min_value=0, name="delay_ms")
        if data.get("fail") is not None:
            sim["fail"] = _as_bool(data["fail"], name="fail")
        if data.get("share_tolerance") is not None:
            sim["share_tolerance"] = _as_int(
                data["share_tolerance"], min_value=0, name="share_tolerance"
            )

        result = registry.inspect(x, threshold, sim or None)
        result["thread_id"] = threading.get_ident()
        return jsonify(result)

    @app.post("/api/settings")
    def update_settings():
        data = request.get_json(silent=True) or {}
        try:
            settings = registry.update_settings(
                delay_ms=_as_optional_int(data.get("delay_ms"), min_value=0),
                fail=_as_optional_bool(data.get("fail")),
                share_tolerance=_as_optional_int(
                    data.get("share_tolerance"), min_value=0
                ),
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"settings": settings})

    @app.get("/api/plans")
    def plans():
        return jsonify(registry.snapshot())

    @app.post("/api/reset")
    def reset():
        registry.reset()
        return jsonify({"ok": True, "state": registry.snapshot()})

    @app.errorhandler(404)
    def not_found(_err):
        return jsonify({"error": "not found"}), 404

    return app


def _as_optional_int(value, *, min_value: int | None = None):
    if value is None:
        return None
    return _as_int(value, min_value=min_value, name="参数")


def _as_int(value, *, min_value: int | None = None, name: str = "参数"):
    try:
        # 拒绝 bool、浮点字符串等隐式转换
        if isinstance(value, bool):
            raise TypeError
        out = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是整数") from exc
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} 必须 >= {min_value}")
    return out


def _as_optional_bool(value):
    if value is None:
        return None
    return _as_bool(value, name="参数")


def _as_bool(value, *, name: str = "参数"):
    if isinstance(value, bool):
        return value
    raise ValueError(f"{name} 必须是 true/false")
