# 线扫相机质检试跑页

线扫相机换规格后每行扫描线长短不一。本服务用 Flask + NumPy 实现质检试跑页：
输入一行像素值与阈值，逐点取「自身 + 左右邻点」的窗口均值，标出低于阈值的
缺陷位置；两端只统计实际存在的像素（窗口长度 2，单行时为 1）。

## 功能

- **三点窗口质检**：内部点取 `[i-1, i, i+1]` 均值；首尾点取两点均值，
  长度 1 时取自身。返回各点均值、缺陷位置（0 基下标）与缺陷数。
- **取样计划复用**：按行长度预生成内部点三点索引（NumPy 花式索引数组），
  同长度重复请求直接复用。
- **相近长度共用**：设置容差 `share_tolerance` 后，长度 n 可共用长度在
  `[n, n+tolerance]` 内的最小可用计划（取其前 n-2 行索引，边界窗口直算）。
- **并发 single-flight**：同一缺失长度并发请求只生成一次计划，其余请求在
  Event 上等待；已有可用计划的请求不等待、照常完成；不同长度互不阻塞。
- **失败回退**：模拟生成失败时，等待该计划的所有请求改用 NumPy 直接计算，
  失败计划不进缓存，已建立的其他计划继续可用。
- **模拟控制**：可设置计划生成延迟（毫秒）与失败开关，支持全局设置或仅
  单次请求生效。
- **页面展示**：缺陷位置、计划状态（新建 `created` / 复用 `reused` /
  回退 `fallback`）、是否相近共用、实算窗口数（计划窗口 + 直算窗口）、
  注册表缓存与统计。

## 目录结构

```
app/
  __init__.py
  planner.py        # 计划注册表、single-flight 并发控制、窗口均值计算
  routes.py         # Flask 路由与入参校验
  templates/
    index.html      # 试跑页
wsgi.py             # 入口（0.0.0.0:8000，threaded）
tests/
  test_app.py       # 22 个单元/接口测试（unittest）
  e2e_smoke.py      # 对运行中服务的端到端冒烟（标准库）
Dockerfile
docker-compose.yml
requirements.txt
```

## Docker Compose 启动

```bash
docker compose up --build
# 浏览器打开 http://localhost:8000
```

## 本地运行（无 Docker）

```bash
pip install -r requirements.txt
python wsgi.py
```

## 自测

```bash
python -m unittest discover -s tests -v      # 单元与接口测试
python tests/e2e_smoke.py                    # 需先启动服务
```

## API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 试跑页 |
| POST | `/api/inspect` | 质检，body 见下 |
| POST | `/api/settings` | 全局模拟设置 `delay_ms` / `fail` / `share_tolerance` |
| GET | `/api/plans` | 注册表快照（设置、缓存长度、生成中长度、统计） |
| POST | `/api/reset` | 清空计划与统计 |

`/api/inspect` body：

```json
{
  "pixels": [200, 180, 90, 160, 170, 50, 190],
  "threshold": 150,
  "share_tolerance": 2,
  "delay_ms": 300,
  "fail": false
}
```

后三个字段可选；`delay_ms` / `fail` / `share_tolerance` 在 inspect 请求中
仅本次调用生效，不改变全局设置。

## 设计要点

- 计划只存内部点索引 `(L-2, 3)`，边界两点每次直算，保证长短线共用时
  索引永不越界。
- 注册表用一把锁保护字典与统计；模拟延迟与等待都在锁外进行，避免阻塞
  其他长度的请求。
- 生成者失败时 `Event.set()` 唤醒全部等待者，等待者复查缓存未命中即走
  回退路径，并各自计入 fallback 统计。
