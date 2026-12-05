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
- **三点像素工作区额度**：计划路径与失败回退直算共用一份字节额度，只计
  暂存三点像素的 float64 NumPy 数组（每行 24 字节）。单条线一次领不下
  整段时按批领用、分批算完再归还；额度被占满时阻塞等待，重新领用者给新
  请求让路，余量够一条短线先拿到额度时，短线可在长线算完前开算。计算结束
  或报错都会归还额度。字节上限由环境变量 `WORKSPACE_BUDGET_BYTES` 配置，
  低至 24 字节（一行）也能跑完任意长度的线。
- **模拟控制**：可设置计划生成延迟（毫秒）与失败开关，支持全局设置或仅
  单次请求生效。
- **页面展示**：缺陷位置、计划状态（新建 `created` / 复用 `reused` /
  回退 `fallback`）、是否相近共用、实算窗口数（计划窗口 + 直算窗口）、
  工作区分批数，以及工作区字节上限、当前领用字节、启动以来领用峰值，
  注册表缓存与统计。

## 目录结构

```
app/
  __init__.py
  budget.py         # 三点像素工作区字节额度（线程安全、分批领用/归还/峰值）
  planner.py        # 计划注册表、single-flight 并发控制、分批窗口均值计算
  routes.py         # Flask 路由与入参校验
  templates/
    index.html      # 试跑页
wsgi.py             # 入口（0.0.0.0:8000，threaded）
tests/
  test_app.py       # 22 个单元/接口测试（unittest）
  test_budget.py    # 17 个额度/分批/并发/异常归还测试
  e2e_smoke.py      # 对运行中服务的端到端冒烟（标准库）
Dockerfile
docker-compose.yml
requirements.txt
```

## Docker Compose 启动

`docker-compose.yml` 通过环境变量配置工作区字节上限，默认设为最低可用值
24 字节：

```yaml
environment:
  WORKSPACE_BUDGET_BYTES: "24"
```

```bash
docker compose up --build
# 浏览器打开 http://localhost:8000
```

- 未设置该变量时使用 64 MiB 的默认额度；
- 值低于 24（一行三点 float64）或不是整数时，服务启动直接报错；
- 24 字节下长线按每批一行分批算完，短线在长线释放额度的间隙即可先跑完。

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
仅本次调用生效，不改变全局设置。响应额外包含 `workspace_batches`（本次
三点像素暂存的分批次数）。

`/api/plans` 响应中的 `workspace` 字段：

```json
{
  "limit_bytes": 24,
  "used_bytes": 0,
  "peak_bytes": 24,
  "available_bytes": 24,
  "waiter_count": 0,
  "reacquire_waiter_count": 0,
  "bytes_per_row": 24
}
```

## 设计要点

- 计划只存内部点索引 `(L-2, 3)`，边界两点每次直算，保证长短线共用时
  索引永不越界。
- 注册表用一把锁保护字典与统计；模拟延迟与等待都在锁外进行，避免阻塞
  其他长度的请求。
- 生成者失败时 `Event.set()` 唤醒全部等待者，等待者复查缓存未命中即走
  回退路径，并各自计入 fallback 统计。
- 工作区额度（`app/budget.py`）独立于注册表，用一把条件锁保护
  `used/peak/waiters`：
  - 只对每批的三点像素 float64 数组 `(b, 3)` 计费，`arr.nbytes == b*24`；
    整数索引计划是可复用缓存、边界两点是标量表达式，均不计入；
  - `acquire_rows` 在余量不足时阻塞；存在其他等待者时每轮最多放行一行；
  - 分批循环的再次领用以 `reacquire=True` 排队，给新请求让路（重领者
    之间不互相让路，避免活锁），因此短线能在长线分批等待期间先开算；
  - `lease_rows` 上下文管理器保证计算结束或抛异常都归还额度，`peak`
    记录进程启动以来的领用峰值、不随归还回落。

## 本次优化内容与实测结果

**优化内容**

1. 新增 `app/budget.py`：线程安全的 `WorkspaceBudget`，按 24 字节/行
   领用、归还、峰值统计，阻塞等待并带新请求优先的公平策略。
2. `planner.py` 的计划路径与回退直算都改为分批实现，共用同一额度；
   均值、缺陷位置、窗口计数的计算口径保持不变。
3. `routes.py` 从 `WORKSPACE_BUDGET_BYTES` 读取字节上限并在快照中暴露。
4. `docker-compose.yml` 配置 `WORKSPACE_BUDGET_BYTES=24`。
5. 网页新增工作区状态卡（上限/当前领用/峰值，500ms 轮询）与长线、短线、
   两路径并发演示按钮。

**实测结果（本机，numpy 2.4.6 / flask 3.1.3）**

- 单元与接口测试 39 个全部通过（原 22 个无回归 + 新增 17 个）。
- 24 字节额度下长度 20000 的长线分 19998 批算完，均值与逐点参考实现一致，
  窗口数仍为 20000（计划 19998 + 直算 2），跑完 `used=0`、`peak=24`。
- 失败回退直算同额度下分 998 批（长度 1000），结果正确且额度归还。
- 24 字节额度、长线（20000）与短线并发时，短线先于长线完成（实测完成
  顺序 `['short', 'long']`）。
- 计划路径与失败直算路径并发，两条线均正确完成，峰值不超过 24 字节。
- 12 条不同长度扫描线在 8 行额度下并发，峰值恰为上限 192 字节、结束后
  全部归还，无额度泄漏。
- 模拟 NumPy 抛错后，已领用额度通过上下文管理器全额归还。

**余项 / 限制**

- 当前沙箱无 Docker 守护进程，未实际执行 `docker compose up`；compose
  文件已通过 YAML 解析校验，等价行为用 `WORKSPACE_BUDGET_BYTES=24`
  直接启动 `wsgi.py` 并跑通端到端冒烟验证。
- 24 字节极限额度主要用于演示可运行性与归还语义，实际生产建议按并发
  扫描线数与可接受批次数调大额度以减少分批开销。
- 额度只约束三点像素暂存数组，不限制像素入参、结果均值数组等其他内存。
