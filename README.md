# 设备振动模型 · float16 梯度溢出复现台

> 训练设备振动线性回归时，梯度在 **float16 累加器**中按样本原顺序逐条相加，
> 出现“**每条样本梯度都有限，但累加后溢出为 ±Inf**”的问题。
> 本项目用 FastAPI + 原生网页 + NumPy(CPU) 把问题复现、按**同一故障签名**
> （首个非有限步骤的分量、非有限值类型、发生阶段完全一致）定位到**最少样本编号**，
> 并支持在网页上按原相对顺序**重放核实**（区分 同一故障 / 别的故障 / 全程有限）；
> 首次溢出时训练状态停在最后一次成功更新。
> 提供 Docker Compose 一键启动，并内置一个精确标定的复现样例。

---

## 0. 本次修复（常规工况 bs=8、lr=0.2 最小组合误判）

**问题**：常规工况 `vibration_normal` 用批大小 8、学习率 0.2 训练时，第 1 批成功更新后
权重变大，第 2 批（样本 #9–#16）在第 6 步（样本 #14）首次溢出——两个分量
`rms_velocity_mms`、`peak_accel_ms2` 在**累加阶段**变为 +∞（每条梯度转 fp16 后仍有限）。
但旧版最小组合搜索只问“是否溢出”，报告推荐了单条样本 **#15**——它的梯度在
**转成 float16 时**就已 +∞（转换阶段溢出），属于**另一个故障**，按它排查会误导定位。

**修复**：

1. **故障签名**：引擎为每次首个非有限步骤记录每个出错分量的
   `(分量, 非有限值类型 positive_inf/negative_inf/nan, 发生阶段 cast/accumulate)`；
   `cast` 表示梯度转 float16 时该分量已非有限，`accumulate` 表示转换有限、累加求和时才非有限。
2. **最小组合搜索**（`find_minimal_subsets`）：仍用失败批的批前权重、按样本原序做
   float16 累加、枚举该批全部子集，但**只把首个非有限步骤签名与失败批次完全一致的
   子集**计为复现同一故障；溢出但签名不符的子集被排除并在
   `minimal.search_space.overflow_subsets_rejected` 计数（本场景 78 个，含单条 #15）。
   修复后该场景最小基数 K=4，全部 4 个组合：
   `[9,12,13,14]`、`[10,13,14,16]`、`[11,13,14,16]`、`[12,13,14,16]`。
3. **报告与重放标注**：训练报告 `failure.overflow_components[].stage/stage_label` 与
   `failure.signature` 标明首次故障的分量、非有限值类型和发生阶段；网页失败面板、
   批次卡片、轨迹表同步展示。
4. **重放三分类**：`/api/replay` 新增可选字段 `expected_signature`
   （前端自动携带 `failure.signature.components`），返回 `match` ∈
   `same_failure`（同一故障）/ `different_failure`（别的故障）/ `finite`（全程有限），
   网页用红/琥珀/绿三色判定块展示，并列出期望签名与本次首个非有限步骤的对照；
   未携带签名时保持旧行为（只报是否溢出）。重放仍为只读，失败批批前权重/动量保留不变。

---

## 1. 做成的功能

| # | 需求 | 实现 |
|---|------|------|
| 1 | FastAPI 网页 | `app/main.py` 提供页面与 JSON API；`static/` 为原生 HTML/CSS/JS（**无外部 CDN、无构建步骤**） |
| 2 | 选内置样本 | 两个内置样本集（确定性 NumPy 生成）：`vibration_normal`（48 条常规振动）与 `fp16_overflow_repro`（16 条溢出夹具），页面可看全量样本表 |
| 3 | 设置每批样本数（最多 8） | 滑块 + 数字输入双向同步，范围 1–8；前端校验 + Pydantic `ge=1, le=8`，`batch_size=9` 返回 422 |
| 4 | NumPy CPU 带动量线性回归 | `app/engine.py`：线性模型 `y_hat=w·x`（含 bias 列），平方误差梯度 `g_i=(w·x_i−y_i)·x_i`；动量规则 `m=μ·m+grad`，`w=w−lr·m`；参数为 float64，纯 CPU |
| 5 | 按样本原顺序用 float16 累加梯度 | 每条梯度先转 `float16`，再用 `np.add(acc, g16, out=acc)` 写入 **float16 累加器**（全程 fp16 运算，溢出产生 ±Inf）；顺序即数据集原顺序 |
| 6 | 首次溢出保留批前权重和动量 | 任一累加分量非有限即中止该批，**不做动量更新**；报告完整返回 `failure.state_before.weights/momentum`，`final_state` 与批前一致 |
| 7 | 显示失败批次 | 批次号、批次样本编号（1 基）、首次溢出步号/样本号/特征分量/符号/**发生阶段**、溢出时刻累加器、每步梯度与累加器轨迹表 |
| 8 | 最少样本编号复现（同一故障） | 对失败批次枚举全部子集（n≤8，最多 255 个非空子集），按相对原顺序模拟 fp16 累加，**只计入首个非有限步骤签名（分量+类型+阶段）与失败批次完全一致的子集**，按基数递增找最小 K，返回全部 K 组合与字典序最小者；签名不符的溢出子集排除并计数 |
| 9 | 网页重放核实（三分类） | 一键重放「最小组合 / 完整失败批次 / 批次前 4 条对照」，或勾选任意样本；服务端用报告保留的批前权重重算梯度，按编号升序恢复原顺序，按期望故障签名判定 **同一故障 / 别的故障 / 全程有限** 并返回逐步轨迹 |
| 10 | 重放不改训练状态 | `/api/replay` 是只读无状态模拟，显式携带批前权重；重放前后再训练结果完全一致（有测试） |
| 11 | Docker Compose 启动 | `Dockerfile`（python:3.11-slim、非 root、HEALTHCHECK）+ `docker-compose.yml`（端口 8000、健康检查、restart 策略） |
| 12 | 单条有限/累加溢出样例 | `fp16_overflow_repro`：逐条梯度均为有限 fp16，顺序累加在第 5 条溢出；最小复现 `#1,#2,#3,#5`（4 条，均为累加阶段） |
| 13 | 交付前自测 | 13 项引擎断言 + 11 项 API 测试（pytest 共 24 passed）、`scripts/selftest.py` 28/28 真实 HTTP 核验、jsdom 21/21 前端交互冒烟、CLI 复现脚本 |
| 14 | 交接辅助 | 页面可**下载完整复现报告 JSON**、一键复制最小编号；`scripts/reproduce_fp16_overflow.py` 可在命令行打印全部证据（支持 `--dataset vibration_normal --learning-rate 0.2` 复现本次修复场景） |

页面还包含：训练状态横幅（溢出/完成）、提示信息（含被排除的异签名子集计数）、
样本数据表（夹具首批琥珀高亮）、全数据集 SSE 损失曲线（SVG）、可展开的批次逐步轨迹
（判定列含阶段标注）、备选最小组合快捷重放、重放三分类判定块、Toast 反馈。

---

## 2. 内置溢出样例的数值标定（核心证据）

float16 最大有限值为 **65504**。溢出夹具在初始权重 `w=0`、目标 `y=1` 时，
`impact_energy_index` 列前 8 条取值为
`[16000,16000,16000,16000,24000,8000,8000,8000]`，
于是该特征分量的逐条梯度 `g = −y·x` 恰好是可被 float16 精确表示的
`[-16000,-16000,-16000,-16000,-24000,-8000,-8000,-8000]`，**每条都有限**。

按原顺序在 float16 累加器中相加（NumPy 2.4.6 实测）：

| 步 | 样本 | 加入的 fp16 梯度 | 累加器 | 判定 |
|----|------|------------------|--------|------|
| 1 | #1 | −16000 | −16000 | 有限 |
| 2 | #2 | −16000 | −32000 | 有限 |
| 3 | #3 | −16000 | −48000 | 有限 |
| 4 | #4 | −16000 | −64000 | 有限（接近上限但未溢出） |
| 5 | **#5** | **−24000** | **−∞**（精确和 −88000 超出范围） | **首次溢出** |
| 6–8 | #6–#8 | −8000×3 | −∞ | 引擎已中止，不再处理 |

对失败批次 8 条样本穷举 255 个非空子集（按基数 1→4 评估了 162 个组合）：

- **最小复现基数 K = 4**；
- 字典序最小组合：**样本编号 `[1, 2, 3, 5]`**（组内相对顺序不变）：
  `−16000 → −32000 → −48000 → 加 −24000 = −∞`，在该组合第 4 步（即原样本 #5）溢出；
- K=4 的全部 4 个复现组合：
  `[1,2,3,5]`、`[1,2,4,5]`、`[1,3,4,5]`、`[2,3,4,5]`
  （即“#5 的 −24000 + #1–#4 中任取 3 条 −16000”）；
- 对照组合 `[#1,#2,#3,#4]` 累加终值 **−64000，不溢出**——页面提供该对照重放按钮。

> 批大小说明：夹具按 **5–8** 标定，此区间内首批即得到上述标准场景（bs=5/6/7/8 结果一致）。
> 批大小 ≤4 时首批四条 −16000 累加为 −64000 仍有限、会成功更新；随后大梯度更新可能使
> 后续批次出现其他形式的溢出。页面与 `/api/train` 的 `hints` 会对此明确提示。

常规样本 `vibration_normal`（48 条、5 特征、固定种子）在默认
`lr=3e-5, momentum=0.9, batch_size=8` 下共 6 批，float16 累加全程有限，
全数据集 SSE 实测 **3678.5 → 745.6** 且逐批单调下降。

### 2.1 常规工况 lr=0.2：累加阶段溢出 vs 转换阶段溢出（本次修复场景）

`vibration_normal` 用 `batch_size=8, learning_rate=0.2, momentum=0.9` 训练
（NumPy 2.4.6 实测）：

- 第 1 批成功更新，权重变为 `[97.9, 165.1, 58.95, 37.2, 14.5]`；
- 第 2 批（样本 #9–#16）在第 6 步（样本 #14）首次溢出：
  `rms_velocity_mms`、`peak_accel_ms2` 两个分量在**累加阶段**变为 +∞
  （该批每条样本的 fp16 梯度各自都有限；批前权重/动量完整保留，训练停在第 1 批后）；
- 该批单条样本 #15 的梯度在**转成 float16 时**就已是 +∞（`peak_accel_ms2`，转换阶段）
  ——与批次故障**分量集合、发生阶段均不同**，是另一个故障；
- 修复后最小组合搜索按同一故障签名过滤：已评估的 162 个组合中 78 个溢出子集
  因签名不符被排除（含单条 #15），最小基数 **K=4**，全部组合
  `[9,12,13,14]`、`[10,13,14,16]`、`[11,13,14,16]`、`[12,13,14,16]`；
- 重放核对：4 个最小组合与完整批次 → **同一故障**；单条 #15 → **别的故障**
  （cast 阶段）；前缀 #9–#12 → **全程有限**。

---

## 3. 目录结构

```
/workspace
├── app/
│   ├── __init__.py
│   ├── main.py            # FastAPI 路由 / Pydantic 校验 / 静态页面挂载
│   ├── engine.py          # 训练循环、fp16 顺序累加、子集穷举、重放、JSON 安全序列化
│   └── samples.py         # 两个内置样本集（确定性 NumPy 数据 + 标定说明）
├── static/
│   ├── index.html         # 页面结构（中文工作台）
│   ├── styles.css         # 深色控制台主题 / 响应式
│   └── app.js             # 前端交互（fetch 渲染、轨迹表、SVG 曲线、重放、报告导出）
├── tests/
│   ├── test_engine.py     # 引擎 9 项断言（可直接 python 运行）
│   └── test_api.py        # FastAPI TestClient 9 项测试
├── scripts/
│   ├── selftest.py            # 端到端自测：引擎断言 + 真实 uvicorn + HTTP 核验（20 项）
│   └── reproduce_fp16_overflow.py  # 命令行最小复现证据脚本
├── requirements.txt       # 运行时依赖（按本机实测版本锁定）
├── requirements-dev.txt   # 自测依赖（pytest、httpx）
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .gitignore
└── README.md
```

---

## 4. 启动方式

### 4.1 Docker Compose（交付要求的方式）

```bash
docker compose up --build
# 浏览器打开 http://localhost:8000
# 接口文档：http://localhost:8000/docs
```

Compose 会构建 `python:3.11-slim` 镜像、安装锁定依赖、以非 root 用户运行 uvicorn，
映射 `8000:8000` 并配置 `/api/health` 健康检查与 `restart: unless-stopped`。

### 4.2 本地直接运行（已在本机实测）

```bash
python3 -m pip install -r requirements.txt
python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

或运行命令行复现（不需要网页）：

```bash
python3 scripts/reproduce_fp16_overflow.py
```

### 4.3 自测

```bash
python3 -m pip install -r requirements-dev.txt
python3 -m pytest tests/ -v          # 24 个测试
python3 tests/test_engine.py         # 引擎 13/13
python3 scripts/selftest.py           # 28/28（会在 127.0.0.1:8011 临时启动真实服务）
```

---

## 5. HTTP API 摘要

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/health` | 服务状态、NumPy 版本、fp16 上限、样本 key |
| GET | `/api/datasets` | 内置样本列表 + 全量行数据（供页面表格/勾选） |
| GET | `/api/datasets/{key}` | 单个样本集详情 |
| POST | `/api/train` | 运行完整训练；body：`dataset_key, batch_size(1..8), learning_rate, momentum, initial_weights?` |
| POST | `/api/replay` | 只读重放；body：`dataset_key, sample_ids(1 基), weights_before, momentum_before?, expected_signature?`（携带失败批故障签名时返回 `match`：同一故障/别的故障/全程有限） |

示例：

```bash
curl -X POST http://localhost:8000/api/train \
  -H 'Content-Type: application/json' \
  -d '{"dataset_key":"fp16_overflow_repro","batch_size":8}'

curl -X POST http://localhost:8000/api/replay \
  -H 'Content-Type: application/json' \
  -d '{"dataset_key":"fp16_overflow_repro","sample_ids":[1,2,3,5],
       "weights_before":[0,0,0,0],"momentum_before":[0,0,0,0],
       "expected_signature":[{"index":0,"kind":"negative_inf","stage":"accumulate"}]}'
```

训练报告中所有 fp16 非有限值（±Inf/NaN）均序列化为 `null` 并附带
`overflow_components[].symbol`（`-∞`/`+∞`/`NaN`），保证响应是严格合法 JSON
（Starlette `allow_nan=False`，已用 `json.dumps(..., allow_nan=False)` 测试）。

---

## 6. 交付前实测结果（本环境真实执行）

环境：Linux x86_64，Python 3.11.2，NumPy 2.4.6，FastAPI 0.165.2，
Starlette 1.10.0，Pydantic 2.14.4，Uvicorn 0.55.0，Node v22.23.4（仅用于前端语法/DOM 冒烟）。

1. **float16 行为探针**：确认 `[-16000×4,-24000,-8000×3]` 顺序累加为
   `-16000 → -32000 → -48000 → -64000 → -Inf`；子集 `[1,2,3,5]` 在第 4 步溢出；
   前缀 `[1,2,3,4]` 终值 `-64000` 有限。NumPy 的 `overflow encountered in add`
   警告已用 `np.errstate(over="ignore")` 抑制，溢出以 `np.isfinite` 判定。
2. **修复场景实测（常规工况 bs=8、lr=0.2）**：第 2 批第 6 步（样本 #14）两个分量
   累加阶段 +∞；单条 #15 为转换阶段 +∞（别的故障）；最小组合 K=4 共 4 组
   （`[9,12,13,14]` 等），78 个异签名溢出子集被排除；重放三分类全部正确
   （最小组合/完整批次=同一故障，#15=别的故障，前缀 #9–#12=全程有限）。
3. **`python3 -m pytest tests/ -q` → `24 passed`**（13 引擎 + 11 API，含签名/阶段断言、
   三分类重放、非法签名 422/400、严格 JSON、只读性）。
4. **`python3 tests/test_engine.py` → `13/13 engine tests passed`**。
5. **`python3 scripts/selftest.py` → `28/28 项通过`**：脚本以与 Docker CMD 相同的
   `python3 -m uvicorn app.main:app` 在 8011 端口拉起真实服务，标准库 urllib 核验
   健康检查、首页、静态资源、样本列表、两个场景的训练与三分类重放、
   `bs=9→422`、未知集→404、常规集默认参数完成。
6. **端口 8000 curl 实测**（与 Compose 端口一致，启动命令同 Dockerfile CMD）：
   - `/api/health` 返回 `fp16_max_finite=65504.0`；
   - 夹具训练返回 `minimal=[1,2,3,5]`，签名为 `[[0,"negative_inf","accumulate"]]`；
   - 常规工况 `lr=0.2` 训练返回第 2 批溢出、签名
     `[[0,"positive_inf","accumulate"],[1,"positive_inf","accumulate"]]`、
     最小组合 `[9,12,13,14]`（K=4，排除 78 个异签名子集）、批前 w/m 保留、
     `last_successful_batch=1`；
   - 重放 `[9,12,13,14]`/`[10,13,14,16]`/`[11,13,14,16]`/`[12,13,14,16]`/完整批次
     → `same_failure`，`[15]` → `different_failure`（cast），`[9,10,11,12]` → `finite`；
   - `batch_size=9` 返回 HTTP 422。
7. **前端 jsdom 冒烟（21/21 通过）**：在隔离临时目录安装 jsdom，启动真实后端，
   在 DOM 中执行真实 `static/app.js`，模拟常规工况 lr=0.2 训练、最小组合/单条 #15/
   前缀对照/完整批次重放、夹具回归；断言失败面板阶段标注、故障签名行、同一故障判据
   与排除计数、三分类判定块样式（repro-yes/repro-warn/repro-no）、轨迹表阶段标注、
   无未捕获脚本错误等 21 项全部通过。
8. **CLI 复现脚本**：默认夹具输出与第 2 节标定一致；
   `--dataset vibration_normal --learning-rate 0.2` 输出与第 2.1 节一致。
9. 所有 Python 文件 `python3 -m py_compile` 通过；`node --check static/app.js` 通过；
   `docker-compose.yml` 经 PyYAML 解析且 Dockerfile 引用的 `app/`、`static/`、
   `requirements.txt` 路径均存在。

---

## 7. 未完成项 / 已知限制（如实说明）

- **本交付环境没有 Docker CLI / daemon（`docker`、`podman` 均不存在，也无 `/var/run/docker.sock`）**，
  因此**未在本机实际执行 `docker compose build/up`**。已完成的等价验证：
  Compose YAML 语法与结构校验、Dockerfile 指令/拷贝路径核对、以及容器启动命令
  （`python -m uvicorn app.main:app --host 0.0.0.0 --port 8000`）在本机 Python 3.11 下的真实运行
  （selftest 与 8000 端口 curl 均通过，含本次修复场景的报告与重放核对）。
  在装有 Docker 的机器上应先执行 `docker compose up --build` 做一次容器级确认。
- 环境中**没有图形浏览器**，未做真实浏览器截图/像素级视觉走查；前端经 jsdom
  21 项 DOM/交互断言与 Node 语法检查，但 CSS 视觉效果建议在浏览器中最终确认。
- 服务采用**无状态设计**：训练报告保存在浏览器页面，重放请求显式携带 `failure.state_before`
  权重；没有服务端会话存储、历史记录持久化、用户鉴权或多用户隔离——定位为本地/内网维护工具。
- 学习率与动量在页面高级选项中开放；默认值（`lr=3e-5, μ=0.9`）针对内置常规集的
  “求和梯度 + 单轮数据”尺度调优，保证默认配置曲线平滑下降且不溢出；用户自行调大 lr
  可能让常规集也出现溢出（如 `lr=0.2` 时第 2 批累加阶段溢出，见 §2.1），此时同一套
  调查/最小组合/重放流程同样适用。若失败批次的首次故障本身就是转换阶段溢出
  （某条梯度 cast fp16 时自身已非有限），最小组合可能合法地退化为单条——
  签名机制保证只有与批次故障同分量、同类型、同阶段的组合才会入选。
- `requirements.txt` 锁定的是本机 Linux x86_64 / CPython 3.11 实测版本；
  在 ARM64 等其他架构或其他 Python 版本上构建时，pip 会选择对应轮子
  （numpy、pydantic-core 均提供多架构 wheel），但未在这些平台实测。
- 数据为确定性合成的振动监测样例（溢出夹具的数值是为触发 fp16 累加溢出而标定的），
  不代表真实设备数据分布；接入真实数据时只需在 `app/samples.py` 增加同样结构的 `SampleSet`。

---

## 8. 维护者交接建议

1. 训练员在网页选择「溢出复现夹具」、批大小 8、点击「开始训练」；
   或选「常规工况」、学习率调到 0.2，复现第 2 批累加阶段溢出（§2.1）；
2. 页面红色面板给出失败批次、首次故障的分量/类型/阶段与最少编号
   （夹具：`#1、#2、#3、#5`；lr=0.2 常规工况：`#9、#12、#13、#14`），
   点击「重放最小组合」当场核实为**同一故障**；
3. 点击「下载复现报告 JSON」可把含批前权重/动量、故障签名、逐步轨迹、
   全部最小组合的完整证据交给维护者；或直接运行
   `python3 scripts/reproduce_fp16_overflow.py`（加 `--dataset vibration_normal --learning-rate 0.2`
   复现第二场景）粘贴命令行输出。
