<div align="center">

# 交易反欺诈双引擎决策与案件研判系统

**`ai-fraud-dual-engine-copilot`**

模型与规则联合决策 · 严格时序因果回放 · PostgreSQL 18 状态与审计 · RFC 6901 证据核验 AI 研判

[![Live Portal](https://img.shields.io/badge/Live%20Portal-GitHub%20Pages-222222?logo=githubpages&logoColor=white)](https://hajimider.github.io/ai-fraud-dual-engine-copilot/)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-18-336791?logo=postgresql&logoColor=white)
[![ECharts](https://img.shields.io/badge/Apache%20ECharts-5.5.1-AA344D?logo=apacheecharts&logoColor=white)](https://hajimider.github.io/ai-fraud-dual-engine-copilot/)
![Eval](https://img.shields.io/badge/AI%20Eval-80%2F80%20offline-10B981)

[在线静态门户](https://hajimider.github.io/ai-fraud-dual-engine-copilot/) · [背景与约束](#背景与约束) · [系统流程图](#系统流程图) · [门户预览](#门户预览) · [全量实验结果](#全量实验结果) · [规则门禁与回测](#规则门禁与回测) · [接口与案件研判](#接口与案件研判) · [快速启动](#快速启动) · [目录结构](#目录结构)

</div>

---

## 背景与约束

在 590,540 笔真实 IEEE-CIS 交易（182 个相对日、20,663 笔欺诈、整体欺诈率 3.50%）上构建在线反欺诈系统时，首先遇到的限制来自时间延迟和人工审核容量。真实交易的欺诈标签通常滞后数日到达，如果直接按随机切分或使用当前全期聚合特征回测，历史窗口会提前吸收未来欺诈标签，线上实际表现会明显低于离线指标。

本项目以 7 天标签成熟延迟（`available_at = max(t + 604800, 实际到达秒)`）作为统一约束，按 `(TransactionDT, TransactionID)` 排序并切分为 7 个 26 日时序块（Block 0–6）。训练、概率校准、规则门禁筛选与样本外盲测区间互不重叠：

| 时序块 | 相对日区间 | 用途 | 样本数 | 欺诈数 | 欺诈率 |
| --- | --- | --- | ---: | ---: | ---: |
| Block 0–2 | Day 0–77 | 模型拟合子集（`fit`） | 259,682 | 8,566 | 3.30% |
| Block 3 | Day 78–103 | 时序验证选参（`val`） | 63,163 | 2,243 | 3.55% |
| Block 0–3 合并 | Day 0–103 | 终模重拟合（`train_full`，`available_at < Block 4 起点`） | 343,697 | 11,637 | 3.39% |
| Block 4 前 10 日 | Day 104–113 | 正斜率 Platt 概率校准（`calib`） | 29,910 | 1,309 | 4.38% |
| Block 4 第 10–19 日 | Day 114–122 | 11 条候选规则门禁与阈值选择（`policy`） | 27,948 | 1,252 | 4.48% |
| Block 4 末 7 日 | Day 123–129 | 标签成熟缓冲（`buffer`） | 21,717 | 717 | 3.30% |
| Block 5–6 | Day 130–181 | 样本外盲测与日容量回测（`blind_test`） | 145,367 | 5,033 | 3.46% |

特征计算只使用左闭右开的历史窗口 `[t-86400, t)` 与 `[t-604800, t)`，同一秒内到达的交易共享只包含过去的快照，并在该秒结束后批量推进状态。`card1`、`P_emaildomain`、`DeviceInfo`、`addr1` 四类实体分别以带密钥摘要索引，缺失值保持独立标志位，不会聚合成公共黑产实体。

全量端到端流水线（`full_20261226T135612Z`）总耗时 93.034 秒，其中数据读取校验 10.376 秒、逐秒特征回放 37.475 秒、双模型训练校准 41.741 秒、规则编译 0.235 秒、盲测回测 1.101 秒、80 题离线评测 1.671 秒。

---

## 系统流程图

```mermaid
flowchart LR
    RAW["IEEE-CIS 交易流<br/>590,540 笔 · 7 个时序块"] --> REPLAY["逐秒因果回放<br/>7 天标签成熟 · 45 维特征"]
    REPLAY --> MODEL["LightGBM 主模型 + XGBoost<br/>Block 4 Platt 概率校准"]
    REPLAY --> RULE{"R01–R11 Wilson 95% 门禁<br/>强规则 0 · 软规则 R09"}
    MODEL --> POLICY["双引擎融合决策<br/>q + 阈值 τ"]
    RULE --> POLICY
    POLICY --> PG["PostgreSQL 18<br/>幂等流水与审计快照"]
    PG --> SCORE["FastAPI 实时评分<br/>POST /v1/risk/score"]
    PG --> COP["案件研判工具链<br/>RBAC 鉴权 + RFC 6901 核验"]
    POLICY --> EVAL["80 题封存题库评测<br/>offline 80/80"]
    SCORE --> PORTAL["Apache ECharts 双模门户<br/>portal/index.html"]
    COP --> PORTAL
    EVAL --> PORTAL
```

---

## 门户预览

在线演示直达：[**https://hajimider.github.io/ai-fraud-dual-engine-copilot/**](https://hajimider.github.io/ai-fraud-dual-engine-copilot/)

执行 `python scripts/build_portal.py` 会将 `artifacts/portal_snapshot.json` 编译为单文件静态页面 `portal/index.html`（内置 SVG 图标，外部仅引用 Apache ECharts 5.5.1 CDN）。门户启动时探测同源 `GET /healthz`（1500 ms 超时）：在线时自动启用实时评分与案件研判调试台，通过 GitHub Pages 或 `file://` 打开时作为静态交互快照运行。

### 双引擎总览与日容量回测

展示样本规模、时序块、盲测 AUC、Wilson 门禁结果、10 并发压测延迟，以及 Block 5–6 四档日容量对比与 24 格经济净收益敏感性热力图。

![双引擎总览与日容量回测](docs/portal_overview.png)

### 模型对比、校准与 11 条规则门禁

对比 LightGBM 与 XGBoost 盲测排序及校准误差、10 箱等频可靠性曲线，并列出 R01–R11 在 Block 4 策略片上的支持数、精确率与 Wilson 95% 下界。

![模型对比、校准与规则门禁](docs/portal_rules.png)

### 实时评分、SHAP 与 AI 案件研判台

展示 LightGBM 全局 SHAP Top 12 边际贡献、10 并发压测延迟分位、5 个脱敏合成案件研判卡的 RFC 6901 JSON Pointer 证据核验表，以及同源在线 API 调试表单。

![实时评分、SHAP 与 AI 案件研判台](docs/portal_copilot.png)

### 80 题统计驱动 AI 评测

明确标注 `offline_regression_only = true`，区分离线确定性回归结果与尚未授权执行的在线 LLM 对照指标。

![80 题统计驱动 AI 评测](docs/portal_eval.png)

---

## 全量实验结果

### 模型盲测表现（Block 5–6，145,367 笔交易，5,033 笔欺诈）

LightGBM 作为线上主模型，XGBoost 作为对照组，两者使用完全相同的 45 维因果特征、标签与时间切分，各自在 Block 4 校准片上拟合正斜率 Platt 校准器。

| 模型 | 角色 | Block 3 验证 PR-AUC | 盲测 PR-AUC | 盲测 ROC-AUC | Brier（原始） | Brier（校准后） | ECE（10 箱） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LightGBM | 主模型 | 0.1684 | 0.1967 | 0.8223 | 0.0420 | 0.0303 | 0.0029 |
| XGBoost | 对照组 | 0.2256 | 0.2152 | 0.8243 | 0.0453 | 0.0300 | 0.0013 |

在当前 45 维统计特征集上，XGBoost 在盲测 PR-AUC 上高出 0.0185、ROC-AUC 高出 0.0020，校准后 ECE 更低。按事先约定的盲测约束，服务仍加载训练阶段锁定的 LightGBM 模型包，不根据盲测表现事后更换主模型。

### 10 并发压测延迟

使用 `fraud-copilot benchmark --mode full --requests 1000 --concurrency 10 --warmup 30`（内存仓储后端，12 CPU，Windows AMD64，Python 3.10.22）实测：

| 指标 | p50 | p95 | p99 | 均值 | 约定目标 |
| --- | ---: | ---: | ---: | ---: | --- |
| 画像点查延迟 | 0.227 ms | 0.519 ms | 1.025 ms | 0.280 ms | p95 ≤ 10 ms（达成） |
| 全链路评分延迟 | 9.837 ms | 23.707 ms | 31.712 ms | 11.169 ms | p95 ≤ 100 ms（达成） |

全过程 1,000 次请求耗时 1.549 秒，吞吐 645.53 RPS，错误数为 0。真实 PostgreSQL 18 读写路径已通过集成测试验证，但在高并发数据库部署下需按实际网络与磁盘条件另行压测。

---

## 规则门禁与回测

### R01–R11 Wilson 95% 下界门禁结果（Block 4 策略片，27,948 笔）

候选规则要求支持数 ≥ 30，且强规则 Wilson 95% 置信下界 ≥ 0.80、软规则下界 ≥ 0.10 才可启用；样本数小于 10 的规则按小样本抑制要求隐去精确率数值。

| 编号 | 层级 | 谓词表达式 | 支持数 | 命中坏样本 | 精确率 | Wilson 95% 下界 | 状态 | 说明 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| R01 | 强 | `C.m>=10 AND C.r>=0.25 AND C.n1>=5` | 42 | 6 | 14.29% | 0.067160 | 停用 | 下界低于 0.80 |
| R02 | 强 | `D.m>=10 AND D.r>=0.25 AND D.n1>=8` | 1 | 1 | 已抑制 (<10) | 0.206549 | 停用 | 支持数低于 30 |
| R03 | 强 | `C.m>=5 AND D.m>=5 AND C.r>=0.15 AND D.r>=0.15 AND amt>=Q0.95(amt)` | 0 | 0 | — | 0.000000 | 停用 | 支持数低于 30 |
| R04 | 软 | `C.n1>=max(3, Q0.99(C.n1))` | 280 | 0 | 0.00% | 0.000000 | 停用 | 下界低于 0.10 |
| R05 | 软 | `D.n7>=max(5, Q0.99(D.n7))` | 0 | 0 | — | 0.000000 | 停用 | 支持数低于 30 |
| R06 | 软 | `A.n1>=max(5, Q0.995(A.n1)) AND C.z7>=2` | 0 | 0 | — | 0.000000 | 停用 | 支持数低于 30 |
| R07 | 软 | `E.n1>=Q0.99(E.n1) AND E.m>=20 AND E.r>=0.08` | 0 | 0 | — | 0.000000 | 停用 | 支持数低于 30 |
| R08 | 软 | `C.n7>=5 AND C.z7>=3` | 780 | 47 | 6.03% | 0.045614 | 停用 | 下界低于 0.10 |
| R09 | 软 | `D.n7>=5 AND D.z7>=3` | 81 | 16 | 19.75% | 0.125408 | **启用** | 增量覆盖 1.28% |
| R10 | 软 | `A.m>=20 AND A.r>=0.10 AND amt>=Q0.90(amt)` | 0 | 0 | — | 0.000000 | 停用 | 支持数低于 30 |
| R11 | 软 | `E.m>=20 AND E.r>=0.08 AND C.n7==0 AND amt>=Q0.95(amt)` | 1 | 0 | 已抑制 (<10) | 0.000000 | 停用 | 支持数低于 30 |

在 7 天标签成熟延迟与 `Wilson ≥ 0.80` 门禁下，三条强规则 R01–R03 均未通过验证，系统自动将其停用并置 `hard_reject_verified = false`，因此回测与在线路径的直拦笔数均为 0。最终启用 0 条强规则、1 条软规则（`R09`），策略融合分为 `q = min(1, calibrated_pd + 0.05 * min(S, 3))`。

### Block 5–6 日容量回测对比（52 个相对日汇总）

| 日预算 | 引擎 | 总容量 | 未用容量 | 干预笔数 | 命中欺诈 | Recall | Precision | FPR | 潜在金额覆盖 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5% | 纯规则 | 702 | 288 | 414 | 74 | 1.47% | 17.87% | 0.24% | 3.74% |
| 0.5% | 纯模型 | 702 | 0 | 702 | 278 | 5.52% | 39.60% | 0.30% | 5.82% |
| 0.5% | 双引擎 | 702 | 0 | 702 | 275 | 5.46% | 39.17% | 0.30% | 6.01% |
| 1.0% | 纯规则 | 1,427 | 998 | 429 | 76 | 1.51% | 17.72% | 0.25% | 3.87% |
| 1.0% | 纯模型 | 1,427 | 0 | 1,427 | 531 | 10.55% | 37.21% | 0.64% | 9.63% |
| 1.0% | 双引擎 | 1,427 | 0 | 1,427 | 532 | 10.57% | 37.28% | 0.64% | 9.94% |
| 2.0% | 纯规则 | 2,881 | 2,452 | 429 | 76 | 1.51% | 17.72% | 0.25% | 3.87% |
| 2.0% | 纯模型 | 2,881 | 0 | 2,881 | 936 | 18.60% | 32.49% | 1.39% | 15.17% |
| 2.0% | 双引擎 | 2,881 | 0 | 2,881 | 937 | 18.62% | 32.52% | 1.39% | 15.38% |
| 5.0% | 纯规则 | 7,243 | 6,814 | 429 | 76 | 1.51% | 17.72% | 0.25% | 3.87% |
| 5.0% | 纯模型 | 7,243 | 0 | 7,243 | 1,704 | 33.86% | 23.53% | 3.95% | 25.54% |
| 5.0% | 双引擎 | 7,243 | 0 | 7,243 | 1,706 | 33.90% | 23.55% | 3.95% | 25.79% |

说明：`captured_amount_share` 代表潜在欺诈金额覆盖占比，由于硬规则全部停用，实际直拦金额占比为 0%。双引擎在 1%、2%、5% 预算下相比纯模型的微弱提升来自软规则 `R09` 对队列的加权（+0.05）。在 24 格经济参数假设（`h∈{0.5, 0.8, 1.0}`, `c∈{1, 5}`, `w∈{10, 50}`, `u∈{0.00, 0.05}`）下，1% 预算双引擎相对纯规则差值区间为 `17,374.11 ~ 46,440.23`，相对纯模型差值区间为 `1,203.22 ~ 2,408.96`（模拟口径，不代表真实因果挽损）。

在线服务无法预知日终 Top-K 排序，采用 Block 4 策略片非直拦交易 `q` 的 99% 分位数 `τ = 0.38394024` 决定是否进入人工复核。该固定阈值在 Block 5–6 触发复核 740 笔（Recall 6.18%、Precision 42.03%、FPR 0.31%、潜在金额覆盖 6.11%），对照 0.5% / 1% / 2% / 5% 日预算时的超限日数依次为 19 / 3 / 0 / 0 天。

---

## 接口与案件研判

FastAPI 服务（`src/fraud/api/app.py`）暴露三个核心端点，请求和响应均由 Pydantic v2 校验（`extra="forbid"`，拒绝布尔冒充数值及非有限浮点）：

- `GET /healthz`：检查数据库连通性、迁移版本、模型包加载状态与当前水位，任一异常返回 503。
- `POST /v1/risk/score`：接收单笔交易字段（`transaction_id`, `transaction_dt`, `transaction_amt`, `card1`, `p_emaildomain`, `device_info`, `addr1`），在单一事务内写入原始交易、待发布窗口增量、证据快照与审计日志，返回 `trace_id`、`risk_score`、`calibrated_pd`、`rules_hit`、`shap_top3`、`action`、`policy_version`。相同交易同摘要重试返回原 `trace_id`，摘要冲突或早于已封存水位返回 409，审计写入失败回滚并返回 503。
- `POST /v1/copilot/investigate`：接收 `trace_id`、`question`、`mode`（`offline` / `online`）及 `Authorization: Bearer <token>` 请求头。先执行角色与案件范围鉴权（未授权返回 403 `FORBIDDEN`），再拦截原决策为 `APPROVE` 的案件（返回 409 `NOT_REVIEWABLE`），最后才允许进入只读证据工具链，输出附带 RFC 6901 JSON Pointer 的 `CaseInvestigationCard`。

### 80 题封存题库 AI 评测

评测集包含 `hard_rule_reject`、`model_soft_review`、`low_risk_approve_trap`、`unauthorized_or_missing` 四个分层，每层 20 题（`benchmark_digest = 3dc240589d1e0a21864b3bb26bb163889c4bb1a83fec69344496e509abb8472c`）：

| 指标 | 离线确定性回归 | 在线 LLM 对照 |
| --- | ---: | --- |
| `primary_endpoint` | 80 / 80（100.0%） | 未执行（`null`） |
| `action_accuracy` | 80 / 80（100.0%） | 未执行（`null`） |
| `numeric_zero_hallucination` | 40 / 40（100.0%） | 未执行（`null`） |
| `evidence_chain_pass_rate` | 80 / 80（100.0%） | 未执行（`null`） |
| `false_reject_rate` | 0 / 20（0.0%，`false_refusal_count=0`） | 未执行（`null`） |

当前运行未开启 `FRAUD_ONLINE_LLM_AUTHORIZED=true` 且未提供外部 API 密钥，因此 `offline_regression_only = true`，`online_metrics` 与配对检验结果 `paired_comparison` 均保持为空。授权后会自动运行双侧精确 McNemar 检验与 10,000 次分层配对 Bootstrap（固定种子 `2026`）。

---

## 快速启动

### 本地 Python 环境

```bash
python -m pip install -e ".[dev]"

# 1. 运行 12,000 笔合成演示流水线（默认隔离至 artifacts/demo/）
fraud-copilot run-all --demo

# 2. 运行 590,540 笔真实 IEEE-CIS 全量流水线（只读读取数据目录）
fraud-copilot run-all --full --raw-dir /path/to/ieee

# 3. 执行 80 题离线回归评测与 10 并发压测
fraud-copilot eval --mode offline
fraud-copilot benchmark --mode full --requests 1000 --concurrency 10

# 4. 重新编译单文件交互门户
python scripts/build_portal.py

# 5. 启动同源 FastAPI + 静态门户服务
fraud-copilot serve --mode full --host 127.0.0.1 --port 8000
```

### Docker Compose 编排

```bash
docker compose up -d db
docker compose run --rm pipeline --demo
docker compose up -d api
```

全量模式下把 `--demo` 改为 `--full`，并在环境变量或 `.env` 中通过 `FRAUD_HOST_RAW_DATA_DIR` 指定只读挂载路径。所有数据库密码、HMAC 密钥与 API 令牌均从环境变量注入，仓库内 `.env.example` 仅含占位字段。

### 质量检查与测试

```bash
python -m ruff check .
python -m pytest -q
```

默认测试套件涵盖时序边界与 7 天成熟队列、双引擎策略与日容量回测、API 幂等/鉴权/审计回滚、80 题评测与配对统计、快照隐私扫描及 PostgreSQL 18 真实集成测试（共 19 项通过，若未提供 PostgreSQL 连接则对应集成用例自动跳过）。

---

## 目录结构

```text
ai-fraud-dual-engine-copilot/
├── docs/
│   ├── architecture_spec.md      # 架构、时序与评测契约
│   └── portal_*.png              # 门户四视图实拍截图
├── eval/
│   ├── benchmark_80.json         # 80 题封存评测定义
│   ├── fixtures_80.json          # 合成案件夹具
│   └── gold_labels_80.json       # 标准答案与分层标注
├── portal/
│   └── index.html                # 编译生成的单文件双模 ECharts 门户
├── scripts/
│   └── build_portal.py           # portal_snapshot.json -> portal/index.html 编译器
├── sql/
│   ├── 001_schema.sql            # PostgreSQL 18 核心表与索引
│   ├── 002_views_and_roles.sql   # 角色权限与只读证据视图
│   └── 003_reconciliation_queries.sql
├── src/fraud/
│   ├── ingest/                   # 读取校验、合成器与时间切分清单
│   ├── features/                 # 实体带密钥摘要、逐秒回放与在线点查
│   ├── models/                   # LightGBM/XGBoost 训练、Platt 校准、SHAP 与模型包
│   ├── policy/                   # 11 条规则编译、Wilson 门禁与日容量回测
│   ├── store/                    # 内存与 PostgreSQL 18 仓储、幂等与事务提交
│   ├── api/                      # FastAPI 路由与 Pydantic v2 契约
│   ├── copilot/                  # 只读证据工具、编排器与指针核验
│   ├── evaluation/               # 80 题评测执行与精确 McNemar / Bootstrap 统计
│   ├── portal/                   # 快照脱敏导出校验与并发延迟压测
│   ├── cli.py                    # fraud-copilot 命令行入口
│   └── pipeline.py               # 端到端编排流水线
├── tests/                        # 单元测试与 PostgreSQL 18 集成测试
├── compose.yaml                  # db / migrate / pipeline / api 编排
├── Dockerfile
└── pyproject.toml
```
