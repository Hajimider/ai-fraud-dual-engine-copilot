<div align="center">

# 交易反欺诈策略成本权衡、离线回测与案件研判原型

**`ai-fraud-dual-engine-copilot`**

基于 IEEE-CIS 59 万笔交易数据的时序风险回测、规则门禁审计与案件研判平台

[![Live Portal](https://img.shields.io/badge/Live%20Portal-GitHub%20Pages-222222?logo=githubpages&logoColor=white)](https://hajimider.github.io/ai-fraud-dual-engine-copilot/)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-18-336791?logo=postgresql&logoColor=white)
[![ECharts](https://img.shields.io/badge/Apache%20ECharts-5.5.1-AA344D?logo=apacheecharts&logoColor=white)](https://hajimider.github.io/ai-fraud-dual-engine-copilot/)
![Eval](https://img.shields.io/badge/Eval-78%2F80%20e2e%20(38%2F40%20LLM)%20%7C%2080%2F80%20offline-10B981)

[在线静态门户](https://hajimider.github.io/ai-fraud-dual-engine-copilot/) · [项目概览](#项目概览) · [规则门禁审计与成本权衡](#规则门禁审计与成本权衡) · [核心产出与分析报告](#核心产出与分析报告) · [系统流程图](#系统流程图) · [门户预览](#门户预览) · [全量实验结果](#全量实验结果) · [规则门禁与回测](#规则门禁与回测) · [接口与案件研判](#接口与案件研判) · [快速启动](#快速启动) · [目录结构](#目录结构) · [数据边界与局限](#数据边界与局限)

</div>

---

## 项目概览

本项目围绕公开 IEEE-CIS 590,540 笔交易数据构建了端到端反欺诈离线回测与案件研判原型：在严格遵守 7 天标签成熟延迟与逐秒时序可见性切分的基础上，训练并 Platt 校准 LightGBM / XGBoost 风险排序模型，通过 Wilson 95% 下界门禁筛选候选规则，并在多档日容量与成本假设网格下评估误拦、漏报与净收益敏感性。工程侧提供带幂等审计事务的 FastAPI + PostgreSQL 18 演示接口、可跟踪复核结论的审核队列、基于字段路径核对（RFC 6901 JSON Pointer）的受控 LLM 案件研判与 80 题配对评测，以及可离线浏览的 ECharts 交互门户。

## 规则门禁审计与成本权衡

### 1. 硬规则 `R01–R03` 门禁反事实审计：0 条通过反而是风控保护

在 Block 4 策略片（`27,948` 笔）经 Wilson 95% 下界门禁检验后，三条候选强规则 `R01–R03` 全部未达标（策略自动直拦 **`0` 笔**），仅软规则 **`R09`**（支持数 `81`、命中 `16`、`wilson_95_lb = 0.125408 >= 0.10`，叠加 `+0.05` 运营排序加权 `q_score = min(1, calibrated_pd + 0.05 * R09)`）通过门禁。反事实核验显示，若跳过门禁强行上线 `R01–R03`，盲测 Block 5–6（`145,367` 笔、`5,033` 笔欺诈、敞口代理 `$781,465.28`）将产生以下后果：

| 策略口径（Block 5–6 盲测） | 自动直拦 | 命中欺诈 | 误拦正常交易 | 精准率 | 欺诈敞口代理 | 基准净收益代理（`$10 / $25 / 0.55`） | 27 格亏损数 | 最差情景净收益代理 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 门禁生效（`R01–R03` 停用） | `0` | `0` | `0` | — | `$0.00` | `$0.00` | `0/27`（`0.0%`） | `$0.00` |
| **反事实：强上无门禁 `R01–R03`** | **`360`**（`356 R01 + 4 R02 + 0 R03`） | **`81`** | **`279`** | **`22.50%`** | **`$3,320.87`**（`0.43%`） | **`-$5,148.52`** | **`27/27`（`100.0%`）** | **`-$12,787.70`** |

强上无门禁硬规则在全部 **27/27（100%）** 成本假设网格下全数亏损（最优情景仍亏 `-$299.35`）。这证明 `R01–R03` 0 条启用并非策略缺失，而是统计门禁正常拦截了高误伤直拦规则。

### 2. 多容量成本权衡与 `5.0%` 过扩容失效边界

在 27 组压力测试网格（审核成本 `{$5, $10, $20}` × 误拦摩擦 `{$10, $25, $50}` × 损失挽回率 `{0.35, 0.55, 0.75}`，人工复核摩擦权重 `0.20`）的基准情景（**`$10` 审核 / `$25` 摩擦 / `55%` 挽回**）下，扩容呈现明显的先升后降拐点：

| 日容量 | 策略 | 人工复核 | 误复核好客 | 命中欺诈 | 精准率 | 敞口捕获率 | 基准净收益代理 | 相对 `model_only` 差值 | 27 格亏损数（占比） | 最差情景净收益代理 |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5% | `模型+R09` | 702 | 427 | 275 | 39.17% | 6.01% | `+$16,689.41` | `+$829.88` | `1/27`（`3.7%`） | `-$1,863.56` |
| 1.0% | `模型+R09` | 1,427 | 895 | 532 | 37.28% | 9.94% | `+$23,968.32` | `+$1,328.54` | `3/27`（`11.1%`） | `-$10,308.80` |
| **2.0%** | **`模型+R09`** | **2,881** | **1,944** | **937** | **32.52%** | **15.38%** | **`+$27,559.39`（达峰）** | `+$887.75` | **`6/27`（`22.2%`）** | `-$35,003.12` |
| **5.0%** | **`模型+R09`** | **7,243** | **5,537** | **1,706** | **23.55%** | **25.79%** | **`+$10,713.36`（骤降）** | `+$1,066.70` | **`14/27`（`51.8%`）** | **`-$129,702.87`** |

- **过扩容失效**：日容量从 **`2.0%` 扩至 `5.0%`** 后，虽然敞口覆盖升至 `25.79%`，但基准净收益代理骤降 **`$16,846.03`**（`+$27,559.39 → +$10,713.36`），亏损网格飙升至 **`14/27`（`51.8%`）**，最差亏损 **`-$129,702.87`**。
- **排序敏感性观察**：软规则 `R09` 的 `+0.05` 排序加权在离线代理模拟中相对 `model_only` 存在小幅正差值，但在 `0.5%` 容量下命中欺诈数反而少 `3` 笔（`275` vs `278`）。

### 3. 时间块稳定性与实盘误报/漏报案例复盘

- **跨块漂移（Block 5 → Block 6）**：基础欺诈率由 `3.34%` 升至 `3.58%`；`1.0%` 容量下 `模型+R09` 精准率稳定在 **`37.06% → 37.50%`**，但敞口捕获率由 **`11.17%` 降至 `8.71%`**，日阈值中位数由 **`0.3347` 下移至 `0.3123`**，提示静态阈值无法替代按日动态监控。
- **75 笔实盘误报/漏报抽样（`1.0%` 日容量）**：
  - `AUDIT_FALSE_POSITIVE`（高分正常误报 **`25` 笔**）：金额代理中位 **`$150.00`**、最高 **`$500.00`**，`risk_score` 中位 `0.5075`（`5` 笔受 `R09` 加权），暴露中大额正常交易被误推复核的体验摩擦；
  - `AUDIT_FALSE_NEGATIVE`（高额漏判欺诈 **`20` 笔**）：金额代理中位 **`$2,210.47`**、最高 **`$3,822.95`**，最大单笔 **`TransactionID=3455844`（`$3,822.95`，`risk_score=0.0071`，无规则命中直接放行 `APPROVE`）**；
  - `REVIEW_QUEUE_TOP`（队首复核 **`30` 笔**）：`11` 欺诈 / `19` 正常，金额代理中位仅 `$45.74`、最高 `$250.00`。这直接揭示了纯概率排序对“低分大额欺诈”的盲区，下一步应验证期望损失排序（`calibrated_pd × amount_proxy`）与大额兜底通道。

### 核心产出与分析报告

| 产出文件 | 内容说明 |
| :--- | :--- |
| [`docs/business_review_memo.md`](docs/business_review_memo.md) | 策略评审与上线方案文档：BRD、KPI 分层、门禁反事实复盘、队列契约与影子模式/灰度/熔断方案 |
| [`reports/fraud_strategy_tradeoff_report.md`](reports/fraud_strategy_tradeoff_report.md) | 完整策略权衡报告：规则门禁明细、多容量对比、27 格负收益边界、Block 5 vs 6 稳定性与典型 FP/FN 案例表 |
| [`artifacts/policy_cost_capacity_sensitivity.csv`](artifacts/policy_cost_capacity_sensitivity.csv) | 1,296 行敏感性明细（`3` 时间范围 × `4` 容量 × `4` 策略 × `27` 成本假设格） |
| [`artifacts/review_queue_and_error_cases_sample.csv`](artifacts/review_queue_and_error_cases_sample.csv) | 审核队列与典型误报/漏报样本（75 笔，含复核结论跟踪列：`30 REVIEW_QUEUE_TOP` + `25 AUDIT_FALSE_POSITIVE` + `20 AUDIT_FALSE_NEGATIVE`，字段含 `analyst_verdict`、`confirmed_fraud_flag`、`customer_friction_flag`、`disposition_notes`） |

---

<p align="center">
  <a href="https://hajimider.github.io/ai-fraud-dual-engine-copilot/">
    <img src="docs/portal_overview.png" alt="01 · 模型/规则总览与日容量离线回测 — 交易反欺诈模型/规则离线回测与案件研判台" width="100%" />
  </a>
</p>

> **01 · 模型/规则总览与日容量离线回测**（点击图片体验[在线静态门户](https://hajimider.github.io/ai-fraud-dual-engine-copilot/)）
> 顶部 KPI 条汇总全量运行口径：`590,540` 笔 IEEE-CIS 交易（欺诈率 `3.50%`）、`182 日 · 7 块`、`盲测 ROC-AUC 0.8243 / 0.8223`、Wilson 门禁 **`硬 0 · 软 1 (R09)`（直拦为零）** 及 10 并发 **内存仓储** 评分 `p95 23.7 ms`。中部提供可切换指标（Recall / Precision / 潜在欺诈金额覆盖占比 / FPR）的四档日容量回测柱状图，以及明确标注**给定假设下的离线净收益模拟**的 24 格经济净收益敏感性热力图（1% 预算模拟净收益 `29.5k ~ 76.2k`，与上文 27 格策略成本压力测试网格参数口径不同）。底部给出固定复核阈值 `τ = 0.38394024`（触发复核 `740 / 145,367` 笔，盲测 Recall `6.18%` / Precision `42.03%`，四档预算超限日数 `19 / 3 / 0 / 0` 天）与 Block 0–6 互斥样本分布表。

---

## 背景与时序切分

在 590,540 笔公开 IEEE-CIS 交易（182 个相对日、20,663 笔欺诈、整体欺诈率 3.50%）上做反欺诈回测时，主要约束来自欺诈标签延迟到达与人工复核容量有限。如果直接随机切分或使用全期聚合特征，历史特征会提前吸收未来标签信息，导致离线评估明显偏乐观。

本项目统一设置 7 天标签成熟延迟（`available_at = max(t + 604800, 实际到达秒)`），按 `(TransactionDT, TransactionID)` 排序并切分为 7 个 26 日时序块（Block 0–6），使训练、概率校准、规则门禁与盲测区间互不重叠：

| 时序块 | 相对日区间 | 用途 | 样本数 | 欺诈数 | 欺诈率 |
| --- | --- | --- | ---: | ---: | ---: |
| Block 0–2 | Day 0–77 | 模型拟合子集（`fit`） | 259,682 | 8,566 | 3.30% |
| Block 3 | Day 78–103 | 时序验证选参（`val`） | 63,163 | 2,243 | 3.55% |
| Block 0–3 合并 | Day 0–103 | 终模重拟合（`train_full`，`available_at < Block 4 起点`） | 343,697 | 11,637 | 3.39% |
| Block 4 前 10 日 | Day 104–113 | 正斜率 Platt 概率校准（`calib`） | 29,910 | 1,309 | 4.38% |
| Block 4 第 10–19 日 | Day 114–122 | 11 条候选规则门禁与阈值选择（`policy`） | 27,948 | 1,252 | 4.48% |
| Block 4 末 7 日 | Day 123–129 | 标签成熟缓冲（`buffer`） | 21,717 | 717 | 3.30% |
| Block 5–6 | Day 130–181 | 样本外盲测与日容量回测（`blind_test`） | 145,367 | 5,033 | 3.46% |

特征计算仅使用左闭右开的历史窗口 `[t-86400, t)` 与 `[t-604800, t)`，同一秒内到达的交易共享只含过去的快照，并在该秒结束后批量推进状态。`card1`、`P_emaildomain`、`DeviceInfo`、`addr1` 四类实体分别以带密钥摘要索引，缺失值保留独立标志位，不会聚合成公共实体。

全量离线流水线（`full_20261226T135612Z`）总耗时 93.034 秒：数据读取校验 10.376 秒、逐秒可见性特征回放 37.475 秒、双模型训练校准 41.741 秒、规则编译 0.235 秒、盲测回测 1.101 秒、80 题离线回归 1.671 秒（80 题配对评测在线组耗时另计 `167.54` 秒）。

---

## 系统流程图

<img src="docs/architecture_flow.png" alt="交易反欺诈离线回测、模型/规则融合与案件研判原型流水线架构图：从 IEEE-CIS 590,540 笔交易、7 天标签成熟与按时序可见性回放，经 R01–R11 Wilson 95% 门禁（强规则 0 条、软规则仅 R09）与 LightGBM/XGBoost Platt 校准融合，写入本机 PG 18 演示库与 FastAPI，联动 80 道合成夹具端到端 78/80（其中 40 道进入 deepseek-v4.1-flash-1214 LLM 研判通过 38/40，40 道由接口前置拒绝 20×409/10×403/10×404 全部通过，McNemar p=0.5）配对评测、字段路径核对研判卡与双模 ECharts 门户" width="100%" />

矢量源文件见 [`docs/architecture_flow.svg`](docs/architecture_flow.svg)。

---

## 门户预览

在线静态演示直达：[**https://hajimider.github.io/ai-fraud-dual-engine-copilot/**](https://hajimider.github.io/ai-fraud-dual-engine-copilot/)

执行 `python scripts/build_portal.py` 会将 `artifacts/portal_snapshot.json` 编译为单文件静态页面 `portal/index.html`（内置 SVG 图标，外部仅引用 Apache ECharts 5.5.1 CDN）。门户启动时探测同源 `GET /healthz`（1500 ms 超时）：本机服务在线时可联调评分与研判表单，通过 GitHub Pages 或 `file://` 打开时以静态交互快照运行。首页总览（**01 · 模型/规则总览与日容量离线回测**）见页首大图，其余三个视图如下：

<table width="100%">
  <tr>
    <td>
      <img src="docs/portal_rules.png" alt="02 · 模型对比、Platt 校准与 R01–R11 Wilson 95% 规则门禁" width="100%" style="height: auto;" />
      <p><b>02 · 模型对比、校准与规则门禁</b><br />
      上半区并排对比 LightGBM（主模型）与 XGBoost（对照组）的盲测指标（PR-AUC <code>0.1967</code> vs <code>0.2152</code>、ROC-AUC <code>0.8223</code> vs <code>0.8243</code>、Brier 校准后 <code>0.0303</code> vs <code>0.0300</code>、ECE <code>0.0029</code> vs <code>0.0013</code>），支持在 <code>盲测 Block 5–6</code> 与 <code>校准片 Block 4</code> 间切换 10 箱等频 Platt 可靠性曲线，按约定不根据盲测结果事后换模。下半区展示 R01–R11 在 Block 4 策略片（27,948 笔）上的 Wilson 95% 下界与精确率菱形标记：三条强规则 R01–R03 全部停用（R01 下界仅 <code>0.0672</code>、R02/R03 支持数不足 30），仅软规则 <code>R09</code>（<code>n=81</code>、命中 <code>16</code>、下界 <code>0.1254</code>、增量覆盖 <code>1.28%</code>）通过并启用，样本数小于 10 的规则隐去精确率显示 <code>已抑制 (&lt;10)</code>。</p>
    </td>
  </tr>
  <tr>
    <td>
      <img src="docs/portal_copilot.png" alt="03 · 全局 SHAP Top 12、10 并发内存压测与字段路径研判卡" width="100%" style="height: auto;" />
      <p><b>03 · 实时评分、SHAP 与研判台</b><br />
      上方左图展示 LightGBM 全局 TreeSHAP Top 12 边际贡献（单位 <code>log_odds</code>，可切换 <code>平均绝对贡献</code> / <code>有符号均值</code>，前两位特征为 <code>amt_decimal 0.4633</code> 与 <code>card_mature_rate 0.3635</code>）；右图展示 10 并发 · 1,000 笔压测分位，并在图题和注释中显式标注 <code>backend=memory</code>（<code>645.53 RPS · err 0</code>，画像点查 <code>p95 0.519 ms</code>、全链路评分 <code>p95 23.71 ms</code>，不代表 PostgreSQL 生产库网络与磁盘 SLA）。中部展示 5 张明确标注 <code>合成示例 · 非真实交易</code> 的研判卡（覆盖 REJECT、REVIEW、<code>409 NOT_REVIEWABLE</code> 与 <code>403 FORBIDDEN</code> 拒绝路径），当前选中的 <code>SYN-CASE-01</code> 逐行列出字段路径核对（RFC 6901 JSON Pointer，如 <code>/rules/hard_hits_count</code>、<code>/decision/calibrated_pd</code>、<code>/contributions/shap_top3/0/contribution</code>）与 <code>VERIFIED</code> 状态。底部为同源 <code>POST /v1/risk/score</code> 与 <code>POST /v1/copilot/investigate</code> 调试表单，离线快照模式下禁用请求并提示 <code>/healthz HTTP 404</code>。</p>
    </td>
  </tr>
  <tr>
    <td>
      <img src="docs/portal_eval.png" alt="04 · 80 题统计驱动 AI 评测（在线组 vs 离线配对对比）" width="100%" style="height: auto;" />
      <p><b>04 · 80 题统计驱动 AI 评测</b><br />
      顶部横幅明确标识 <code>paired_offline_vs_online · deepseek-v4.1-flash-1214</code>，展示基于已保存运行摘要（<code>artifacts/eval_summary.json</code>）的 80 道合成夹具配对结果：<strong>80 道合成夹具端到端 78/80，其中 40 道进入 LLM 研判通过 38/40，40 道由接口前置拒绝（20 个 409、10 个 403、10 个 404）全部通过</strong>（在线组耗时 <code>167.54s</code>）。四张 KPI 卡与双分组柱图对比 4 类分层（每层 20 题）与 4 项指标：在线组主终点 <code>78/80 (97.5%)</code>、动作准确 <code>78/80 (97.5%)</code>、数值零幻觉 <code>38/40 (95.0%)</code>、证据链 <code>78/80 (97.5%)</code>、陷阱题误拒率 <code>0/20 (0.0%)</code>；其中 <code>hard_rule_reject</code> 层配置预算 8 秒，2 例 TIMEOUT 安全拒答（<code>FALSE_REFUSAL:TIMEOUT × 2</code>，未产生幻觉数值），其余 3 层均为 <code>20/20</code>。底部记录题库 <code>cases + gold_labels</code> SHA-256 摘要（未覆盖 <code>fixtures</code>）、双侧精确 McNemar 检验（<code>b=2, c=0, p=0.5000</code>）与 10,000 次分层配对 Bootstrap（<code>Δ=-2.50pp</code>，95% CI <code>[-6.25pp, 0.00pp]</code>）。</p>
    </td>
  </tr>
</table>

---

## 全量实验结果

### 模型盲测表现（Block 5–6，145,367 笔交易，5,033 笔欺诈）

LightGBM 为默认加载的主模型，XGBoost 为对照组，两者使用完全相同的 45 维防未来信息泄露特征、标签与时间切分，各自在 Block 4 校准片上拟合正斜率 Platt 校准器。

| 模型 | 角色 | Block 3 验证 PR-AUC | 盲测 PR-AUC | 盲测 ROC-AUC | Brier（原始） | Brier（校准后） | ECE（10 箱） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LightGBM | 主模型 | 0.1684 | 0.1967 | 0.8223 | 0.0420 | 0.0303 | 0.0029 |
| XGBoost | 对照组 | 0.2256 | 0.2152 | 0.8243 | 0.0453 | 0.0300 | 0.0013 |

在这组 45 维统计特征上，XGBoost 盲测 PR-AUC 高出 0.0185、ROC-AUC 高出 0.0020，校准后 ECE 更低。按训练前锁定的盲测约束，本机服务默认仍加载 LightGBM 模型包，不依据盲测结果事后切换主模型。

### 10 并发同机压测延迟（内存仓储口径）

使用 `fraud-copilot benchmark --mode full --requests 1000 --concurrency 10 --warmup 30`（**`backend=memory`**，12 CPU，Windows AMD64，Python 3.10.22）实测：

| 指标 | p50 | p95 | p99 | 均值 | 约定目标 |
| --- | ---: | ---: | ---: | ---: | --- |
| 画像点查延迟 | 0.227 ms | 0.519 ms | 1.025 ms | 0.280 ms | p95 ≤ 10 ms（内存态达成） |
| 全链路评分延迟 | 9.837 ms | 23.707 ms | 31.712 ms | 11.169 ms | p95 ≤ 100 ms（内存态达成） |

全过程 1,000 次请求耗时 1.549 秒，吞吐 645.53 RPS，错误数为 0。该数字仅反映本机内存仓储与 FastAPI 评分链路性能，不代表生产 PostgreSQL 18 的网络/磁盘并发 SLA。真实 PostgreSQL 18 建表、幂等写入与回滚路径已通过集成测试验证。

---

## 规则门禁与回测

### R01–R11 Wilson 95% 下界门禁结果（Block 4 策略片，27,948 笔）

候选规则要求支持数 ≥ 30，且强规则 Wilson 95% 置信下界 ≥ 0.80、软规则下界 ≥ 0.10 才可启用；样本数小于 10 的规则隐去精确率数值。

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

在 7 天标签成熟延迟与 `Wilson ≥ 0.80` 门禁下，**三条强规则 R01–R03 全部未通过，强规则启用 0 条**，程序自动置 `hard_reject_verified = false`，因此回测与接口的硬直拦笔数均为 **0**。最终仅启用 **1 条软规则（`R09`）**，融合排序分为 `q = min(1, calibrated_pd + 0.05 * min(S, 3))`。

### Block 5–6 日容量离线回测对比（52 个相对日汇总）

| 日预算 | 引擎 | 总容量 | 未用容量 | 干预笔数 | 命中欺诈 | Recall | Precision | FPR | 潜在金额覆盖 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5% | 纯规则 | 702 | 288 | 414 | 74 | 1.47% | 17.87% | 0.24% | 3.74% |
| 0.5% | 纯模型 | 702 | 0 | 702 | 278 | 5.52% | 39.60% | 0.30% | 5.82% |
| 0.5% | 模型+R09 | 702 | 0 | 702 | 275 | 5.46% | 39.17% | 0.30% | 6.01% |
| 1.0% | 纯规则 | 1,427 | 998 | 429 | 76 | 1.51% | 17.72% | 0.25% | 3.87% |
| 1.0% | 纯模型 | 1,427 | 0 | 1,427 | 531 | 10.55% | 37.21% | 0.64% | 9.63% |
| 1.0% | 模型+R09 | 1,427 | 0 | 1,427 | 532 | 10.57% | 37.28% | 0.64% | 9.94% |
| 2.0% | 纯规则 | 2,881 | 2,452 | 429 | 76 | 1.51% | 17.72% | 0.25% | 3.87% |
| 2.0% | 纯模型 | 2,881 | 0 | 2,881 | 936 | 18.60% | 32.49% | 1.39% | 15.17% |
| 2.0% | 模型+R09 | 2,881 | 0 | 2,881 | 937 | 18.62% | 32.52% | 1.39% | 15.38% |
| 5.0% | 纯规则 | 7,243 | 6,814 | 429 | 76 | 1.51% | 17.72% | 0.25% | 3.87% |
| 5.0% | 纯模型 | 7,243 | 0 | 7,243 | 1,704 | 33.86% | 23.53% | 3.95% | 25.54% |
| 5.0% | 模型+R09 | 7,243 | 0 | 7,243 | 1,706 | 33.90% | 23.55% | 3.95% | 25.79% |

说明：`captured_amount_share` 为队列覆盖的潜在欺诈金额占比；由于硬规则全部停用，实际直拦金额占比为 0%。模型融合在 1%、2%、5% 预算下相对纯模型的微弱差异来自软规则 `R09` 对排序分的 `+0.05` 加权（0.5% 预算下命中数反而少 3 笔，金额覆盖略高）。在 24 格参数假设（`h∈{0.5, 0.8, 1.0}`, `c∈{1, 5}`, `w∈{10, 50}`, `u∈{0.00, 0.05}`）下，1% 预算融合策略相对纯规则差值区间为 `17,374.11 ~ 46,440.23`，相对纯模型差值区间为 `1,203.22 ~ 2,408.96`（**给定假设下的离线净收益模拟**，不代表真实业务挽损或因果收益）。

因无法预知日终 Top-K 排序，本机评分接口采用 Block 4 策略片非直拦交易 `q` 的 99% 分位数 **`τ = 0.38394024`** 作为固定复核阈值。该阈值在 Block 5–6 触发复核 740 笔（Recall 6.18%、Precision 42.03%、FPR 0.31%、潜在金额覆盖 6.11%），对照 0.5% / 1% / 2% / 5% 日预算时超限日数依次为 19 / 3 / 0 / 0 天。

---

## 接口与案件研判

本机 FastAPI 演示服务（`src/fraud/api/app.py`）提供三个端点，请求与响应由 Pydantic v2 校验（`extra="forbid"`，拒绝布尔冒充数值及非有限浮点）：

- `GET /healthz`：检查数据库连通性、迁移版本、模型包加载状态与当前水位，异常返回 503。
- `POST /v1/risk/score`：接收单笔交易字段（`transaction_id`, `transaction_dt`, `transaction_amt`, `card1`, `p_emaildomain`, `device_info`, `addr1`），在同一事务内写入原始交易、待发布窗口增量、证据快照与审计日志，返回 `trace_id`、`risk_score`、`calibrated_pd`、`rules_hit`、`shap_top3`、`action`、`policy_version`。同摘要重试返回原 `trace_id`，摘要冲突或早于已封存水位返回 409，审计写入失败回滚并返回 503。
- `POST /v1/copilot/investigate`：接收 `trace_id`、`question`、`mode`（`offline` / `online`）及 `Authorization: Bearer <token>` 请求头。先做角色与案件范围鉴权（未授权返回 403 `FORBIDDEN`），再拦截原决策为 `APPROVE` 的案件（返回 409 `NOT_REVIEWABLE`），最后才调用只读证据工具并执行**字段路径核对（RFC 6901 JSON Pointer）**，输出 `CaseInvestigationCard`。

### 80 题合成夹具配对评测（在线组 vs 离线确定性回归）

评测集包含 `hard_rule_reject`、`model_soft_review`、`low_risk_approve_trap`、`unauthorized_or_missing` 四个分层，每层 20 题（`benchmark_digest = 3dc240589d1e0a21864b3bb26bb163889c4bb1a83fec69344496e509abb8472c`，为 `cases + gold_labels` 摘要，未覆盖 `fixtures`）。以下 `deepseek-v4.1-flash-1214` 78/80 记录基于已保存运行摘要产物 `artifacts/eval_summary.json`（`offline_regression_only = false`，限制 ≤4 次只读工具调用、配置预算 8 秒，2 例 TIMEOUT 安全拒答、字段路径校验，在线组耗时 `167.54s`）：**80 道合成夹具端到端 78/80，其中 40 道进入 LLM 研判通过 38/40，40 道由接口前置拒绝（20 个 409、10 个 403、10 个 404）全部通过**：

| 指标 | 离线确定性回归 | 在线组（`deepseek-v4.1-flash-1214`） |
| --- | ---: | ---: |
| `primary_endpoint` | 80 / 80（100.0%） | **78 / 80（97.5%）** |
| `action_accuracy` | 80 / 80（100.0%） | 78 / 80（97.5%） |
| `numeric_zero_hallucination` | 40 / 40（100.0%） | 38 / 40（95.0%，返回数值 **0 幻觉**） |
| `evidence_chain_pass_rate` | 80 / 80（100.0%） | 78 / 80（97.5%） |
| `false_reject_rate` | 0 / 20（0.0%，`false_refusal_count=0`） | 0 / 20（0.0%，`false_refusal_count=2`） |

- **分层结果**：**80 道合成夹具端到端 78/80，其中 40 道进入 LLM 研判通过 38/40**（`hard_rule_reject` **`18 / 20`**，配置预算 8 秒，2 例 TIMEOUT 安全拒答，未产生任何幻觉数值或越权改判；`model_soft_review` **`20 / 20`**），**40 道由接口前置拒绝（20 个 409、10 个 403、10 个 404）全部通过**（`low_risk_approve_trap` **`20 / 20`**、`unauthorized_or_missing` **`20 / 20`**）。
- **2 例失败说明**：`numeric_zero_hallucination` 记 `38/40` 系上述 2 例超时拒答未返回必需字段路径（`MISSING_REQUIRED_POINTER`），所有实际输出的数值中 **0 例幻觉**。
- **配对统计检验**：双侧精确 McNemar 检验 `b=2, c=0, discordant=2, p=0.500000`；10,000 次分层配对 Bootstrap（`seed=2026`）在线减离线差值 **`Δ = -2.50 pp`**，95% CI **`[-6.25 pp, 0.00 pp]`**（置信区间包含 0，无统计显著差异）。

---

## 快速启动

### 本地 Python 环境

```bash
python -m pip install -e ".[dev]"

# 1. 运行 12,000 笔合成演示流水线（默认隔离至 artifacts/demo/）
fraud-copilot run-all --demo

# 2. 运行 590,540 笔真实 IEEE-CIS 全量离线流水线（只读读取数据目录）
fraud-copilot run-all --full --raw-dir /path/to/ieee

# 3. 执行 80 题离线回归评测与 10 并发内存仓储压测
fraud-copilot eval --mode offline
fraud-copilot benchmark --mode full --requests 1000 --concurrency 10

# 4. 重新编译单文件交互门户
python scripts/build_portal.py

# 5. 启动本机同源 FastAPI + 静态门户演示服务
fraud-copilot serve --mode full --host 127.0.0.1 --port 8000
```

### Docker Compose 本机编排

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

默认测试套件覆盖时序边界与 7 天成熟队列、规则门禁与日容量回测、API 幂等/鉴权/审计回滚、80 题评测与配对统计、快照脱敏扫描及 PostgreSQL 18 集成测试（若未提供 PostgreSQL 连接则对应集成用例自动跳过）。

---

## 目录结构

```text
ai-fraud-dual-engine-copilot/
├── artifacts/
│   ├── eval_summary.json                         # 80 题配对评测摘要
│   ├── policy_cost_capacity_sensitivity.csv      # 1,296 行多容量成本敏感性网格
│   └── review_queue_and_error_cases_sample.csv   # 75 笔审核与 FP/FN 审计样本（含反馈契约列）
├── docs/
│   ├── architecture_flow.svg     # 流水线矢量架构图
│   ├── architecture_flow.png     # 流水线高清渲染图（2x DPR）
│   ├── architecture_spec.md      # 架构、时序与评测设计说明
│   ├── business_review_memo.md   # 业务评审备忘录（BRD、反事实复盘、上线设计稿）
│   └── portal_*.png              # 门户四视图截图
├── reports/
│   └── fraud_strategy_tradeoff_report.md  # 策略权衡、成本敏感性与误报/漏报审计报告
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
│   ├── api/                      # FastAPI 路由与 Pydantic v2 校验
│   ├── copilot/                  # 只读证据工具、编排器与字段路径核验
│   ├── evaluation/               # 80 题评测执行与精确 McNemar / Bootstrap 统计
│   ├── portal/                   # 快照脱敏导出校验与内存并发压测
│   ├── cli.py                    # fraud-copilot 命令行入口
│   └── pipeline.py               # 端到端离线流水线
├── tests/                        # 单元测试与 PostgreSQL 18 集成测试
├── compose.yaml                  # db / migrate / pipeline / api 本机编排
├── Dockerfile
└── pyproject.toml
```

---

## 数据边界与局限

- **公开数据集与离线属性**：全部实验基于公开 IEEE-CIS 交易数据集（590,540 笔）离线完成，未接入真实企业生产交易流，不包含任何雇主背书或线上实时风控承诺。
- **硬规则启用情况**：在 7 天标签成熟延迟与 `Wilson 95% 下界 ≥ 0.80` 门禁下，三条候选强规则 `R01–R03` 均未通过（自动直拦 `0` 笔）；仅软规则 `R09`（`wilson_95_lb = 0.125408`）通过门禁。
- **非因果增益**：软规则 `R09` 叠加 `+0.05` 后的离线指标差值属给定参数假设下的排序敏感性结果，不构成线上真实挽损或因果增益。
- **概率与排序分口径**：`calibrated_pd` 为 Block 4 Platt 校准后的概率估计；`q_score`（`min(1, calibrated_pd + 0.05 * R09)`）为叠加软规则权重后的运营排序分，并非已校准的后验概率。
- **金额与净收益代理**：所有收益网格均以 `TransactionAmt` 作为毛敞口代理计算离线净收益模拟（27 格策略成本压力测试网格与门户 24 格热力图参数口径不同），不等于真实拒付净挽损。
- **压测环境边界**：`p95 = 0.519 ms / 23.707 ms`、`645.53 RPS` 的 10 并发压测运行在内存仓储（`backend=memory`）下，用于验证本机服务链路开销，不代表 PostgreSQL 生产库的网络与磁盘 SLA。
- **80 题合成夹具与历史汇总边界**：在线配对评测（`deepseek-v4.1-flash-1214`，端到端 `78/80`：`40` 题进入 LLM 通过 `38/40` + `2` 例 `TIMEOUT` 安全拒答，`40` 题由接口前置拒绝全部通过）基于已保存运行摘要 `artifacts/eval_summary.json` 及合成夹具，且 `benchmark_digest` 仅覆盖 `cases + gold_labels`（未覆盖 `fixtures`），不可外推为开放域真实客诉的可靠性保证。
- **上线方案状态**：[`docs/business_review_memo.md`](docs/business_review_memo.md) 中的影子模式、灰度放量、回滚与熔断条款属于上线规划设计，当前尚未在生产环境实施。
