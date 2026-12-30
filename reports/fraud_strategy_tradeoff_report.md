# Fraud Decisioning Strategy Trade-Off, Cost Sensitivity & Error Audit Report

- **Run Scope**: `mode=full` | `run_id=full_20261226T135612Z` | `bundle_version=full-9a893d122b36ed81` | `policy_version=pol-full-v1.0-284b60a99f7e`
- **Out-of-Sample Blind Test (Block 5-6)**: `145,367` transactions, `5,033` frauds (`3.462%`), total fraud `TransactionAmt` exposure proxy `$781,465.28`
- **Sensitivity Grid CSV**: `artifacts/policy_cost_capacity_sensitivity.csv`
- **Auditable Review Queue & Error Sample CSV**: `artifacts/review_queue_and_error_cases_sample.csv`

## 1. Measurement Boundaries & Methodological Guardrails

| Dimension | What This Audit Measures | What It Does NOT Claim |
| :--- | :--- | :--- |
| **Score Semantics** | `calibrated_pd` is LightGBM Platt-calibrated probability on Block 4 (days 0-9); `risk_score` (`q_score = min(1, calibrated_pd + 0.05 * R09)`) is an operational **risk ranking score**. | `q_score` is **not** a calibrated posterior probability; adding `+0.05` intentionally shifts ranking priority for R09 hits. |
| **Evaluation Regime** | Offline point-in-time replay on Block 5-6 (`available_at < t` with 7-day label maturity) under fixed daily review capacities `K = floor(b * N_day)`. | Not a live production A/B test; real ops latency, analyst fatigue, and adversarial adaptation are outside offline replay. |
| **Economic Proxy** | `TransactionAmt` scaled by `loss_recovery_factor` (`0.35 / 0.55 / 0.75`), minus `manual_review_cost` (`$5 / $10 / $20`) and `false_block_friction_cost` (`$10 / $25 / $50`; `100%` on hard auto-blocks, `20%` on manual review false positives). | `TransactionAmt` is an **exposure proxy**, not net chargeback profit (interchange, dispute fees, representment recovery, and long-term customer LTV churn vary by issuer). |

## 2. Rule-Gate Audit: Why Hard Rules `R01-R03` Yield 0 Auto-Blocks

Candidate rules `R01-R11` are gated on the Block 4 policy slice using a 95% Wilson lower bound (`>= 0.80` for hard auto-reject rules, `>= 0.10` for soft boost rules) and `support >= 30`. All three hard rules (`R01-R03`) failed the statistical gate (`0` auto-blocks in production policy); only soft rule `R09` passed (`wilson_95_lb = 0.125408`, `+0.05` additive score boost).

| Rule | Tier | Policy Support | Policy Bad | Policy Precision | Wilson 95% LB | Gate Status | Blind Hits | Blind Frauds | Blind Precision | Blind Fraud Amt Proxy |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| `R01` | hard | 42 | 6 | 14.29% | 0.067160 | DISABLED (wilson_lb<0.80 (0.0672)) | 356 | 78 | 21.91% | $3,212.97 |
| `R02` | hard | 1 | 1 | 100.00% | 0.206549 | DISABLED (support<30 (1)) | 4 | 3 | 75.00% | $107.90 |
| `R03` | hard | 0 | 0 | N/A | 0.000000 | DISABLED (support<30 (0)) | 0 | 0 | N/A | $0.00 |
| `R04` | soft | 280 | 0 | 0.00% | 0.000000 | DISABLED (wilson_lb<0.10 (0.0000)) | 1,739 | 9 | 0.52% | $369.95 |
| `R05` | soft | 0 | 0 | N/A | 0.000000 | DISABLED (support<30 (0)) | 0 | 0 | N/A | $0.00 |
| `R06` | soft | 0 | 0 | N/A | 0.000000 | DISABLED (support<30 (0)) | 3 | 0 | 0.00% | $0.00 |
| `R07` | soft | 0 | 0 | N/A | 0.000000 | DISABLED (support<30 (0)) | 0 | 0 | N/A | $0.00 |
| `R08` | soft | 780 | 47 | 6.03% | 0.045614 | DISABLED (wilson_lb<0.10 (0.0456)) | 4,244 | 220 | 5.18% | $135,489.31 |
| `R09` | soft | 81 | 16 | 19.75% | 0.125408 | ENABLED | 429 | 76 | 17.72% | $30,222.36 |
| `R10` | soft | 0 | 0 | N/A | 0.000000 | DISABLED (support<30 (0)) | 33 | 6 | 18.18% | $2,950.00 |
| `R11` | soft | 1 | 0 | 0.00% | 0.000000 | DISABLED (support<30 (1)) | 9 | 0 | 0.00% | $0.00 |

> **Ungated Counterfactual (`R01-R03` forced without Wilson gate on Block 5-6)**: Would auto-block `360` transactions, catching only `81` frauds (`22.50%` precision, `$3,320.87` exposure proxy) while falsely blocking `279` legitimate customers. Keeping `R01-R03` gated at `0` auto-blocks prevents unverified customer harm.

## 3. Multi-Capacity Strategy Comparison (Block 5-6 Blind Test)

| Capacity | Strategy | Auto-Blocks | Manual Reviews | Good Customers Frictioned | Frauds Caught | Precision | Recall | Amount Capture | Base Net Value Proxy ($10 rev / $25 fric / 0.55 rec) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5% | `model_only` | 0 | 702 | 424 | 278 | 39.60% | 5.52% | 5.82% | $15,859.53 |
| 0.5% | `dual_engine_model_plus_r09` | 0 | 702 | 427 | 275 | 39.17% | 5.46% | 6.01% | $16,689.41 |
| 0.5% | `hard_rules_gated_r01_r03` | 0 | 0 | 0 | 0 | N/A | 0.00% | 0.00% | $0.00 |
| 0.5% | `hard_rules_forced_ungated_r01_r03` | 360 | 0 | 279 | 81 | 22.50% | 1.61% | 0.43% | $-5,148.52 |
| 1.0% | `model_only` | 0 | 1,427 | 896 | 531 | 37.21% | 10.55% | 9.63% | $22,639.78 |
| 1.0% | `dual_engine_model_plus_r09` | 0 | 1,427 | 895 | 532 | 37.28% | 10.57% | 9.94% | $23,968.32 |
| 1.0% | `hard_rules_gated_r01_r03` | 0 | 0 | 0 | 0 | N/A | 0.00% | 0.00% | $0.00 |
| 1.0% | `hard_rules_forced_ungated_r01_r03` | 360 | 0 | 279 | 81 | 22.50% | 1.61% | 0.43% | $-5,148.52 |
| 2.0% | `model_only` | 0 | 2,881 | 1,945 | 936 | 32.49% | 18.60% | 15.17% | $26,671.64 |
| 2.0% | `dual_engine_model_plus_r09` | 0 | 2,881 | 1,944 | 937 | 32.52% | 18.62% | 15.38% | $27,559.39 |
| 2.0% | `hard_rules_gated_r01_r03` | 0 | 0 | 0 | 0 | N/A | 0.00% | 0.00% | $0.00 |
| 2.0% | `hard_rules_forced_ungated_r01_r03` | 360 | 0 | 279 | 81 | 22.50% | 1.61% | 0.43% | $-5,148.52 |
| 5.0% | `model_only` | 0 | 7,243 | 5,539 | 1,704 | 23.53% | 33.86% | 25.54% | $9,646.66 |
| 5.0% | `dual_engine_model_plus_r09` | 0 | 7,243 | 5,537 | 1,706 | 23.55% | 33.90% | 25.79% | $10,713.36 |
| 5.0% | `hard_rules_gated_r01_r03` | 0 | 0 | 0 | 0 | N/A | 0.00% | 0.00% | $0.00 |
| 5.0% | `hard_rules_forced_ungated_r01_r03` | 360 | 0 | 279 | 81 | 22.50% | 1.61% | 0.43% | $-5,148.52 |

## 4. Cost-Parameter Sensitivity & Negative-ROI Failure Regimes

Across the 27-cell cost grid (`manual_review_cost` in `{$5, $10, $20}` x `false_block_friction_cost` in `{$10, $25, $50}` x `loss_recovery_factor` in `{0.35, 0.55, 0.75}`, with manual-review friction weight `0.20`), high review volume at `5.0%` capacity exhibits sharp diminishing returns and frequent negative-ROI regimes:

| Capacity | Strategy | Negative-ROI Cells | Negative-ROI Share | Base Case Net Value | Worst-Case Net Value | Worst-Case Regime | Best-Case Net Value |
| ---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| 0.5% | `model_only` | 2/27 | 7.4% | $15,859.53 | $-2,371.21 | `rev=$20, fric=$50, rec=0.35` | $29,732.27 |
| 0.5% | `dual_engine_model_plus_r09` | 1/27 | 3.7% | $16,689.41 | $-1,863.56 | `rev=$20, fric=$50, rec=0.35` | $30,878.37 |
| 0.5% | `hard_rules_gated_r01_r03` | 0/27 | 0.0% | $0.00 | $0.00 | `rev=$5, fric=$10, rec=0.35` | $0.00 |
| 0.5% | `hard_rules_forced_ungated_r01_r03` | 27/27 | 100.0% | $-5,148.52 | $-12,787.70 | `rev=$5, fric=$50, rec=0.35` | $-299.35 |
| 1.0% | `model_only` | 3/27 | 11.1% | $22,639.78 | $-11,161.05 | `rev=$20, fric=$50, rec=0.35` | $47,513.60 |
| 1.0% | `dual_engine_model_plus_r09` | 3/27 | 11.1% | $23,968.32 | $-10,308.80 | `rev=$20, fric=$50, rec=0.35` | $49,320.43 |
| 1.0% | `hard_rules_gated_r01_r03` | 0/27 | 0.0% | $0.00 | $0.00 | `rev=$5, fric=$10, rec=0.35` | $0.00 |
| 1.0% | `hard_rules_forced_ungated_r01_r03` | 27/27 | 100.0% | $-5,148.52 | $-12,787.70 | `rev=$5, fric=$50, rec=0.35` | $-299.35 |
| 2.0% | `model_only` | 6/27 | 22.2% | $26,671.64 | $-35,574.86 | `rev=$20, fric=$50, rec=0.35` | $70,623.15 |
| 2.0% | `dual_engine_model_plus_r09` | 6/27 | 22.2% | $27,559.39 | $-35,003.12 | `rev=$20, fric=$50, rec=0.35` | $71,828.89 |
| 2.0% | `hard_rules_gated_r01_r03` | 0/27 | 0.0% | $0.00 | $0.00 | `rev=$5, fric=$10, rec=0.35` | $0.00 |
| 2.0% | `hard_rules_forced_ungated_r01_r03` | 27/27 | 100.0% | $-5,148.52 | $-12,787.70 | `rev=$5, fric=$50, rec=0.35` | $-299.35 |
| 5.0% | `model_only` | 14/27 | 51.8% | $9,646.66 | $-130,395.31 | `rev=$20, fric=$50, rec=0.35` | $102,395.63 |
| 5.0% | `dual_engine_model_plus_r09` | 14/27 | 51.8% | $10,713.36 | $-129,702.87 | `rev=$20, fric=$50, rec=0.35` | $103,840.58 |
| 5.0% | `hard_rules_gated_r01_r03` | 0/27 | 0.0% | $0.00 | $0.00 | `rev=$5, fric=$10, rec=0.35` | $0.00 |
| 5.0% | `hard_rules_forced_ungated_r01_r03` | 27/27 | 100.0% | $-5,148.52 | $-12,787.70 | `rev=$5, fric=$50, rec=0.35` | $-299.35 |

## 5. Time-Block Stability (Block 5 vs. Block 6)

| Time Block | Capacity | Strategy | Base Fraud Rate | Precision | Recall | Amount Capture | Cutoff Median | Cutoff P10-P90 | Cutoff Std |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| `BLOCK_5` | 0.5% | `model_only` | 3.34% | 37.61% | 5.43% | 7.04% | 0.3792 | 0.3579 - 0.4294 | 0.0288 |
| `BLOCK_6` | 0.5% | `model_only` | 3.58% | 41.60% | 5.61% | 4.60% | 0.3674 | 0.3301 - 0.4243 | 0.0398 |
| `BLOCK_5` | 0.5% | `dual_engine_model_plus_r09` | 3.34% | 36.47% | 5.26% | 6.89% | 0.3833 | 0.3598 - 0.4294 | 0.0280 |
| `BLOCK_6` | 0.5% | `dual_engine_model_plus_r09` | 3.58% | 41.88% | 5.65% | 5.14% | 0.3712 | 0.3441 - 0.4314 | 0.0390 |
| `BLOCK_5` | 1.0% | `model_only` | 3.34% | 37.20% | 10.94% | 11.17% | 0.3334 | 0.3101 - 0.3780 | 0.0289 |
| `BLOCK_6` | 1.0% | `model_only` | 3.58% | 37.22% | 10.19% | 8.09% | 0.3108 | 0.2809 - 0.3830 | 0.0364 |
| `BLOCK_5` | 1.0% | `dual_engine_model_plus_r09` | 3.34% | 37.06% | 10.90% | 11.17% | 0.3347 | 0.3101 - 0.3804 | 0.0290 |
| `BLOCK_6` | 1.0% | `dual_engine_model_plus_r09` | 3.58% | 37.50% | 10.27% | 8.71% | 0.3123 | 0.2809 - 0.3839 | 0.0369 |
| `BLOCK_5` | 2.0% | `model_only` | 3.34% | 33.19% | 19.70% | 17.39% | 0.2714 | 0.2339 - 0.2937 | 0.0238 |
| `BLOCK_6` | 2.0% | `model_only` | 3.58% | 31.78% | 17.57% | 12.95% | 0.2454 | 0.2203 - 0.3206 | 0.0379 |
| `BLOCK_5` | 2.0% | `dual_engine_model_plus_r09` | 3.34% | 33.13% | 19.65% | 17.68% | 0.2721 | 0.2339 - 0.2937 | 0.0245 |
| `BLOCK_6` | 2.0% | `dual_engine_model_plus_r09` | 3.58% | 31.92% | 17.65% | 13.08% | 0.2473 | 0.2203 - 0.3206 | 0.0372 |
| `BLOCK_5` | 5.0% | `model_only` | 3.34% | 23.19% | 34.58% | 28.33% | 0.1546 | 0.1287 - 0.1771 | 0.0195 |
| `BLOCK_6` | 5.0% | `model_only` | 3.58% | 23.86% | 33.18% | 22.76% | 0.1490 | 0.1219 - 0.1886 | 0.0259 |
| `BLOCK_5` | 5.0% | `dual_engine_model_plus_r09` | 3.34% | 23.25% | 34.66% | 28.82% | 0.1548 | 0.1287 - 0.1773 | 0.0196 |
| `BLOCK_6` | 5.0% | `dual_engine_model_plus_r09` | 3.58% | 23.86% | 33.18% | 22.75% | 0.1498 | 0.1240 - 0.1889 | 0.0259 |

## 6. Auditable Risk-Ops Review Queue & FP/FN Error Analysis

Exported `75` unique real blind-test cases at `1.0%` daily review capacity to `artifacts/review_queue_and_error_cases_sample.csv` with blank Risk-Ops feedback columns (`analyst_verdict`, `confirmed_fraud_flag`, `customer_friction_flag`, `disposition_notes`).

| Case Bucket | Exported Cases | Actual Fraud Count | Actual Legit Count | Median Amount Proxy | Max Amount Proxy | Median Risk Score | R09 Boosted Cases |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `REVIEW_QUEUE_TOP` | 30 | 11 | 19 | $45.74 | $250.00 | 0.5723 | 6 |
| `AUDIT_FALSE_POSITIVE` | 25 | 0 | 25 | $150.00 | $500.00 | 0.5075 | 5 |
| `AUDIT_FALSE_NEGATIVE` | 20 | 20 | 0 | $2,210.47 | $3,822.95 | 0.0520 | 1 |

### Representative High-Score False Positives (Customer Friction Audit)

| Transaction ID | Block/Day | Amount Proxy | Risk Score | Calibrated PD | Triggered Rules | Recommended Action |
| ---: | :--- | ---: | ---: | ---: | :--- | :--- |
| `3459569` | B5/D140 | $40.09 | 0.5428 | 0.5428 | `NONE` | `MANUAL_REVIEW` |
| `3445159` | B5/D134 | $28.16 | 0.5405 | 0.5405 | `NONE` | `MANUAL_REVIEW` |
| `3460709` | B5/D140 | $176.45 | 0.5397 | 0.4897 | `R09` | `MANUAL_REVIEW` |
| `3477262` | B5/D146 | $200.00 | 0.5348 | 0.5348 | `NONE` | `MANUAL_REVIEW` |
| `3531603` | B6/D165 | $15.98 | 0.5314 | 0.5314 | `NONE` | `MANUAL_REVIEW` |

### Representative High-Amount False Negatives (Missed Fraud Exposure Audit)

| Transaction ID | Block/Day | Amount Proxy | Risk Score | Calibrated PD | Triggered Rules | Recommended Action |
| ---: | :--- | ---: | ---: | ---: | :--- | :--- |
| `3455844` | B5/D138 | $3,822.95 | 0.0071 | 0.0071 | `NONE` | `APPROVE` |
| `3436956` | B5/D131 | $3,260.05 | 0.0499 | 0.0499 | `NONE` | `APPROVE` |
| `3550264` | B6/D171 | $3,133.06 | 0.0416 | 0.0416 | `NONE` | `APPROVE` |
| `3491411` | B5/D151 | $3,076.97 | 0.0291 | 0.0291 | `NONE` | `APPROVE` |
| `3442600` | B5/D133 | $2,681.00 | 0.0697 | 0.0697 | `NONE` | `APPROVE` |

