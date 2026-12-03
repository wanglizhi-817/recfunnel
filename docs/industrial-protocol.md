# RecFunnel industrial adoption protocol

This document is the production contract. The demo is illustrative; an industrial result is valid only if the following gates pass.

## 1. Full-flow logging

Sample candidate sets **before filtering**, then append every stage decision to the same `(request_id, item_id)` row. Do not reconstruct filtered candidates from impressions. Use deterministic request-level sampling so all candidates in a sampled request are retained.

Minimum fields:

| Class | Fields | Rule |
|---|---|---|
| Identity | `request_id,user_id,item_id,event_time` | Stable within the analysis window; hash identifiers before export |
| Context | `split,source,scene,device` | Split by time, not random row, to reduce leakage |
| Stage | scores and kept flags for every stage | Flags must be nested; log model/config versions |
| Outcome | `label,utility,label_maturity_time` | Join only after the attribution window closes |
| Teacher | `teacher_score` or top-k membership | Compute from features legitimately available to the teacher |
| Cohort | new/tail/seller/category flags | Version cohort definitions |

Recommended sampling is 0.1–1% of requests for large surfaces, stratified by scene, traffic bucket, hour and device. Record inclusion probability and apply weights when rates differ.

## 2. Utility definition

`utility` is non-negative in the default ledger and should be agreed with product, commerce, ecosystem and risk owners. A practical form is:

```text
utility = w_click·click + w_order·order_value + w_margin·margin
        + w_long·predicted_long_term_value − penalties
```

Do not hide business policy inside model scores. Version weights, cap outliers, and publish sensitivity at at least three plausible weight sets. For signed utility, replace recall-style reporting with retained net utility and separate positive/negative ledgers.

## 3. Label maturity and bias

- Close click labels after the product-approved short window; close order/return labels only after their longer window.
- Train on past windows and replay on later windows. Never use future cohort membership or post-exposure features.
- Logged outcomes exist mainly for exposed items. Teacher/top-k retention measures availability; business utility estimation may require randomized exploration, propensity weighting or doubly robust estimation.
- Report effective sample size, weight clipping, overlap and confidence intervals when using propensity weights.

## 4. Attribution semantics

For stage `s`, incremental lost utility is the utility present immediately before `s` minus utility retained after `s`. Losses telescope across nested stages. This is a descriptive accounting identity, not a causal statement about changing that stage.

Investigate a stage only if all conditions hold:

1. loss concentrates at that boundary rather than upstream;
2. the affected source/cohort has material business value;
3. the budget frontier shows headroom at the existing budget or justifies capacity;
4. teacher quality and calibration pass slice-level review;
5. target-stage features are available within latency and freshness constraints.

## 5. Same-budget replay

The repair experiment must lock:

- the exact evaluation requests and recalled candidate set;
- per-request pre-rank and final-rank candidate counts;
- downstream scorer, configuration and tie-breaking;
- feature timestamps and label windows.

Only the target stage's selection may change. Report candidate-count equality as a hard assertion. Run at least one no-op replay to validate the harness.

## 6. Online rollout

| Phase | Traffic | Exit criteria |
|---|---:|---|
| Shadow | 0% served | latency, memory, score distribution and candidate churn within limits |
| Canary | 0.1–1% | no guardrail breach; rollback tested |
| A/B | power-calculated | primary metric and ecosystem constraints pass sequential/fixed-horizon plan |
| Ramp | staged | slice stability, freshness, seller exposure and complaints monitored |

Guardrails should include p95/p99 latency, error rate, empty-result rate, CTR/CVR, revenue or margin, diversity, fresh/tail coverage, seller concentration, policy incidents and user negative feedback. Pre-register the primary metric, minimum detectable effect, duration and stopping rule.

## 7. Privacy and governance

Hash or tokenize identifiers, minimize feature export, set retention limits, and keep raw samples inside the approved data boundary. Every report should carry dataset dates, inclusion rates, model/config versions, utility version and code commit. Never publish proprietary logs in an issue.

## 8. Production-scale adapters

The reference runtime is deliberately dependency-free and intended for local verification. At scale, implement the same contracts in Spark/Flink/SQL and use your existing trainer/serving stack. Parity-test adapters on a fixed golden sample before accepting them.
