# RecFunnel

English | [简体中文](README.zh-CN.md) | [Technical report](docs/technical-report.zh-CN.md) | [Integration protocol](docs/industrial-protocol.md)

<img src="docs/assets/recfunnel-hero.svg" alt="Multi-stage funnel attribution flow" width="100%" />

Loss attribution for multi-stage recommender funnels. It identifies whether valuable candidates are removed by retrieval, pre-ranking, or ranking, and separates model mismatch from insufficient stage capacity.

## Problem

A ranker cannot recover items removed upstream. Without full-flow logs, teams often tune the final ranker or expand every stage even when the loss is caused by source coverage or a pre-rank objective mismatch.

RecFunnel reports stage-conditional survival for labels, business utility, and a declared downstream teacher; slices the loss by fresh/tail/high-value inventory and source; and evaluates budget frontiers. Its main product is the loss ledger and same-budget replay evidence—not the bundled linear student.

## Evidence required

The export must include the representative candidate universe, including candidates that were never exposed:

```text
request_id,user_id,item_id,split,source,label,utility,teacher_score,
recall_score,prerank_score,rank_score,
kept_recall,kept_prerank,kept_rank
```

Define `utility` with the business. A useful target can combine engagement, conversion, profit, long-term value, and experience cost. The teacher must be available without future leakage.

## Diagnose before building

```bash
python3 -m pip install -e .

recfunnel diagnose /secure/full_flow.csv \
  --out-dir /secure/funnel_review --teacher-k 20
```

Use the result to decide whether to repair a stage, buy capacity, or stop because the evidence is diffuse. A production proposal should report recovered business utility at fixed request-level budgets, not teacher retention alone.

## Same-budget repair protocol

```bash
recfunnel distill /secure/full_flow.csv \
  --out-dir /secure/repaired_review --epochs 30 --alpha 0.75 --bootstrap 2000
```

The bundled dependency-free student validates the train → locked-recall-set → same-budget replay protocol. Replace it with the production stage model. The command rejects missing/non-finite training features and requires disjoint non-empty `train` and `eval` splits. Repair deltas are paired by request and bootstrapped by user; `replay_evidence_pass=true` requires strict replay invariants and a positive lower confidence bound for rank utility recall.

## Release requirements

1. Same requests, candidate universe, recall set, and per-request budgets.
2. Stable eval improvement for business utility and protected inventory slices.
3. Approved P99 latency, QPS, and machine cost.
4. Offline/online feature, score, and selected-set parity in shadow traffic.
5. Canary and randomized validation with supply-side guardrails.

## Boundary

Attribution locates loss; it does not prove causal lift. Teacher agreement is not a business KPI. The bundled student is a protocol reference, not an industrial ranking architecture. Synthetic data is used only for tests. Warehouse-scale execution still needs a distributed adapter.

```bash
make test
```

See [ROADMAP.md](ROADMAP.md). MIT licensed.
