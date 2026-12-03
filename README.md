<div align="center">
  <img src="docs/assets/recfunnel-hero.svg" alt="RecFunnel" width="880" />
  <p><strong>Find where relevance dies. Fix the stage that killed it.</strong></p>
  <p>
    <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> ·
    <a href="docs/technical-report.zh-CN.md">Technical report / 技术报告</a>
  </p>
  <p>
    <img alt="CI" src="https://github.com/wanglizhi-817/recfunnel/actions/workflows/ci.yml/badge.svg" />
    <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-2563eb" />
    <img alt="license" src="https://img.shields.io/badge/license-MIT-16a34a" />
    <img alt="stdlib" src="https://img.shields.io/badge/runtime-zero_dependencies-7c3aed" />
  </p>
</div>

RecFunnel is an observability and repair toolkit for multi-stage recommender systems. It answers a question that aggregate AUC and final-stage NDCG cannot:

> Which stage irreversibly removed high-utility items—and can we repair it without buying more serving capacity?

It consumes a representative full-flow sample, attributes opportunity loss across recall → pre-rank → rank, slices it by cohort and source, trains an auditable early-stage student from a later-stage teacher, and replays the cascade at the **same per-request budgets**.

## Why this exists

Production recommenders are cascades. Each stage optimizes on a selected distribution, under a different feature and latency envelope. A good ranker cannot rescue an item already filtered by pre-rank. Teams often respond by tuning the last model or widening every stage—expensive moves that may miss the actual bottleneck.

RecFunnel makes the loss boundary explicit:

```text
full-flow sample → validate nesting → attribute lost utility → locate cohort/source
        ↓                                                       ↓
  budget frontier                                      same-budget student
        └──────────────────── guarded offline replay ───────────┘
```

## Five-minute proof

```bash
git clone https://github.com/wanglizhi-817/recfunnel.git
cd recfunnel
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
recfunnel all --out-dir artifacts
open artifacts/distilled/repaired.html
```

The deterministic demo intentionally contains a popularity-biased pre-ranker. On the checked-in v0.1 protocol (240 requests × 70 candidates), RecFunnel reports:

| Eval metric | Baseline | Repaired | Absolute Δ |
|---|---:|---:|---:|
| Pre-rank teacher@5 retention | 67.78% | 99.17% | +31.39 pp |
| Final teacher@5 retention | 67.50% | 98.06% | +30.56 pp |
| Final utility recall | 20.28% | 21.52% | +1.24 pp |
| Fresh-item final utility recall | 21.75% | 25.07% | +3.31 pp |
| Tail-item final utility recall | 4.69% | 12.40% | +7.71 pp |

These are **synthetic, reproducible results—not online lift claims**. Their purpose is to prove the measurement and counterfactual replay contract.

## What you get

- Stage loss ledger: positive/utility/teacher-top-k survival and exact incremental loss.
- Slice attribution: fresh, tail, high-value, and retrieval-source funnels.
- Budget frontier: distinguish a model mismatch from a capacity bottleneck.
- Repair baseline: dependency-free distilled linear student with a readable JSON model.
- Budget invariant: recall, pre-rank, and rank candidate counts are preserved for every request.
- Audit artifacts: JSON, CSV and standalone HTML for review, regression tests and governance.

## Input contract

One row is one `(request_id, item_id)` candidate. Required fields:

```text
request_id,user_id,item_id,split,source,label,utility,teacher_score,
recall_score,prerank_score,rank_score,kept_recall,kept_prerank,kept_rank
```

The included repair also uses `feature_relevance`, `feature_popularity`, `feature_freshness`, and `feature_price`. Replace them with features available at your target stage. See [industrial protocol](docs/industrial-protocol.md) for logging, sampling, delayed labels and leakage controls.

## Commands

```bash
# Create a deterministic full-flow sample
recfunnel demo --out artifacts/fullflow.csv

# Locate the loss stage and affected cohorts
recfunnel diagnose artifacts/fullflow.csv --out-dir artifacts/baseline

# Train from train split and replay only on eval, at identical budgets
recfunnel distill artifacts/fullflow.csv --out-dir artifacts/distilled --epochs 30 --alpha .75

# Add reproducible request-level confidence intervals
recfunnel all --out-dir artifacts --bootstrap-resamples 1000 --bootstrap-seed 42

# No third-party runtime dependency is required
make test
```

Pass `--bootstrap-resamples` to `diagnose`, `distill`, or `all` to
include 95% percentile intervals in the JSON reports. The default of zero
leaves intervals disabled. Each draw samples whole requests with replacement
from the evaluation rows. The high-value threshold is recomputed per draw,
and intervals for cohort and source stage metrics use draws where the group
is present. Cohort and source row counts include zero when the group is
absent from a draw. The comparison uses the same draws for both sides and
calculates each delta before taking percentiles. These descriptive intervals
quantify sampling uncertainty and do not establish causal validity. The model
is held fixed during resampling.

## What RecFunnel does not claim

- It does not infer causality from logged data.
- It does not recover items absent from the full-flow sample.
- Teacher agreement is a diagnostic proxy, not the business objective.
- Offline replay cannot model marketplace feedback, calibration drift or user adaptation.
- A production rollout still needs shadow traffic, canarying, guardrails and an A/B test.

## Adoption path

Start read-only. Export 0.1–1% representative full-flow traffic with stage decisions and delayed outcomes; run attribution; review the top loss boundary with retrieval, ranking, infra and business owners. Only then train a stage-feasible student, replay against locked traffic, shadow it, and run a guarded experiment. The repository's [technical report](docs/technical-report.zh-CN.md) gives decision gates and ownership.

## Roadmap and contribution

The next milestones are uncertainty-aware attribution, position/censoring correction, GPU teacher adapters, sequential/rerank set metrics, and a streaming dashboard. See [ROADMAP.md](ROADMAP.md) and [good first issues](https://github.com/wanglizhi-817/recfunnel/issues).

If your organization can contribute an anonymized schema, a failure case, or an adapter without sharing private data, please read [CONTRIBUTING.md](CONTRIBUTING.md).

## References

RecFunnel is informed by production and research work on cascade mismatch, including RankFlow (SIGIR 2022), Alibaba COLD (2020), RecFlow (ICLR 2025), Meta's multi-stage Explore system, and ByteDance HAP (2026). Full citations and scope notes are in the [technical report](docs/technical-report.zh-CN.md#参考文献与工业证据).

## License

MIT. See [LICENSE](LICENSE).
