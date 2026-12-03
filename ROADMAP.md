# Roadmap

RecFunnel grows by strengthening the evidence chain, not by collecting disconnected models.

## v0.2 — uncertainty and bias

- Bootstrap confidence intervals at request level
- Configurable schema, cohorts and utility versions
- Propensity weighting and doubly robust estimators with overlap diagnostics
- Multi-seed ablations and drift stress tests

## v0.3 — model adapters

- PyTorch teacher/student interface
- DCNv2 and sequence-student reference adapters
- Set-aware and diversity-aware rerank metrics
- Latency and model-size benchmark contract

## v0.4 — scale

- Spark SQL and Flink-compatible attribution adapters
- Experiment registry and comparable artifact manifest
- Rolling drift, loss-boundary and cohort alerts

## v1.0 — production contract

- Stable schema and version migration policy
- Shadow-serving adapter and rollback protocol
- At least two anonymized industrial case studies
- Performance baselines on public full-flow datasets

Non-goals: becoming a generic recommendation framework, promising causal lift from logs, or bundling a serving platform.
