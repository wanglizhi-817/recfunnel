# Contributing

Thank you for helping make multi-stage recommendation failures observable.

1. Open an issue describing the business failure, stage boundary and invariant.
2. Use synthetic or public data only. Never upload proprietary logs or identifiers.
3. Keep the standard-library reference path working.
4. Add a test that fails before your change and passes after it.
5. State whether your metric is descriptive, counterfactual or causal.
6. Run `make test` and `recfunnel all --out-dir /tmp/recfunnel-artifacts`.

Adapters may add optional dependencies, but the core CLI must remain usable without them. Results must disclose dataset type, split, candidate budgets and whether numbers are synthetic, offline or online.
