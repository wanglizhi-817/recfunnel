from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Mapping, Sequence

from .io import number, truthy


REQUIRED = {
    "request_id",
    "user_id",
    "item_id",
    "split",
    "source",
    "label",
    "utility",
    "teacher_score",
    "recall_score",
    "prerank_score",
    "rank_score",
    "kept_recall",
    "kept_prerank",
    "kept_rank",
}


def validate(
    rows: Sequence[Mapping[str, object]], columns: Sequence[str], required_features: Sequence[str] = (),
) -> list[dict[str, object]]:
    issues: list[dict[str, object]] = []
    missing = sorted(REQUIRED - set(columns))
    if missing:
        return [{"severity": "error", "code": "missing_columns", "count": len(missing), "detail": ", ".join(missing)}]
    if not rows:
        return [{"severity": "error", "code": "empty_export", "count": 1, "detail": "full-flow export has no rows"}]
    missing_features = sorted(set(required_features) - set(columns))
    if missing_features:
        issues.append({"severity": "error", "code": "missing_training_features", "count": len(missing_features), "detail": ", ".join(missing_features)})

    duplicates = Counter((str(row.get("request_id")), str(row.get("item_id"))) for row in rows)
    duplicate_count = sum(count - 1 for count in duplicates.values() if count > 1)
    if duplicate_count:
        issues.append({"severity": "error", "code": "duplicate_request_item", "count": duplicate_count, "detail": "deduplicate before stage attribution"})

    invalid_nesting = invalid_numeric = invalid_flag = empty_identifier = inconsistent_request = 0
    negative_utility = 0
    inconsistent_stage_counts: dict[str, set[int]] = defaultdict(set)
    grouped: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("request_id"))].append(row)
        empty_identifier += any(not str(row.get(field, "")).strip() for field in ("request_id", "user_id", "item_id", "split", "source"))
        for field in ("label", "utility", "teacher_score", "recall_score", "prerank_score", "rank_score", *required_features):
            try:
                invalid_numeric += not math.isfinite(float(row.get(field)))
            except (TypeError, ValueError):
                invalid_numeric += 1
        invalid_flag += sum(str(row.get(field, "")).strip().lower() not in {"0", "1", "false", "true"} for field in ("kept_recall", "kept_prerank", "kept_rank"))
        if truthy(row, "kept_prerank") and not truthy(row, "kept_recall"):
            invalid_nesting += 1
        if truthy(row, "kept_rank") and not truthy(row, "kept_prerank"):
            invalid_nesting += 1
        if number(row, "utility") < 0:
            negative_utility += 1
    if invalid_nesting:
        issues.append({"severity": "error", "code": "invalid_stage_nesting", "count": invalid_nesting, "detail": "downstream survivors must also survive every upstream stage"})
    if negative_utility:
        issues.append({"severity": "warning", "code": "negative_utility", "count": negative_utility, "detail": "negative utility is allowed but loss attribution becomes signed"})
    if invalid_numeric:
        issues.append({"severity": "error", "code": "invalid_numeric", "count": invalid_numeric, "detail": "scores, labels, utility and requested training features must be finite"})
    if invalid_flag:
        issues.append({"severity": "error", "code": "invalid_stage_flag", "count": invalid_flag, "detail": "stage flags must be explicit 0/1/false/true"})
    if empty_identifier:
        issues.append({"severity": "error", "code": "empty_identifier", "count": empty_identifier, "detail": "request, user, item, split and source are required"})

    for request_id, group in grouped.items():
        identities = {(str(row.get("user_id")), str(row.get("split"))) for row in group}
        inconsistent_request += len(identities) != 1
        for stage in ("kept_recall", "kept_prerank", "kept_rank"):
            inconsistent_stage_counts[stage].add(sum(truthy(row, stage) for row in group))
    if inconsistent_request:
        issues.append({"severity": "error", "code": "inconsistent_request_identity", "count": inconsistent_request, "detail": "one request cannot cross users or data splits"})
    for stage, counts in inconsistent_stage_counts.items():
        if len(counts) > 1:
            issues.append({"severity": "info", "code": "variable_stage_budget", "count": len(counts), "detail": f"{stage} has request-dependent budgets: {sorted(counts)[:8]}"})
    return issues
