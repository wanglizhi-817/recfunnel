from __future__ import annotations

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


def validate(rows: Sequence[Mapping[str, object]], columns: Sequence[str]) -> list[dict[str, object]]:
    issues: list[dict[str, object]] = []
    missing = sorted(REQUIRED - set(columns))
    if missing:
        return [{"severity": "error", "code": "missing_columns", "count": len(missing), "detail": ", ".join(missing)}]

    duplicates = Counter((str(row.get("request_id")), str(row.get("item_id"))) for row in rows)
    duplicate_count = sum(count - 1 for count in duplicates.values() if count > 1)
    if duplicate_count:
        issues.append({"severity": "error", "code": "duplicate_request_item", "count": duplicate_count, "detail": "deduplicate before stage attribution"})

    invalid_nesting = 0
    negative_utility = 0
    inconsistent_stage_counts: dict[str, set[int]] = defaultdict(set)
    grouped: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("request_id"))].append(row)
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

    for request_id, group in grouped.items():
        for stage in ("kept_recall", "kept_prerank", "kept_rank"):
            inconsistent_stage_counts[stage].add(sum(truthy(row, stage) for row in group))
    for stage, counts in inconsistent_stage_counts.items():
        if len(counts) > 1:
            issues.append({"severity": "info", "code": "variable_stage_budget", "count": len(counts), "detail": f"{stage} has request-dependent budgets: {sorted(counts)[:8]}"})
    return issues
