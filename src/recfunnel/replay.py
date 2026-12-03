from __future__ import annotations

from collections import defaultdict
from typing import Mapping, Sequence

from .io import number, truthy
from .model import DistilledLinearRanker


def replay_same_budget(rows: Sequence[Mapping[str, object]], model: DistilledLinearRanker) -> list[dict[str, object]]:
    """Replace only pre-rank selection; preserve per-request recall/pre-rank/rank budgets."""
    grouped: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("request_id"))].append(row)
    output: list[dict[str, object]] = []
    for group in grouped.values():
        prerank_budget = sum(truthy(row, "kept_prerank") for row in group)
        rank_budget = sum(truthy(row, "kept_rank") for row in group)
        # Freeze the exact baseline recall set. Reconstructing it from scores can
        # silently change business-rule, quota, ANN and tie-break decisions.
        recalled = [row for row in group if truthy(row, "kept_recall")]
        preranked = sorted(
            recalled, key=lambda row: (-model.predict(row), str(row.get("item_id", "")))
        )[:prerank_budget]
        ranked = sorted(
            preranked, key=lambda row: (-number(row, "rank_score"), str(row.get("item_id", "")))
        )[:rank_budget]
        recall_ids = {str(row.get("item_id")) for row in recalled}
        prerank_ids = {str(row.get("item_id")) for row in preranked}
        rank_ids = {str(row.get("item_id")) for row in ranked}
        for original in group:
            row = dict(original)
            item_id = str(row.get("item_id"))
            row["student_score"] = round(model.predict(row), 8)
            row["kept_recall"] = int(item_id in recall_ids)
            row["kept_prerank"] = int(item_id in prerank_ids)
            row["kept_rank"] = int(item_id in rank_ids)
            output.append(row)
    return output


def audit_replay_invariants(
    baseline: Sequence[Mapping[str, object]], repaired: Sequence[Mapping[str, object]]
) -> dict[str, object]:
    """Prove request-level universe, recall-set and budget invariants."""
    def grouped(rows: Sequence[Mapping[str, object]]) -> dict[str, list[Mapping[str, object]]]:
        result: dict[str, list[Mapping[str, object]]] = defaultdict(list)
        for row in rows:
            result[str(row.get("request_id"))].append(row)
        return dict(result)

    left, right = grouped(baseline), grouped(repaired)
    violations: list[dict[str, object]] = []
    for request_id in sorted(set(left) | set(right)):
        before, after = left.get(request_id, []), right.get(request_id, [])
        before_items = {str(row.get("item_id")) for row in before}
        after_items = {str(row.get("item_id")) for row in after}
        before_recall = {str(row.get("item_id")) for row in before if truthy(row, "kept_recall")}
        after_recall = {str(row.get("item_id")) for row in after if truthy(row, "kept_recall")}
        before_budget = tuple(sum(truthy(row, stage) for row in before) for stage in ("kept_recall", "kept_prerank", "kept_rank"))
        after_budget = tuple(sum(truthy(row, stage) for row in after) for stage in ("kept_recall", "kept_prerank", "kept_rank"))
        reasons = []
        if before_items != after_items:
            reasons.append("candidate_universe")
        if before_recall != after_recall:
            reasons.append("recall_set")
        if before_budget != after_budget:
            reasons.append("stage_budget")
        if reasons:
            violations.append({"request_id": request_id, "reasons": reasons, "baseline_budget": before_budget, "repaired_budget": after_budget})
    return {
        "requests_checked": len(set(left) | set(right)),
        "same_candidate_universe_per_request": all("candidate_universe" not in v["reasons"] for v in violations),
        "same_recall_set_per_request": all("recall_set" not in v["reasons"] for v in violations),
        "same_budget_per_request": all("stage_budget" not in v["reasons"] for v in violations),
        "violations": violations[:20],
        "violation_count": len(violations),
    }
