from __future__ import annotations

from collections import defaultdict
from typing import Mapping, Sequence

from .io import truthy
from .model import DistilledLinearRanker


def replay_same_budget(rows: Sequence[Mapping[str, object]], model: DistilledLinearRanker) -> list[dict[str, object]]:
    """Replace only pre-rank selection; preserve per-request recall/pre-rank/rank budgets."""
    grouped: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("request_id"))].append(row)
    output: list[dict[str, object]] = []
    for group in grouped.values():
        recall_budget = sum(truthy(row, "kept_recall") for row in group)
        prerank_budget = sum(truthy(row, "kept_prerank") for row in group)
        rank_budget = sum(truthy(row, "kept_rank") for row in group)
        recalled = sorted(group, key=lambda row: float(row.get("recall_score", 0.0)), reverse=True)[:recall_budget]
        preranked = sorted(recalled, key=model.predict, reverse=True)[:prerank_budget]
        ranked = sorted(preranked, key=lambda row: float(row.get("rank_score", 0.0)), reverse=True)[:rank_budget]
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
