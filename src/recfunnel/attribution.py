from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Callable, Mapping, Sequence

from .io import number, truthy


STAGES = (
    ("candidate", None),
    ("recall", "kept_recall"),
    ("prerank", "kept_prerank"),
    ("rank", "kept_rank"),
)


def _group(rows: Sequence[Mapping[str, object]]) -> dict[str, list[Mapping[str, object]]]:
    grouped: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("request_id", ""))].append(row)
    return dict(grouped)


def _selected(row: Mapping[str, object], flag: str | None) -> bool:
    return True if flag is None else truthy(row, flag)


def _snapshot(rows: Sequence[Mapping[str, object]], flag: str | None, teacher_k: int) -> dict[str, float]:
    grouped = _group(rows)
    selected = [row for row in rows if _selected(row, flag)]
    total_positive = sum(number(row, "label") > 0 for row in rows)
    selected_positive = sum(number(row, "label") > 0 for row in selected)
    total_utility = sum(max(0.0, number(row, "utility")) for row in rows)
    selected_utility = sum(max(0.0, number(row, "utility")) for row in selected)
    teacher_hits = 0
    teacher_total = 0
    per_request_selected = []
    for group in grouped.values():
        top = sorted(group, key=lambda row: number(row, "teacher_score"), reverse=True)[:teacher_k]
        top_ids = {str(row.get("item_id")) for row in top}
        survivor_ids = {str(row.get("item_id")) for row in group if _selected(row, flag)}
        teacher_hits += len(top_ids & survivor_ids)
        teacher_total += len(top_ids)
        per_request_selected.append(sum(_selected(row, flag) for row in group))
    return {
        "candidates": len(selected),
        "candidates_per_request": mean(per_request_selected) if per_request_selected else 0.0,
        "positives": selected_positive,
        "positive_recall": selected_positive / max(1, total_positive),
        "utility_mass": selected_utility,
        "utility_recall": selected_utility / max(1e-12, total_utility),
        "teacher_topk_retention": teacher_hits / max(1, teacher_total),
    }


def _cohort(rows: Sequence[Mapping[str, object]], predicate: Callable[[Mapping[str, object]], bool], teacher_k: int) -> dict[str, object]:
    subset = [row for row in rows if predicate(row)]
    if not subset:
        return {"rows": 0, "stages": {}}
    return {"rows": len(subset), "stages": {name: _snapshot(subset, flag, teacher_k) for name, flag in STAGES}}


def budget_frontier(
    rows: Sequence[Mapping[str, object]], score_column: str, eligible_flag: str | None, budgets: Sequence[int], teacher_k: int
) -> list[dict[str, float]]:
    grouped = _group(rows)
    output = []
    for budget in budgets:
        retained = 0
        teacher_total = 0
        utility = 0.0
        utility_total = 0.0
        for group in grouped.values():
            eligible = [row for row in group if _selected(row, eligible_flag)]
            selected = sorted(eligible, key=lambda row: number(row, score_column), reverse=True)[:budget]
            teacher = sorted(group, key=lambda row: number(row, "teacher_score"), reverse=True)[:teacher_k]
            selected_ids = {str(row.get("item_id")) for row in selected}
            retained += sum(str(row.get("item_id")) in selected_ids for row in teacher)
            teacher_total += len(teacher)
            utility += sum(max(0.0, number(row, "utility")) for row in selected)
            utility_total += sum(max(0.0, number(row, "utility")) for row in group)
        output.append({
            "budget": budget,
            "teacher_topk_retention": retained / max(1, teacher_total),
            "utility_recall": utility / max(1e-12, utility_total),
        })
    return output


def _metrics(rows: Sequence[Mapping[str, object]], teacher_k: int) -> dict[str, object]:
    stage_rows = {name: _snapshot(rows, flag, teacher_k) for name, flag in STAGES}
    total_utility = stage_rows["candidate"]["utility_mass"]
    previous = stage_rows["candidate"]
    for name, _ in STAGES[1:]:
        current = stage_rows[name]
        current["conditional_positive_survival"] = current["positives"] / max(1, previous["positives"])
        current["conditional_utility_survival"] = current["utility_mass"] / max(1e-12, previous["utility_mass"])
        current["attributed_utility_loss"] = previous["utility_mass"] - current["utility_mass"]
        current["attributed_loss_share"] = current["attributed_utility_loss"] / max(1e-12, total_utility)
        previous = current

    utilities = sorted(number(row, "utility") for row in rows)
    high_value_threshold = utilities[max(0, int(0.8 * len(utilities)) - 1)] if utilities else float("inf")
    cohorts = {
        "fresh": _cohort(rows, lambda row: truthy(row, "is_fresh"), teacher_k),
        "tail": _cohort(rows, lambda row: truthy(row, "is_tail"), teacher_k),
        "high_value": _cohort(rows, lambda row: number(row, "utility") >= high_value_threshold, teacher_k),
    }
    sources = {}
    for source in sorted({str(row.get("source", "unknown")) for row in rows}):
        sources[source] = _cohort(rows, lambda row, source=source: str(row.get("source")) == source, teacher_k)

    return {"stages": stage_rows, "cohorts": cohorts, "sources": sources}


def diagnose_funnel(rows: Sequence[Mapping[str, object]], teacher_k: int = 5) -> dict[str, object]:
    metrics = _metrics(rows, teacher_k)
    lost = []
    for row in sorted(rows, key=lambda item: number(item, "utility"), reverse=True):
        if number(row, "utility") <= 0:
            break
        death = next((name for name, flag in STAGES[1:] if not _selected(row, flag)), None)
        if death:
            lost.append({
                "request_id": row.get("request_id"),
                "item_id": row.get("item_id"),
                "source": row.get("source"),
                "utility": number(row, "utility"),
                "is_fresh": truthy(row, "is_fresh"),
                "is_tail": truthy(row, "is_tail"),
                "died_at": death,
            })
        if len(lost) >= 20:
            break

    return {
        "schema_version": "1.0",
        "summary": {
            "rows": len(rows),
            "requests": len({row.get("request_id") for row in rows}),
            "users": len({row.get("user_id") for row in rows}),
            "items": len({row.get("item_id") for row in rows}),
            "teacher_k": teacher_k,
        },
        **metrics,
        "lost_examples": lost,
        "frontiers": {
            "recall": budget_frontier(rows, "recall_score", None, (5, 10, 20, 40, 60), teacher_k),
            "prerank": budget_frontier(rows, "prerank_score", "kept_recall", (5, 10, 15, 20, 30), teacher_k),
        },
        "assumptions": {
            "full_flow_sample": True,
            "causal_claim": False,
            "warning": "Attribution requires representative stage negatives and teacher scores; offline replay does not replace online experiments.",
        },
    }
