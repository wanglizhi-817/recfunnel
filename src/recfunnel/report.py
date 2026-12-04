from __future__ import annotations

import html
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Mapping, Sequence

from .io import number, truthy


def write_json(path: str | Path, data: Mapping[str, object]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def _percent(value: object) -> str:
    return f"{100 * float(value):.2f}%"


def write_html(path: str | Path, diagnosis: Mapping[str, object], title: str = "RecFunnel diagnosis") -> Path:
    stages = diagnosis["stages"]
    rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{int(metrics['candidates']):,}</td>"
        f"<td>{metrics['candidates_per_request']:.1f}</td><td>{_percent(metrics['positive_recall'])}</td>"
        f"<td>{_percent(metrics['utility_recall'])}</td><td>{_percent(metrics['teacher_topk_retention'])}</td></tr>"
        for name, metrics in stages.items()
    )
    losses = "".join(
        f"<li><b>{name}</b>: {_percent(metrics.get('attributed_loss_share', 0))} of candidate utility lost</li>"
        for name, metrics in stages.items() if name != "candidate"
    )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(f"""<!doctype html><meta charset='utf-8'><title>{html.escape(title)}</title>
<style>body{{font:16px system-ui;max-width:1080px;margin:40px auto;color:#172033}}h1{{font-size:34px}}.tag{{color:#075985}}table{{border-collapse:collapse;width:100%;margin:24px 0}}th,td{{padding:12px;border-bottom:1px solid #dbe3ef;text-align:right}}th:first-child,td:first-child{{text-align:left}}.note{{background:#eef7ff;padding:16px;border-left:4px solid #0284c7}}</style>
<h1>{html.escape(title)}</h1><p class='tag'>Full-flow stage attribution under fixed request budgets.</p>
<p>{diagnosis['summary']['requests']:,} requests · {diagnosis['summary']['rows']:,} candidate rows · teacher@{diagnosis['summary']['teacher_k']}</p>
<table><thead><tr><th>Stage</th><th>Rows</th><th>/ request</th><th>Positive recall</th><th>Utility recall</th><th>Teacher top-k</th></tr></thead><tbody>{rows}</tbody></table>
<h2>Attributed opportunity loss</h2><ul>{losses}</ul>
<p class='note'>This is descriptive full-flow attribution, not a causal lift claim. Validate every repair through guarded online experiments.</p>""", encoding="utf-8")
    return target


def comparison(
    baseline: Mapping[str, object], repaired: Mapping[str, object], invariants: Mapping[str, object] | None = None,
    baseline_rows: Sequence[Mapping[str, object]] | None = None,
    repaired_rows: Sequence[Mapping[str, object]] | None = None,
    bootstrap_rounds: int = 1000,
    seed: int = 2026,
) -> dict[str, object]:
    metrics = {}
    for stage in ("prerank", "rank"):
        metrics[stage] = {}
        for metric in ("teacher_topk_retention", "utility_recall", "positive_recall"):
            before = float(baseline["stages"][stage][metric])
            after = float(repaired["stages"][stage][metric])
            metrics[stage][metric] = {"baseline": before, "repaired": after, "absolute_delta": after - before}
    for cohort in ("fresh", "tail", "high_value"):
        before = float(baseline["cohorts"][cohort]["stages"]["rank"]["utility_recall"])
        after = float(repaired["cohorts"][cohort]["stages"]["rank"]["utility_recall"])
        metrics[f"{cohort}_rank_utility_recall"] = {"baseline": before, "repaired": after, "absolute_delta": after - before}
    aggregate_counts_equal = all(
        baseline["stages"][stage]["candidates"] == repaired["stages"][stage]["candidates"]
        for stage in ("recall", "prerank", "rank")
    )
    strict = bool(invariants and invariants.get("same_budget_per_request") and invariants.get("same_recall_set_per_request") and invariants.get("same_candidate_universe_per_request"))
    result = {
        "schema_version": "1.2",
        "same_budget_verified": strict,
        "aggregate_counts_equal": aggregate_counts_equal,
        "invariants": dict(invariants or {}),
        "metrics": metrics,
    }
    if baseline_rows is not None and repaired_rows is not None:
        result["paired_uncertainty"] = _paired_rank_utility_ci(
            baseline_rows, repaired_rows, bootstrap_rounds, seed
        )
        result["replay_evidence_pass"] = bool(
            strict and result["paired_uncertainty"]["ci_low"] > 0
        )
    return result


def _request_rank_utility(rows: Sequence[Mapping[str, object]]) -> tuple[dict[str, float], dict[str, str]]:
    grouped: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("request_id", ""))].append(row)
    values: dict[str, float] = {}
    users: dict[str, str] = {}
    for request_id, group in grouped.items():
        total = sum(max(0.0, number(row, "utility")) for row in group)
        selected = sum(max(0.0, number(row, "utility")) for row in group if truthy(row, "kept_rank"))
        values[request_id] = selected / max(1e-12, total)
        users[request_id] = str(group[0].get("user_id", request_id))
    return values, users


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(len(ordered) - 1, low + 1)
    fraction = position - low
    return ordered[low] * (1 - fraction) + ordered[high] * fraction


def _paired_rank_utility_ci(
    baseline_rows: Sequence[Mapping[str, object]], repaired_rows: Sequence[Mapping[str, object]],
    rounds: int, seed: int,
) -> dict[str, object]:
    if rounds <= 0:
        raise ValueError("bootstrap_rounds must be positive")
    baseline, users = _request_rank_utility(baseline_rows)
    repaired, repaired_users = _request_rank_utility(repaired_rows)
    if set(baseline) != set(repaired) or any(users[key] != repaired_users[key] for key in baseline):
        raise ValueError("paired uncertainty requires identical requests and users")
    cluster_values: dict[str, list[float]] = defaultdict(list)
    for request_id in sorted(baseline):
        cluster_values[users[request_id]].append(repaired[request_id] - baseline[request_id])
    clusters = sorted(cluster_values)
    observed = mean(value for values in cluster_values.values() for value in values) if clusters else 0.0
    rng = random.Random(seed)
    sampled = []
    for _ in range(rounds):
        draw = [clusters[rng.randrange(len(clusters))] for _ in clusters]
        deltas = [value for cluster in draw for value in cluster_values[cluster]]
        sampled.append(mean(deltas))
    return {
        "metric": "rank_utility_recall",
        "mean_delta": observed,
        "ci_low": _percentile(sampled, 0.025),
        "ci_high": _percentile(sampled, 0.975),
        "p_improve": sum(value > 0 for value in sampled) / len(sampled),
        "bootstrap_unit": "user",
        "users": len(clusters),
        "requests": len(baseline),
        "rounds": rounds,
    }
