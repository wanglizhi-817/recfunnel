from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Mapping, Sequence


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
    bootstrap_note = ""
    if "bootstrap" in diagnosis:
        warning = html.escape(diagnosis["bootstrap"]["warning"])
        json_file = html.escape(target.with_suffix(".json").name, quote=True)
        bootstrap_note = f'<p class="note">{warning} <a href="{json_file}">View intervals in JSON</a>.</p>'
    target.write_text(f"""<!doctype html><meta charset='utf-8'><title>{html.escape(title)}</title>
<style>body{{font:16px system-ui;max-width:1080px;margin:40px auto;color:#172033}}h1{{font-size:34px}}.tag{{color:#075985}}table{{border-collapse:collapse;width:100%;margin:24px 0}}th,td{{padding:12px;border-bottom:1px solid #dbe3ef;text-align:right}}th:first-child,td:first-child{{text-align:left}}.note{{background:#eef7ff;padding:16px;border-left:4px solid #0284c7}}</style>
<h1>{html.escape(title)}</h1><p class='tag'>Find where relevance dies. Fix the stage that killed it.</p>
<p>{diagnosis['summary']['requests']:,} requests · {diagnosis['summary']['rows']:,} candidate rows · teacher@{diagnosis['summary']['teacher_k']}</p>
<table><thead><tr><th>Stage</th><th>Rows</th><th>/ request</th><th>Positive recall</th><th>Utility recall</th><th>Teacher top-k</th></tr></thead><tbody>{rows}</tbody></table>
<h2>Attributed opportunity loss</h2><ul>{losses}</ul>
<p class='note'>This is descriptive full-flow attribution, not a causal lift claim. Validate every repair through guarded online experiments.</p>{bootstrap_note}""", encoding="utf-8")
    return target


def comparison(baseline: Mapping[str, object], repaired: Mapping[str, object]) -> dict[str, object]:
    metrics = {}
    for stage in ("prerank", "rank"):
        metrics[stage] = {}
        for metric in ("teacher_topk_retention", "utility_recall", "positive_recall"):
            before = float(baseline["stages"][stage][metric])
            after = float(repaired["stages"][stage][metric])
            metrics[stage][metric] = {"baseline": before, "repaired": after, "absolute_delta": after - before}
    for cohort in ("fresh", "tail", "high_value"):
        baseline_stages = baseline["cohorts"][cohort]["stages"]
        repaired_stages = repaired["cohorts"][cohort]["stages"]
        if not baseline_stages or not repaired_stages:
            continue
        before = float(baseline_stages["rank"]["utility_recall"])
        after = float(repaired_stages["rank"]["utility_recall"])
        metrics[f"{cohort}_rank_utility_recall"] = {"baseline": before, "repaired": after, "absolute_delta": after - before}
    counts_equal = all(
        baseline["stages"][stage]["candidates"] == repaired["stages"][stage]["candidates"]
        for stage in ("recall", "prerank", "rank")
    )
    return {"schema_version": "1.0", "same_budget_verified": counts_equal, "metrics": metrics}
