from __future__ import annotations

import argparse
import json
from pathlib import Path

from .attribution import diagnose_funnel
from .demo import generate_demo
from .io import read_csv, write_csv
from .model import DEFAULT_FEATURES, DistilledLinearRanker
from .replay import audit_replay_invariants, replay_same_budget
from .report import comparison, write_html, write_json
from .schema import validate


def _eval_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    selected = [row for row in rows if row.get("split") == "eval"]
    return selected or rows


def diagnose(input_path: str, output_dir: str, teacher_k: int) -> dict[str, object]:
    rows, columns = read_csv(input_path)
    issues = validate(rows, columns)
    errors = [issue for issue in issues if issue["severity"] == "error"]
    if errors:
        raise ValueError(json.dumps(errors, ensure_ascii=False))
    result = diagnose_funnel(_eval_rows(rows), teacher_k)
    result["validation_issues"] = issues
    out = Path(output_dir)
    write_json(out / "diagnosis.json", result)
    write_html(out / "diagnosis.html", result)
    return result


def distill(
    input_path: str, output_dir: str, teacher_k: int, epochs: int, alpha: float,
    bootstrap_rounds: int = 1000, seed: int = 2026,
) -> dict[str, object]:
    rows, columns = read_csv(input_path)
    if teacher_k <= 0 or epochs <= 0 or not 0 <= alpha <= 1:
        raise ValueError("teacher_k and epochs must be positive; alpha must be in [0, 1]")
    errors = [issue for issue in validate(rows, columns, DEFAULT_FEATURES) if issue["severity"] == "error"]
    if errors:
        raise ValueError(json.dumps(errors, ensure_ascii=False))
    train = [row for row in rows if row.get("split") == "train" and row.get("kept_recall") == "1"]
    evaluation = [row for row in rows if row.get("split") == "eval"]
    if not train or not evaluation:
        raise ValueError("distillation requires non-empty train recall survivors and a disjoint eval split")
    model = DistilledLinearRanker().fit(train, epochs=epochs, alpha=alpha)
    repaired = replay_same_budget(evaluation, model)
    baseline_result = diagnose_funnel(evaluation, teacher_k)
    repaired_result = diagnose_funnel(repaired, teacher_k)
    out = Path(output_dir)
    model.save(out / "student_model.json")
    write_csv(out / "replayed_eval.csv", repaired)
    write_json(out / "baseline.json", baseline_result)
    write_json(out / "repaired.json", repaired_result)
    write_html(out / "baseline.html", baseline_result, "RecFunnel baseline")
    write_html(out / "repaired.html", repaired_result, "RecFunnel repaired")
    result = comparison(
        baseline_result, repaired_result, audit_replay_invariants(evaluation, repaired),
        evaluation, repaired, bootstrap_rounds, seed,
    )
    write_json(out / "comparison.json", result)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="recfunnel", description="Cross-stage opportunity-loss attribution and same-budget repair")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="generate deterministic full-flow sample")
    demo.add_argument("--out", default="artifacts/fullflow.csv")
    demo.add_argument("--requests", type=int, default=240)
    diagnosis = sub.add_parser("diagnose", help="attribute loss across stages")
    diagnosis.add_argument("input")
    diagnosis.add_argument("--out-dir", default="artifacts/baseline")
    diagnosis.add_argument("--teacher-k", type=int, default=5)
    repair = sub.add_parser("distill", help="train student and replay at identical budgets")
    repair.add_argument("input")
    repair.add_argument("--out-dir", default="artifacts/distilled")
    repair.add_argument("--teacher-k", type=int, default=5)
    repair.add_argument("--epochs", type=int, default=30)
    repair.add_argument("--alpha", type=float, default=0.75)
    repair.add_argument("--bootstrap", type=int, default=1000)
    repair.add_argument("--seed", type=int, default=2026)
    all_cmd = sub.add_parser("all", help="run demo, attribution and repair")
    all_cmd.add_argument("--out-dir", default="artifacts")
    all_cmd.add_argument("--requests", type=int, default=240)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        path = generate_demo(args.out, args.requests)
        print(path)
    elif args.command == "diagnose":
        result = diagnose(args.input, args.out_dir, args.teacher_k)
        print(json.dumps(result["stages"], ensure_ascii=False, indent=2))
    elif args.command == "distill":
        result = distill(args.input, args.out_dir, args.teacher_k, args.epochs, args.alpha, args.bootstrap, args.seed)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        root = Path(args.out_dir)
        sample = generate_demo(root / "fullflow.csv", args.requests)
        diagnose(str(sample), str(root / "baseline"), 5)
        result = distill(str(sample), str(root / "distilled"), 5, 30, 0.75, 1000, 2026)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
