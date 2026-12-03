from __future__ import annotations

import argparse
import json
from pathlib import Path

from .attribution import diagnose_funnel
from .bootstrap import bootstrap_intervals
from .demo import generate_demo
from .io import read_csv, write_csv
from .model import DistilledLinearRanker
from .replay import replay_same_budget
from .report import comparison, write_html, write_json
from .schema import validate


def _eval_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    selected = [row for row in rows if row.get("split") == "eval"]
    return selected or rows


def diagnose(
    input_path: str, output_dir: str, teacher_k: int, *, bootstrap_resamples: int = 0, bootstrap_seed: int = 0
) -> dict[str, object]:
    rows, columns = read_csv(input_path)
    issues = validate(rows, columns)
    errors = [issue for issue in issues if issue["severity"] == "error"]
    if errors:
        raise ValueError(json.dumps(errors, ensure_ascii=False))
    evaluation = _eval_rows(rows)
    result = diagnose_funnel(evaluation, teacher_k)
    if bootstrap_resamples:
        result["bootstrap"], _, _ = bootstrap_intervals(evaluation, teacher_k, bootstrap_resamples, bootstrap_seed)
    result["validation_issues"] = issues
    out = Path(output_dir)
    write_json(out / "diagnosis.json", result)
    write_html(out / "diagnosis.html", result)
    return result


def distill(
    input_path: str, output_dir: str, teacher_k: int, epochs: int, alpha: float,
    *, bootstrap_resamples: int = 0, bootstrap_seed: int = 0,
) -> dict[str, object]:
    rows, columns = read_csv(input_path)
    errors = [issue for issue in validate(rows, columns) if issue["severity"] == "error"]
    if errors:
        raise ValueError(json.dumps(errors, ensure_ascii=False))
    train = [row for row in rows if row.get("split") == "train" and row.get("kept_recall") == "1"]
    evaluation = _eval_rows(rows)
    model = DistilledLinearRanker().fit(train, epochs=epochs, alpha=alpha)
    repaired = replay_same_budget(evaluation, model)
    baseline_result = diagnose_funnel(evaluation, teacher_k)
    repaired_result = diagnose_funnel(repaired, teacher_k)
    result = comparison(baseline_result, repaired_result)
    if bootstrap_resamples:
        baseline_result["bootstrap"], repaired_result["bootstrap"], result["bootstrap"] = bootstrap_intervals(
            evaluation, teacher_k, bootstrap_resamples, bootstrap_seed, repaired
        )
    out = Path(output_dir)
    model.save(out / "student_model.json")
    write_csv(out / "replayed_eval.csv", repaired)
    write_json(out / "baseline.json", baseline_result)
    write_json(out / "repaired.json", repaired_result)
    write_html(out / "baseline.html", baseline_result, "RecFunnel baseline")
    write_html(out / "repaired.html", repaired_result, "RecFunnel repaired")
    write_json(out / "comparison.json", result)
    return result


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return parsed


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
    all_cmd = sub.add_parser("all", help="run demo, attribution and repair")
    all_cmd.add_argument("--out-dir", default="artifacts")
    all_cmd.add_argument("--requests", type=int, default=240)
    for command in (diagnosis, repair, all_cmd):
        command.add_argument(
            "--bootstrap-resamples", type=_nonnegative_int, default=0,
            help="request-level bootstrap draws (0 disables intervals)",
        )
        command.add_argument("--bootstrap-seed", type=int, default=0, help="bootstrap random seed")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        path = generate_demo(args.out, args.requests)
        print(path)
        return 0
    bootstrap = {"bootstrap_resamples": args.bootstrap_resamples, "bootstrap_seed": args.bootstrap_seed}
    if args.command == "diagnose":
        result = diagnose(args.input, args.out_dir, args.teacher_k, **bootstrap)
        print(json.dumps(result["stages"], ensure_ascii=False, indent=2))
    elif args.command == "distill":
        result = distill(args.input, args.out_dir, args.teacher_k, args.epochs, args.alpha, **bootstrap)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        root = Path(args.out_dir)
        sample = generate_demo(root / "fullflow.csv", args.requests)
        diagnose(str(sample), str(root / "baseline"), 5, **bootstrap)
        result = distill(str(sample), str(root / "distilled"), 5, 30, 0.75, **bootstrap)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
