import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from recfunnel.cli import main
from recfunnel.io import write_csv


def request(request_id, keeps_top):
    return [
        {
            "request_id": request_id, "user_id": request_id, "item_id": str(item),
            "split": "eval", "source": "synthetic", "label": int(item == 0),
            "utility": 1, "teacher_score": 2 - item, "recall_score": 2 - item,
            "prerank_score": 2 - item, "rank_score": 2 - item,
            "kept_recall": 1, "kept_prerank": 1, "kept_rank": int((item == 0) == keeps_top),
            "is_fresh": 1, "is_tail": 1,
        }
        for item in range(2)
    ]


class BootstrapTests(unittest.TestCase):
    def test_diagnosis_intervals_and_report(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(tmp) / "fixture.csv"
            args = [
                "diagnose", str(path), "--out-dir", tmp, "--teacher-k", "1",
                "--bootstrap-resamples", "100", "--bootstrap-seed", "37",
            ]
            write_csv(path, request("a", True) + request("b", True))
            self.assertEqual(main(args), 0)
            output = Path(tmp) / "diagnosis.json"
            intervals = json.loads(output.read_text())["bootstrap"]["intervals"]
            self.assertEqual(intervals["stages"]["rank"]["teacher_topk_retention"], {"lower": 1, "upper": 1})

            write_csv(path, request("a", True) + request("b", False))
            self.assertEqual(main(args), 0)
            first = output.read_bytes()
            result = json.loads(first)["bootstrap"]
            self.assertEqual(result["resamples"], 100)
            self.assertEqual(result["seed"], 37)
            intervals = result["intervals"]
            rank = intervals["stages"]["rank"]
            self.assertEqual(rank["teacher_topk_retention"], {"lower": 0, "upper": 1})
            self.assertEqual(rank["candidates_per_request"], {"lower": 1, "upper": 1})
            for group in (intervals["cohorts"]["fresh"], intervals["sources"]["synthetic"]):
                self.assertEqual(group["stages"]["rank"]["positive_recall"], {"lower": 0, "upper": 1})
            self.assertEqual(main(args), 0)
            self.assertEqual(output.read_bytes(), first)
            self.assertIn("sampling uncertainty", (Path(tmp) / "diagnosis.html").read_text())

    def test_comparison_reuses_draws_for_both_sides(self):
        from recfunnel.bootstrap import bootstrap_intervals

        rows = request("a", True) + request("b", False)
        for row in rows[2:]:
            row["is_fresh"] = 0
        repaired = list(reversed(rows))
        _, _, paired = bootstrap_intervals(rows, 1, 100, 37, repaired)
        rank = paired["intervals"]["rank"]["teacher_topk_retention"]
        self.assertEqual(rank["baseline"], {"lower": 0, "upper": 1})
        self.assertEqual(rank["repaired"], rank["baseline"])
        self.assertEqual(rank["absolute_delta"], {"lower": 0, "upper": 0})
        fresh = paired["intervals"]["fresh_rank_utility_recall"]
        self.assertEqual(fresh["baseline"], {"lower": 0.5, "upper": 0.5})
        self.assertEqual(fresh["absolute_delta"], {"lower": 0, "upper": 0})
        _, _, changed = bootstrap_intervals(rows, 1, 100, 37, request("a", False) + request("b", True))
        rank = changed["intervals"]["rank"]["teacher_topk_retention"]
        self.assertEqual(rank["absolute_delta"], {"lower": -1, "upper": 1})

    def test_sparse_source_matches_cohort_row_intervals(self):
        from recfunnel.bootstrap import bootstrap_intervals

        rare = request("a", True)
        for row in rare:
            row["source"] = "rare"
        common = request("b", False)
        for row in common:
            row["is_fresh"] = 0

        baseline, _, _ = bootstrap_intervals(rare + common, 1, 100, 37)
        intervals = baseline["intervals"]
        source = intervals["sources"]["rare"]
        self.assertEqual(source, intervals["cohorts"]["fresh"])
        self.assertEqual(source["rows"], {"lower": 0, "upper": 4})
        self.assertEqual(source["stages"]["rank"]["utility_recall"], {"lower": 0.5, "upper": 0.5})

        only_common, _, _ = bootstrap_intervals(rare + common, 1, 1, 2)
        self.assertEqual(only_common["intervals"]["sources"]["rare"], {
            "rows": {"lower": 0, "upper": 0},
            "stages": {},
        })

    def test_paired_sparse_source_row_intervals(self):
        from recfunnel.bootstrap import bootstrap_intervals

        rare = request("a", True)
        for row in rare:
            row["source"] = "rare"
        common = request("b", False)
        for row in common:
            row["is_fresh"] = 0
        repaired_rows = [{**row, "source": "renamed"} for row in rare]
        repaired_rows[0]["kept_rank"] = 0
        repaired_rows[1]["kept_rank"] = 1

        baseline, repaired, paired = bootstrap_intervals(rare + common, 1, 100, 37, common + repaired_rows)
        for result, name in ((baseline, "rare"), (repaired, "renamed")):
            with self.subTest(source=name):
                intervals = result["intervals"]
                self.assertEqual(intervals["sources"][name], intervals["cohorts"]["fresh"])
                self.assertEqual(intervals["sources"][name]["rows"], {"lower": 0, "upper": 4})
        self.assertEqual(paired["intervals"]["fresh_rank_utility_recall"], {
            "baseline": {"lower": 0.5, "upper": 0.5},
            "repaired": {"lower": 0.5, "upper": 0.5},
            "absolute_delta": {"lower": 0, "upper": 0},
        })
        self.assertEqual(
            paired["intervals"]["rank"]["positive_recall"]["absolute_delta"],
            {"lower": -1, "upper": 0},
        )
