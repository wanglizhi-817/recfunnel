import csv
import json
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

from recfunnel.attribution import diagnose_funnel
from recfunnel.cli import distill
from recfunnel.demo import generate_demo
from recfunnel.io import read_csv
from recfunnel.model import DistilledLinearRanker
from recfunnel.replay import audit_replay_invariants, replay_same_budget
from recfunnel.report import _paired_rank_utility_ci
from recfunnel.schema import validate


class RecFunnelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def sample(self, requests=36):
        path = generate_demo(self.root / "flow.csv", requests=requests, candidates=50)
        return path, read_csv(path)[0]

    def test_demo_schema_and_nesting(self):
        path, rows = self.sample()
        with path.open() as stream:
            columns = next(csv.reader(stream))
        self.assertFalse([x for x in validate(rows, columns) if x["severity"] == "error"])
        self.assertTrue(all(int(r["kept_rank"]) <= int(r["kept_prerank"]) <= int(r["kept_recall"]) for r in rows))

    def test_losses_telescope(self):
        _, rows = self.sample()
        result = diagnose_funnel(rows)
        losses = sum(result["stages"][s]["attributed_utility_loss"] for s in ("recall", "prerank", "rank"))
        expected = result["stages"]["candidate"]["utility_mass"] - result["stages"]["rank"]["utility_mass"]
        self.assertAlmostEqual(losses, expected)

    def test_model_round_trip(self):
        _, rows = self.sample()
        train = [r for r in rows if r["split"] == "train" and r["kept_recall"] == "1"]
        model = DistilledLinearRanker().fit(train, epochs=3)
        restored = DistilledLinearRanker.load(model.save(self.root / "model.json"))
        self.assertAlmostEqual(model.predict(train[0]), restored.predict(train[0]), places=12)

    def test_replay_preserves_per_request_budgets(self):
        _, rows = self.sample()
        model = DistilledLinearRanker().fit([r for r in rows if r["split"] == "train" and r["kept_recall"] == "1"], epochs=3)
        # Make score order disagree with the logged recall set. A valid replay
        # must still freeze the exact logged survivors.
        for row in rows:
            if row["request_id"] == "r00000":
                row["recall_score"] = "999" if row["kept_recall"] == "0" else "-999"
        replayed = replay_same_budget(rows, model)

        def budgets(data):
            grouped = defaultdict(lambda: [0, 0, 0])
            for row in data:
                for i, stage in enumerate(("kept_recall", "kept_prerank", "kept_rank")):
                    grouped[row["request_id"]][i] += int(row[stage])
            return dict(grouped)

        self.assertEqual(budgets(rows), budgets(replayed))
        audit = audit_replay_invariants(rows, replayed)
        self.assertTrue(audit["same_recall_set_per_request"])
        self.assertTrue(audit["same_candidate_universe_per_request"])
        self.assertTrue(audit["same_budget_per_request"])
        self.assertEqual(audit["violation_count"], 0)

    def test_distillation_improves_rank_teacher_retention(self):
        path, _ = self.sample(requests=90)
        result = distill(str(path), str(self.root / "out"), 5, 20, 0.75)
        metric = result["metrics"]["rank"]["teacher_topk_retention"]
        self.assertTrue(result["same_budget_verified"])
        self.assertGreater(metric["repaired"], metric["baseline"])
        self.assertTrue((self.root / "out" / "student_model.json").exists())

    def test_comparison_is_machine_readable(self):
        path, _ = self.sample(requests=60)
        distill(str(path), str(self.root / "out"), 5, 6, 0.7)
        data = json.loads((self.root / "out" / "comparison.json").read_text())
        self.assertEqual(data["schema_version"], "1.2")
        self.assertTrue(data["invariants"]["same_recall_set_per_request"])
        self.assertIn("fresh_rank_utility_recall", data["metrics"])
        self.assertEqual(data["paired_uncertainty"]["bootstrap_unit"], "user")
        baseline = json.loads((self.root / "out" / "baseline.json").read_text())
        self.assertEqual(data["paired_uncertainty"]["requests"], baseline["summary"]["requests"])
        self.assertIn("ci_low", data["paired_uncertainty"])

    def test_distill_rejects_missing_features_and_eval_leakage(self):
        path, rows = self.sample(requests=20)
        columns = list(rows[0])
        for row in rows:
            row.pop("feature_price", None)
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=[column for column in columns if column != "feature_price"])
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaises(ValueError):
            distill(str(path), str(self.root / "missing"), 5, 3, 0.75)

        path, rows = self.sample(requests=20)
        for row in rows:
            row["split"] = "train"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "disjoint eval"):
            distill(str(path), str(self.root / "leak"), 5, 3, 0.75)

    def test_schema_rejects_malformed_production_export(self):
        _, rows = self.sample(requests=10)
        rows[0]["teacher_score"] = "NaN"
        rows[1]["kept_rank"] = "maybe"
        issues = validate(rows, list(rows[0]))
        codes = {issue["code"] for issue in issues}
        self.assertIn("invalid_numeric", codes)
        self.assertIn("invalid_stage_flag", codes)

    def test_paired_user_bootstrap_has_known_positive_delta(self):
        baseline = [
            {"request_id": "r1", "user_id": "u1", "utility": "1", "kept_rank": "0"},
            {"request_id": "r2", "user_id": "u2", "utility": "1", "kept_rank": "0"},
        ]
        repaired = [dict(row, kept_rank="1") for row in baseline]
        result = _paired_rank_utility_ci(baseline, repaired, rounds=50, seed=3)
        self.assertAlmostEqual(result["mean_delta"], 1.0)
        self.assertAlmostEqual(result["ci_low"], 1.0)
        self.assertEqual(result["users"], 2)


if __name__ == "__main__":
    unittest.main()
