"""Check paired reports with synthetic placement, lift and retry outcomes."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.approach_dots.cohort import key
from experiments.physical_shortlist.report import FLAGS, report, rows_for


class TestRecoveryReport(unittest.TestCase):
    def setUp(self):
        jobs = [{"case": f"cube/{i // 2}", "fingers": 2 + i % 2} for i in range(6)]
        self.keys = [key(j) for j in jobs]
        self.spec = {
            "arms": {"E": 0, "F": 0.1},
            "jobs": jobs,
            "cohort": "under8",
            "baseline": {k: {"reach_8": False, "strict_8": False} for k in self.keys},
        }

    def test_exclusive_stages_and_partial_pairs(self):
        results = {}
        for i, name in enumerate(self.keys):
            results["E", name] = {k: (j < i) for j, k in enumerate(FLAGS)}
        results["E", self.keys[0]] = {"placed": False, "status": "no_approach_path"}
        e = results["E", self.keys[5]]
        e.update(best_pool=0.0, best_24=0.0, best_3=0.2, nominal_selected=0.1, worst_selected=0.2)
        results["F", self.keys[0]] = dict(e, nominal_selected=9, worst_selected=10)
        results["F", self.keys[4]] = None
        results["F", self.keys[5]] = dict(e, strict_8=False, nominal_selected=0.15, worst_selected=0.17)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            md = report(path, self.spec, results, save=True)
            self.assertEqual((path / "comparison.md").read_text(), md + "\n")
            with (path / "comparison.csv").open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 12)
        self.assertEqual(
            [r["outcome"] for r in rows[:6]],
            ["placement", "no_start", "below_8", "lost_height", "lost_support", "success"],
        )
        self.assertEqual(rows[0]["strict_8"], "False")
        self.assertEqual(rows[10]["state"], "error")
        self.assertEqual(rows[7]["state"], "pending")
        self.assertEqual(rows[10]["strict_8"], "")
        self.assertEqual(rows[7]["strict_8"], "")
        self.assertEqual(rows[7]["D_strict_8"], "False")
        self.assertIn("| E | 전체 | 6/6 | 0 |", md)
        self.assertIn("| F | 전체 | 2/6 | 1 |", md)
        self.assertIn("| F | 2 | 1/3 | 1 |", md)
        self.assertIn("2건 중 E만 성공 1건, F만 성공 1건", md)
        self.assertIn("기본 위치에서 E 0.1000, F 0.1500", md)
        self.assertIn("| 1/1 (100.0%) | 0/1 (0.0%) |", md)

    def test_one_arm_no_completed_runs(self):
        self.spec.update(arms={"F": 0.1}, cohort="failed")
        rows = rows_for(self.spec, {})
        self.assertTrue(all(r["state"] == "pending" and "outcome" not in r for r in rows))
        md = report(None, self.spec, {}, save=False)
        self.assertIn("| F | 전체 | 0/6 | 0 | — |", md)
        self.assertNotIn("두 조건 모두 완료한 사례", md)
