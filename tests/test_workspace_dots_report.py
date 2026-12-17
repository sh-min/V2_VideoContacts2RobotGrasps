"""Synthetic coverage for the C/D/E/F paired DOT study."""

import csv
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.workspace_dots import report


def _start(passed, budget=False):
    return {"passed": passed, "nfev": 40 if budget else 6, "projection": {"sqp_status": 9 if budget else 0}}


class TestWorkspaceReport(unittest.TestCase):
    def test_starts_stages_and_signed_depth(self):
        data = {
            "trials": [
                {"stage": "initial", "starts": [_start(False, True), _start(True)]},
                {"stage": "projected", "starts": [_start(True), _start(False)]},
            ],
            "pose": {"gap_mm": [-0.25, 0.9]},
        }
        r = report.metrics(data)
        self.assertTrue(r["initial_passed"] and r["primary_passed"] and r["secondary_passed"])
        self.assertFalse(r["initial_primary_passed"])
        self.assertTrue(r["initial_secondary_passed"])
        self.assertEqual((r["limit_count"], r["nfev"], r["penetration_mm"]), (1, 58, 0.25))
        data["trials"][0]["starts"][1] = _start(False)
        self.assertFalse(report.metrics(data)["initial_passed"])
        self.assertEqual(report.metrics({"closest_metrics": {"gap_mm": [1.3, 2.0]}})["penetration_mm"], 0)
        early = report.metrics({"status": "outside_hand_bounds"})
        self.assertIsNone(early["penetration_mm"])
        self.assertEqual(early["nfev"], 0)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.spec = {
            "jobs": [{"case": "box/0", "fingers": n, "baseline": {"b_placed": False}} for n in (4, 5, 3)],
            "baseline_placed": 1,
            "total_available": 4,
        }
        self.records = {
            ("box/0", n, a): {
                "placed": a in ok,
                "balanced": a == "F",
                "fits": 2,
                "limit_count": 1,
                "initial_primary_passed": a == "F" and n == 5,
            }
            for n, ok in [(4, "CF"), (5, "DF"), (3, "EF")]
            for a in "CDEF"
        }

    def test_partial_does_not_count_missing_as_failure(self):
        del self.records["box/0", 5, "D"]
        out = io.StringIO()
        with redirect_stdout(out):
            report.summarize(self.root, self.spec, self.records, ["err"])
        self.assertIn("5F | D | 0/1 | - | - | -", out.getvalue())
        self.assertIn("C -> D | 2/3 | 0/1 | 1/1 | -1", out.getvalue())
        with self.assertRaises(ValueError):
            report.write_summary(self.root, self.spec, self.records, [])
        self.assertEqual(list(self.root.iterdir()), [])

    def test_full_summary_is_paired_by_case_and_hand(self):
        report.write_summary(self.root, self.spec, self.records, [])
        with (self.root / "summary.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["fingers"] for r in rows], ["4", "5", "3"])
        self.assertEqual([r["C_placed"] for r in rows], ["True", "False", "False"])
        with (self.root / "comparisons.csv").open(encoding="utf-8-sig") as stream:
            pairs = {(r["hand"], r["from_arm"] + r["to_arm"]): r for r in csv.DictReader(stream)}
        cd = pairs["All", "CD"]
        self.assertEqual((cd["gained"], cd["lost"], cd["from_failures"], cd["net"]), ("1", "1", "2", "0"))
        self.assertEqual(pairs["4F", "CE"]["lost"], "1")
        self.assertEqual(pairs["All", "DF"]["gained"], "2")
        self.assertEqual(pairs["All", "EF"]["to_balanced"], "3")
        self.assertEqual(pairs["All", "EF"]["to_initial_primary"], "1")
        self.assertFalse(list(self.root.glob("*.tmp")))
