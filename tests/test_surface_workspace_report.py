"""Synthetic B, F and G results on deliberately overlapping recording IDs."""

import csv
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.surface_workspace import report


class TestSurfaceReport(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.spec = {"jobs": [], "baseline_placed": 3, "total_available": 6}
        self.records = {}
        for case, n, successes in (("box/0", 5, "BF"), ("box/0", 4, "G"), ("cup/1", 5, "BFG")):
            self.spec["jobs"].append(
                {"case": case, "fingers": n, "baseline": {"b_placed": "B" in successes, "b_balanced": n == 5}}
            )
            for arm in "FG":
                ok = arm in successes
                self.records[case, n, arm] = {
                    "placed": ok,
                    "balanced": case == "cup/1",
                    "status": "placed" if ok else ("no_workspace_set" if arm == "G" else "no_verified_pose"),
                }

    def read(self, filename):
        with (self.root / filename).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    def test_f_only_then_full_comparison(self):
        only_f = {k: v for k, v in self.records.items() if k[2] == "F"}
        report.write_summary(self.root, self.spec, only_f, [], f_only=True)
        self.assertFalse((self.root / "summary.csv").exists())
        early = self.read("summary_F.csv")
        self.assertEqual([r["F_placed"] for r in early], ["True", "False", "True"])
        self.assertNotIn("G_placed", early[0])
        self.assertEqual({r["to_arm"] for r in self.read("comparisons_F.csv")}, {"F"})
        report.write_summary(self.root, self.spec, self.records, [])
        self.assertEqual(self.read("summary_F.csv"), early)
        self.assertEqual([r["G_placed"] for r in self.read("summary.csv")], ["False", "True", "True"])
        pairs = {(r["hand"], r["from_arm"] + r["to_arm"]): r for r in self.read("comparisons.csv")}
        fg = pairs["All", "FG"]
        self.assertEqual((fg["gained"], fg["lost"], fg["retained"], fg["net"]), ("1", "1", "1", "0"))
        self.assertEqual((fg["matched"], fg["to_no_workspace_set"]), ("3", "1"))
        self.assertEqual((pairs["5F", "BG"]["lost"], pairs["4F", "BG"]["gained"]), ("1", "1"))
        self.assertEqual((pairs["All", "BF"]["from_balanced"], fg["to_balanced"]), ("2", "1"))

    def test_partial_results_have_matched_denominators(self):
        del self.records["box/0", 4, "G"]
        out = io.StringIO()
        with redirect_stdout(out):
            report.summarize(self.root, self.spec, self.records, ["failed"])
        self.assertIn("F -> G | 2/3 | - | 1/2 | -1", out.getvalue())
        self.assertIn("4F | G | 0/1 | - | - | -", out.getvalue())
        with self.assertRaisesRegex(ValueError, "incomplete"):
            report.write_summary(self.root, self.spec, self.records, [])
        self.assertFalse(list(self.root.iterdir()))

    def test_g_preserves_early_screen_counts_without_manufacturing_an_ik_failure(self):
        counts = {"wrist_count": 25, "eligible_wrists": 0, "valid_sets": 0, "kp_scored": 0}
        result = report.metrics({"status": "no_workspace_set", "candidates": counts, "trials": []})
        self.assertEqual({k: result[k] for k in counts}, counts)
        self.assertEqual(result["nfev"], 0)
        self.assertIsNone(result["penetration_mm"])
        self.assertNotIn("eligible_wrists", report.metrics({"status": "outside_hand_bounds"}))
