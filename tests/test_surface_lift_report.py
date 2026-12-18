"""Synthetic G lift reports, including unplaced, pending and partial trials."""

import csv
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.surface_lift import report


def job(i, placed=True, prior=(True, True)):
    status = {None: "upstream_error", False: "no_verified_pose", True: "placed"}
    return {
        "case": f"cube/{i}",
        "fingers": i % 4 + 2,
        "mass_kg": 0.04,
        "I_dot": prior[0],
        "J_hand": prior[1],
        "placed": placed,
        "balanced": bool(i % 2) if placed else None,
        "status": status[placed],
    }


def key(j):
    return j["case"], j["fingers"]


def trial(j, **values):
    return dict(case=j["case"], fingers=j["fingers"], **values)


class SurfaceLiftReportTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "out"
        self.out = io.StringIO()
        self.jobs = [
            job(0, False),
            job(1, None),
            job(2, prior=(False, None)),
            job(3, prior=(False, None)),
            job(4, prior=(True, False)),
            job(5),
            job(6, prior=(True, False)),
            job(7),
            job(8, prior=(False, None)),
            job(9, prior=(True, False)),
            job(10, prior=(False, None)),
            job(11),
        ]
        self.dots = {}
        self.hands = {}
        for i, j in enumerate(self.jobs):
            if i >= 3:
                self.dots[key(j)] = trial(
                    j,
                    dot_gpu=i != 4,
                    lift_started=True,
                    peak_cm=3.5 if i == 4 else 10,
                    reach_3=True,
                    hold_3=i != 4,
                    strict_3=i != 4,
                    reach_8=i != 4,
                    dot_error="broken trace" if i == 3 else None,
                )
            if i >= 6:
                self.hands[key(j)] = trial(
                    j,
                    hand_cpu=i >= 9 or i == 6,
                    hand_cpu_strict=i == 9,
                    hand_status="no_clear_start" if i == 7 else "evaluated",
                    hand_error="solver error" if i == 6 else None,
                    hand_reach_3=i != 7,
                    hand_reach_8=i >= 9,
                    missing_pre=i == 8,
                    missing_at_lift=i == 8,
                )

    def run_report(self, write=True):
        with redirect_stdout(self.out):
            report.summarize(self.root, {"jobs": self.jobs}, self.dots, self.hands, write=write)

    def test_status_does_not_create_output(self):
        self.run_report(write=False)
        self.assertFalse(self.root.exists())
        self.assertIn("전체 | 7/12 | 10/12 | 7/12 | 3/7 | 3/12", self.out.getvalue())
        self.assertIn("5지", self.out.getvalue())

    def test_csv_preserves_roster_and_does_not_count_stale_verdicts_on_error(self):
        self.run_report()
        table = self.root / "comparison.csv"
        self.assertTrue(table.read_bytes().startswith(b"\xef\xbb\xbf"))
        with table.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([(r["case"], int(r["fingers"])) for r in rows], list(map(key, self.jobs)))
        self.assertEqual(
            [r["stage"] for r in rows],
            [
                "unplaced",
                "upstream_error",
                "dot_pending",
                "dot_error",
                "dot_failed",
                "hand_pending",
                "hand_error",
                "no_clear_start",
                "hand_failed",
                "success",
                "success",
                "success",
            ],
        )
        self.assertEqual(rows[0]["G_both"], "False")
        self.assertEqual(rows[0]["dot_gpu"], "")
        self.assertEqual(rows[3]["dot_error"], "broken trace")
        self.assertEqual(rows[3]["reach_3"], "")
        self.assertEqual(rows[6]["hand_cpu"], "")
        self.assertEqual(rows[6]["G_dot"], "True")
        self.assertEqual(rows[7]["G_both"], "False")
        self.assertEqual(rows[8]["missing_pre"], "True")
        for i in (1, 2, 3, 5, 6):
            self.assertEqual(rows[i]["G_both"], "")

    def test_denominators_and_paired_differences(self):
        self.run_report()
        text = (self.root / "comparison.md").read_text(encoding="utf-8")
        self.assertIn("평형 충족 | 5/5 (100.0%) | 4/5", text)
        self.assertIn("평형 미충족 | 5/5 (100.0%) | 3/5", text)
        self.assertIn("I → G DOT 인양 | 9/12 | 7/9", text)
        self.assertIn(
            "I·J → G 두 단계 | 7/12 | 3/7 (42.9%) | 3/7 (42.9%) | 1/3 (33.3%) | 2/4 (50.0%) | 2/3", text
        )
        self.assertIn("J → G 손 단독 | 3/5 | 2/3", text)
        self.assertIn("3 cm | 8/10 (80.0%) | 7/10 (70.0%) | 7/10 (70.0%) | 4/7", text)

    def test_no_eligible_dot_and_repeated_atomic_snapshot(self):
        self.jobs = self.jobs[:2]
        self.dots.clear()
        self.hands.clear()
        self.run_report()
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        self.assertEqual(set(before), {"comparison.csv", "comparison.md"})
        self.assertIn("로봇손 전이율은 **—**", before["comparison.md"].decode())
        self.jobs.append(job(2))
        with (
            patch.object(report, "_markdown", side_effect=RuntimeError("interrupted")),
            self.assertRaises(RuntimeError),
        ):
            self.run_report()
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_bad_pairs_and_unmeasured_hand_trials_are_rejected(self):
        j = self.jobs[4]
        self.hands[key(j)] = trial(j, hand_cpu=True)
        with self.assertRaisesRegex(ValueError, "without DOT success"):
            self.run_report()
        self.hands.pop(key(j))
        self.dots[key(j)]["case"] = "cube/1"
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            self.run_report()
        self.jobs.append(j)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.run_report()
        self.assertFalse(self.root.exists())
