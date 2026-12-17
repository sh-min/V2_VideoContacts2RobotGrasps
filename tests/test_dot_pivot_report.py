"""M reporting on synthetic paired outcomes, without any hand simulation."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.contact_ik.plan import key
from experiments.dot_pivot import report


def result(success, center=8.0):
    return {
        "success": success,
        "peak_cm": 9.0,
        "reach_3": True,
        "reach_5": True,
        "reach_8": True,
        "started_on_support": success,
        "final_hold_s": 0.4,
        "missing_pre": False,
        "pair_full": True,
        "weak_up": False,
        "up_ratio": 0.98,
        "center_end_cm": center,
        "center_error_cm": center - 10.0,
        "center_rmse_cm": abs(center - 10.0),
    }


class TestPivotReport(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.jobs = []
        self.records = {}
        groups = [(True, False, True), (False, True, True), (True, True, False), (False, False, False)]
        for n, (k, l, m) in enumerate(groups, 2):
            job = {
                "case": "cube/0",
                "fingers": n,
                "object_mass_kg": 0.13,
                "J": result(False),
                "K": result(k),
                "L": result(l, center=n + 3.0),
            }
            self.jobs.append(job)
            self.records[key(job)] = {
                "status": "evaluated",
                "M": dict(
                    result(m, 10.0),
                    pivot_end_cm=n - 4.0,
                    pivot_peak_cm=n + 1.0,
                    pivot_speed_m_s=n / 10,
                    wrist_min_cm=min(0, (n - 4) / 2),
                ),
            }
        self.spec = {"planned": 1336, "dot_total": 569, "failed": 242, "jobs": self.jobs}

    def publish(self):
        report.publish(self.root, self.spec, self.records)
        with (self.root / "comparison.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        return (self.root / "comparison.md").read_text(encoding="utf-8"), rows

    def test_matched_transitions_height_and_signed_medians(self):
        text, rows = self.publish()
        self.assertIn("569/1,336 (42.6%)", text)
        self.assertIn("327/569 (57.5%)", text)
        self.assertIn("M 복구 2/4 (50.0%)", text)
        self.assertIn("M의 전체 성공률은 계산할 수 없다", text)
        self.assertIn(
            "| 전체 | 4/4 | 2/4 (50.0%) | 2/4 (50.0%) | 2/4 (50.0%) | 1/2 (50.0%) | 1 | 1/2 (50.0%) |", text
        )
        self.assertIn("| K 성공 → L 실패 | 1/1 | 1/1 (100.0%) | 0 | 5.00 → 10.00 |", text)
        self.assertIn("| K 실패 → L 성공 | 1/1 | 1/1 (100.0%) | 0 | 6.00 → 10.00 |", text)
        self.assertIn("| L | 6.50 | -3.50 | 3.50 | — | — |", text)
        self.assertIn("| M | 10.00 | 0.00 | 0.00 | -0.50 | 4.50 |", text)
        # A valid hold alone does not certify the initial table support.
        self.assertIn("| M | 0/4 (0.0%) | " + "4/4 (100.0%) | " * 4 + "2/4 (50.0%) |", text)
        self.assertEqual([r["fingers"] for r in rows], list("2345"))
        self.assertEqual(rows[0]["L_center_error_cm"], "-5.0")
        self.assertEqual(rows[0]["M_pivot_end_cm"], "-2.0")
        self.assertEqual(rows[0]["M_pivot_speed_m_s"], "0.2")
        self.assertEqual(rows[0]["M_wrist_min_cm"], "-1.0")
        self.assertIn("0.5 cm 넘게 낮아진 사례는 1/4 (25.0%)", text)
        self.assertIn("중앙값 0.350 m/s, 최댓값 0.500 m/s", text)
        self.assertEqual(rows[0]["L_pivot_end_cm"], "")
        self.assertEqual(rows[0]["M_success"], "True")

    def test_incomplete_rows_are_neither_success_nor_loss(self):
        self.records.pop(key(self.jobs[1]))
        self.records[key(self.jobs[2])] = {"status": "error", "error": "synthetic error"}
        text, rows = self.publish()
        self.assertIn("M 복구 1/4 (25.0%)", text)
        self.assertIn("미처리 1건 · 오류 1건", text)
        self.assertIn("판정 완료 2건", text)
        self.assertIn("K 실패 → L 성공 | 0/1 | 0/1 (0.0%) | 0 | —", text)
        self.assertEqual(rows[1]["status"], "pending")
        self.assertEqual(rows[1]["L_success"], "True")
        self.assertEqual(rows[1]["M_success"], "")
        self.assertEqual(rows[2]["M_pivot_peak_cm"], "")
        self.assertEqual(rows[2]["error"], "synthetic error")
        self.records.clear()
        text, rows = self.publish()
        self.assertIn("미처리 4건", text)
        self.assertNotIn("궤적 RMSE", text)
        self.assertTrue(all(not r["M_success"] for r in rows))

    def test_rejects_an_ineligible_j_success(self):
        self.jobs[0]["J"]["success"] = True
        with self.assertRaisesRegex(ValueError, "Expected J failure"):
            self.publish()
