"""Synthetic recovery counts, independent of the simulator and study archives."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.contact_tracking import report


def metrics(peak, *, success=False, missing=False, weak=False, supported=True):
    return {
        "success": success,
        "peak_cm": peak,
        "missing_pre": missing,
        "weak_up": weak,
        "started_on_support": supported,
        "final_hold_s": 0.6 if success or not supported else 0.0,
        "reach_3": peak >= 3,
        "reach_5": peak >= 5,
        "reach_8": peak >= 8,
        "target_ratio": 1.1,
        "up_ratio": -0.4 if weak else 1.0,
    }


def config():
    baselines = [
        metrics(0.09, missing=True, weak=True),
        metrics(3),
        metrics(8, supported=False),
        metrics(5, missing=True),
        metrics(0.1),
    ]
    jobs = [
        {"case": f"box/{i}", "fingers": 2 + i % 2, "object_mass_kg": 0.24, "J": row}
        for i, row in enumerate(baselines)
    ]
    return {"planned": 16, "dot_total": 9, "failed": 5, "scope": "failures", "jobs": jobs}


class TestRecoveryReport(unittest.TestCase):
    def setUp(self):
        self.spec = config()
        self.records = {
            ("box/0", 2): {"status": "evaluated", "K": metrics(9, success=True)},
            ("box/1", 3): {"status": "evaluated", "K": metrics(0.1, missing=True, weak=True)},
            ("box/2", 2): {"status": "evaluated", "K": metrics(8, supported=False)},
            ("box/3", 3): {"status": "error", "error": "synthetic test"},
        }

    def test_paired_and_planned_totals(self):
        text = report.summary(self.spec, self.records)
        self.assertIn("9/16 (56.2%)", text)
        self.assertIn("5/9 (55.6%)", text)
        self.assertIn("K 인양 복구 1/5 (20.0%)", text)
        self.assertIn("미처리 1건 · 오류 1건", text)
        self.assertIn("| 전체 | 3/5 | 1/5 (20.0%) | 2 | 1 |", text)
        self.assertIn("| 2지 | 2/3 | 1/3 (33.3%)", text)
        self.assertIn("| J 손끝 누락 | 1/2 | 1/2 (50.0%)", text)
        self.assertIn("| J 누락 없음 | 2/3 | 0/3", text)
        self.assertIn("| 전체 | 1/1 (100.0%) | 1/2 (50.0%) | 1/1 (100.0%) | 1/2 (50.0%) |", text)
        self.assertIn("| K | 0/3 (0.0%) | 1/3 (33.3%) | 2/3 (66.7%) | 2/3 (66.7%) | 2/3 (66.7%) | 1/3", text)
        self.assertIn("K에서 초기 테이블 지지 기준 미달은 1건", text)
        self.assertIn("이 중 1건은 마지막 유지 조건", text)

    def test_csv_preserves_all_selected_cases(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            report.publish(out, self.spec, {})
            self.assertIn("미처리 5건", (out / "comparison.md").read_text())
            report.publish(out, self.spec, self.records)
            self.assertEqual((out / "comparison.md").read_text(), report.summary(self.spec, self.records))
            with (out / "comparison.csv").open(encoding="utf-8-sig") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(len(rows), 5)
            self.assertEqual(rows[0]["K_success"], "True")
            self.assertEqual(rows[1]["K_missing_pre"], "True")
            self.assertEqual(rows[2]["K_started_on_support"], "False")
            self.assertEqual(rows[3]["error"], "synthetic test")
            self.assertEqual(rows[3]["K_success"], "")
            self.assertEqual(rows[4]["status"], "pending")
            self.assertEqual(rows[4]["J_peak_cm"], "0.1")
            self.assertEqual(rows[4]["K_peak_cm"], "")

    def test_only_missing_subset_never_counts_untested_cases(self):
        spec = dict(self.spec, scope="missing", jobs=self.spec["jobs"][:1])
        text = report.summary(spec, {("box/0", 2): self.records["box/0", 2]})
        self.assertIn("K 인양 복구 1/1 (100.0%)", text)
        self.assertIn("| 전체 | 1/1 (100.0%) | — | 1/1 (100.0%) | — |", text)
        self.assertNotIn("잠정 결과", text)
        self.assertNotIn("5/16", text)
        self.assertNotIn("J 누락 없음", text)

    def test_rejects_a_successful_j_row(self):
        self.spec["jobs"][0]["J"]["success"] = True
        with self.assertRaisesRegex(ValueError, "J hand failure"):
            report.summary(self.spec, {})
