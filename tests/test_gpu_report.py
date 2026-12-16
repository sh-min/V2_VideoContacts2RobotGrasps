"""Pairing checks for the GPU pilot, using synthetic rows only."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from video_grasps.gpu_lift.report import write_report


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.rows = [
            {
                "case": "a",
                "fingers": 2,
                "dot_cpu": True,
                "dot_gpu": False,
                "trials": 3,
                "trial_agreement": 2,
                "dot_cpu_s": 1.0,
                "dot_gpu_s": 2.0,
            },
            {
                "case": "b",
                "fingers": 2,
                "dot_cpu": True,
                "dot_gpu": True,
                "trials": 1,
                "trial_agreement": 1,
                "dot_cpu_s": 21.0,
                "dot_gpu_s": None,
            },
            {
                "case": "a",
                "fingers": 3,
                "dot_cpu": False,
                "dot_gpu": None,
                "dot_error": "오류",
                "dot_cpu_s": 11,
                "dot_gpu_s": 1,
            },
            {
                "case": "b",
                "fingers": 3,
                "dot_cpu": False,
                "hand_cpu": True,
                "hand_gpu": True,
            },
        ]

    def report(self):
        return (self.out / "report.md").read_text(encoding="utf-8")

    def test_partial_then_complete(self):
        write_report(self.out, self.rows[:1], planned=4, hands=[2, 3])
        self.assertIn("| 3지 | 0/2 |", self.report())
        self.assertIn("측정 기록이 없다", self.report())
        write_report(self.out, self.rows, planned=4, hands=[2, 3])
        doc = self.report()
        self.assertIn("| 전체 | 2/4 | 1 | 1 | 2/2 (100.0%) | 1/2 (50.0%) | 1/2 (50.0%) |", doc)
        self.assertIn("3/4 (75.0%) | 1/2 | 1.000 | 2.000 | 0.50× |", doc)
        self.assertIn("| 전체 | 1/4 | 0 | 3 | 1/1 (100.0%)", doc)
        with (self.out / "summary.csv").open(encoding="utf-8-sig") as f:
            results = list(csv.DictReader(f))
        self.assertEqual(results[2]["dot_error"], "오류")
        self.assertEqual(results[3]["hand_gpu"], "True")

    def test_reject_duplicate_without_overwriting(self):
        write_report(self.out, [], planned=4, hands=[2, 3])
        old = self.report()
        with self.assertRaises(ValueError):
            write_report(self.out, self.rows[:1] * 2, planned=4, hands=[2, 3])
        self.assertEqual(self.report(), old)

    def test_frozen_gpu_only_skips_and_errors(self):
        rows = [
            {
                "case": "a",
                "fingers": 2,
                "dot_gpu": True,
                "hand_gpu": False,
                "dot_gpu_s": 1.5,
                "dot_rollout_s": 0.1,
            },
            {
                "case": "b",
                "fingers": 2,
                "dot_gpu": False,
                "hand_gpu": True,
                "dot_gpu_s": 2.5,
                "dot_rollout_s": 0.3,
            },
            {"case": "c", "fingers": 2, "status": "resting_collision"},
            {"case": "a", "fingers": 5, "status": "unsettled"},
            {"case": "b", "fingers": 5, "status": "no_stage1_targets"},
            {"case": "c", "fingers": 5, "dot_error": "driver", "dot_gpu_s": 200.0},
        ]
        write_report(self.out, rows, planned=7, hands={2: 4, 5: 3}, gpu_only=True, frozen=True)
        doc = self.report()
        self.assertIn("전체 | 2/7 | 1 | 3 | 1/2 (50.0%) | 2/2 | 4.000 |", doc)
        self.assertIn("5지 | 0/3 | 1 | 2 |", doc)
        self.assertNotIn("CPU 성공", doc)
        self.assertNotIn("시간비", doc)
        self.assertIn("정착 후 GPU가 선택", doc)
        self.assertIn("GPU 1/7건", doc)
        self.assertIn("2건 합계 0.400초", doc)
        self.assertIn("초기 DOT 없음 1건, 정착 실패 1건, 정착 후 충돌 1건", doc)

    def test_frozen_pair_reference_and_partial_plan(self):
        write_report(self.out, self.rows, planned=6, hands=[2, 3], frozen=True)
        self.assertIn("정착 후 CPU가 선택한 공통 DOT", self.report())
        self.assertIn("CPU 2/6건, GPU 1/6건", self.report())

    def test_no_settle_reports_initial_collisions_and_original_denominator(self):
        rows = [
            {"case": "a", "fingers": 3, "dot_gpu": True, "hand_cpu": True, "initial_balanced": False},
            {"case": "b", "fingers": 3, "status": "initial_collision"},
        ]
        write_report(self.out, rows, planned=2, hands=[3], frozen=True, hybrid=True, no_settle=True)
        doc = self.report()
        self.assertIn("1단계 영상 자세에서", doc)
        self.assertIn("초기 충돌 1건", doc)
        self.assertNotIn("정착 후", doc)
        self.assertIn("GPU 1/2건", doc)
        self.assertIn("CPU 1/2건", doc)

    def test_hybrid_cpu_hands_and_skipped_initial_pose(self):
        rows = [
            {
                "case": "a",
                "fingers": 2,
                "dot_gpu": True,
                "hand_cpu": True,
                "hand_cpu_s": 1.5,
                "hand_reference": "dot_success",
            },
            {
                "case": "b",
                "fingers": 2,
                "dot_gpu": False,
                "hand_cpu": False,
                "hand_cpu_s": 2.5,
                "hand_reference": "failed_dot_diagnostic",
            },
            {
                "case": "c",
                "fingers": 2,
                "dot_gpu": False,
                "hand_cpu": True,
                "hand_cpu_s": 3.0,
                "hand_reference": "command_only_diagnostic",
            },
            {
                "case": "d",
                "fingers": 2,
                "dot_gpu": True,
                "hand_status": "no_clear_start",
                "hand_error": "fit",
            },
        ]
        write_report(self.out, rows, planned=4, hands=[2], hybrid=True, frozen=True)
        doc = self.report()
        self.assertIn("초기 자세를 찾지 못한 1건", doc)
        self.assertIn("GPU 2/4건", doc)
        self.assertIn("정착 후 GPU가 선택", doc)
        self.assertIn("CPU 2/4건", doc)
        self.assertIn("전체 | 3/4 | 0 | 1 | 2/3 (66.7%) | 3/3 | 7.000 |", doc)
        self.assertIn("DOT 성공 후 측정 힘 | 1/1 (100.0%)", doc)
        self.assertIn("DOT 인양 개시 후 실패한 궤적의 측정 힘 | 0/1 (0.0%)", doc)
        self.assertIn("DOT 인양 미개시로 명령만 사용 | 1/1 (100.0%)", doc)
        self.assertNotIn("시간비", doc)
