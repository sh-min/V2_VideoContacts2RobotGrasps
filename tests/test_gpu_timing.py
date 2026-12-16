"""Checks for DOT contact dwell, paired comparisons and equal hold windows."""

import unittest
from collections import Counter
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from video_grasps.gpu_lift import timing, tracking
from video_grasps.stage05_lift import LiftCriteria


class TimingTests(unittest.TestCase):
    def test_deadline_support_and_interruption(self):
        matched = np.full((6, 20, 2), 0.05)
        conditions = np.zeros((6, 20, 3))
        conditions[:, :, 0] = 0.1
        matched[1, 6, 1] = 0.049
        conditions[2, 7, 2] = 0.05
        conditions[3, :, 0] = 0
        conditions[3:, :, 1] = 1.2
        conditions[4, 2:, 0] = 0
        conditions[5, 2:, :2] = [0, 0.9]

        def check(steps):
            return timing.launch_frames(matched, conditions, 2, 17, steps, LiftCriteria(), 1.2)

        # At 2 ms per step, 20 ms requires 11 consecutive valid observations.
        np.testing.assert_array_equal(check(timing.intervals(20, 0.002, 16)), [12, 17, -1, -1, 12, -1])
        np.testing.assert_array_equal(check(0), [2, 2, 2, -1, 2, -1])
        for ms in [-2, 1, 32]:
            with self.assertRaises(ValueError):
                timing.intervals(ms, 0.002, 16)

    def test_selection_uses_all_archived_loads_and_only_unstarted_A(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = tracking.arguments(["--timing", "--baseline", str(root)])
            cases = {}
            for n in (2, 3, 4):
                folder = root / str(n)
                folder.mkdir()
                cases["box/0", n] = {"trace": str(n), "trials": 2, "started": n == 4}
                if n == 4:
                    continue
                normal = np.full((2, 376, n), 0.06)
                normal[:, -1, 0] = 0.01
                matched = normal.copy()
                if n == 3:
                    normal[1, -1, 0] = 0.06
                np.savez(
                    folder / "batch.npz",
                    normal=normal,
                    matched=matched,
                    phases=["settle"] * 151 + ["squeeze"] * 225,
                    time_s=np.arange(376) * 0.002,
                    lift=np.zeros(2),
                    conditions=np.tile([0.1, 0.0, 0.0], (2, 376, 1)),
                )
            self.assertEqual(args.dwell_ms, 20)
            selected = timing.select(args, cases)
            self.assertEqual(list(selected), [("box/0", 2)])
            self.assertAlmostEqual(selected["box/0", 2]["archived_ready_s"], 0.322)
            args.all_gated = True
            self.assertEqual(len(timing.select(args, cases)), 2)

    def test_timing_runs_four_independent_conditions_and_resumes_by_method(self):
        key = ("box/0", 3)
        args = tracking.arguments(["--timing"])
        with (
            patch.object(tracking, "iter_frozen", return_value=[(*key, object(), "ready")]),
            patch.object(tracking, "verify_case"),
            patch.object(tracking, "batched", return_value=[{"dot_gpu": True}]) as simulate,
        ):

            def methods(done):
                return [
                    row["method"] for row in tracking.records(args, Path("."), {key: {}}, done, Path("."))
                ]

            self.assertEqual(methods({}), list(timing.METHODS))
            self.assertEqual(
                [call.kwargs for call in simulate.call_args_list],
                [{"tracking": ctrl, "dwell_ms": dwell} for ctrl in (None, "B") for dwell in (None, 20)],
            )
            self.assertEqual(
                methods({(key, "B_fixed"): {"dot_gpu": True}}), ["A_fixed", "A_ready", "B_ready"]
            )

    def test_report_uses_whole_cohort_and_excludes_errors_from_pairs(self):
        selected = {
            ("box", n): {
                "case": "box",
                "fingers": n,
                "trials": 2,
                "low_load": True,
                "archived_ready_s": None,
            }
            for n in (2, 3, 4)
        }
        done = {
            (("box", 2), "B_fixed"): {"lift_started": True, "dot_gpu": False},
            (("box", 2), "B_ready"): {"lift_started": True, "dot_gpu": True},
            (("box", 3), "B_ready"): {"dot_error": "error"},
        }
        lines, rows = timing.report(selected, Counter(failure=3), done, 20)
        self.assertEqual(len(rows), 3)
        self.assertIn("| 전체 | B_ready | 1/3 | 1/3 | 1/3 (33.3%) | 1 | 1 |", lines)
        self.assertIn("B 비교 가능 1/3건 중 ready만 성공 1건", "\n".join(lines))


@unittest.skipUnless(find_spec("mujoco_warp") and find_spec("warp"), "Optional CUDA installation")
class TimingKernelTests(unittest.TestCase):
    def test_asynchronous_gpu_worlds_have_equal_lift_and_hold_windows(self):
        import warp as wp

        from video_grasps.gpu_lift.dot import run_many
        from video_grasps.gpu_lift.synthetic import cube

        if not wp.is_cuda_available():
            self.skipTest("CUDA not available")
        with TemporaryDirectory() as folder:
            c = cube(Path(folder) / "scene")
            c.loads = np.vstack([c.loads, [0.6, 0.6]])
            for controller in (None, "B"):
                dest = Path(folder) / str(controller)
                summary = run_many([c], [dest], tracking=controller, dwell_ms=20)[0]
                trials = summary["trials"]
                self.assertIsNone(trials[0]["launch_s"])
                self.assertTrue(trials[1]["success"])
                self.assertLess(trials[1]["launch_s"], trials[2]["launch_s"])
                self.assertLess(trials[2]["launch_s"], 0.75)
                with np.load(dest / "batch.npz") as z:
                    self.assertEqual(z["launch_frame"][0], -1)
                    self.assertEqual(z["valid_frames"][0], 376)
                    self.assertFalse(np.any(z["phases"][0] == "lift"))
                    for j in [1, 2]:
                        phases = z["phases"][j]
                        gate = z["launch_frame"][j]
                        end = z["valid_frames"][j]
                        self.assertEqual(gate + 926, end)
                        self.assertTrue(np.all(phases[gate + 1 : gate + 501] == "lift"))
                        self.assertTrue(np.all(phases[gate + 501 : end] == "hold"))
                        self.assertTrue(np.all(phases[end:] == "unused"))
                        self.assertLessEqual(trials[j]["final_hold_s"], 0.85)
                        goals = z["goals"][j]
                        np.testing.assert_allclose(
                            goals[end - 1, :, 2] - goals[gate + 1, :, 2], 0.1, atol=2e-6
                        )
