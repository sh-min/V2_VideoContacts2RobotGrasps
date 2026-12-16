"""Failure cohort, paired outcomes and the moving versus fixed DOT reference."""

import csv
import unittest
from collections import Counter
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from video_grasps.compare.full import checkpoint
from video_grasps.files import digest
from video_grasps.gpu_lift import tracking


class TrackingTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.baseline, self.stage, self.output = (root / label for label in ("baseline", "stage", "out"))
        for path in (self.baseline, self.stage, self.output):
            path.mkdir()
        self.args = tracking.arguments(["--baseline", str(self.baseline), "--output", str(self.output)])
        self.keys = [("cube/0", n) for n in (2, 3, 4, 5)]
        completed = self.stage / "completed.json"
        checkpoint(completed, {})
        checkpoint(
            self.baseline / "config.json",
            {
                "mode": "frozen",
                "initial_pose": "stage1_reference",
                "gpu_only": False,
                "hybrid": True,
                "input": str(self.stage),
                "pairs": self.keys,
                "inputs": {"completed.json": digest(completed)},
            },
        )
        for name, n in self.keys:
            folder = self.baseline / "pairs" / name
            folder.mkdir(parents=True, exist_ok=True)
            row = {"case": name, "fingers": n, "status": "ready", "traces": f"batch/{n}", "trials": 1}
            if n == 5:
                row["dot_error"] = "bad state"
            else:
                row.update(dot_gpu=n == 4, hand_cpu=n == 2)
            if n in (2, 3):
                src = self.baseline / row["traces"] / "dot/gpu"
                src.mkdir(parents=True)
                (src / "batch.npz").touch()
                checkpoint(
                    src / "summary.json", {"trials": [{"success": False, "lift_command_started": n == 3}]}
                )
            checkpoint(folder / f"{n}f.json", row)

    def test_only_dot_failures_with_unambiguous_baseline(self):
        with patch.object(tracking, "frozen_plan", return_value=self.keys):
            _, selected, counts = tracking.cohort(self.args)
            self.assertEqual(list(selected), self.keys[:2])
            self.assertEqual(counts, Counter(success=1, failure=2, error=1))
            self.assertEqual([r["started"] for r in selected.values()], [False, True])
            checkpoint(self.baseline / "batch/2/dot/gpu/summary.json", {"trials": [{"success": True}]})
            with self.assertRaisesRegex(ValueError, "confirmed DOT failure"):
                tracking.cohort(self.args)

    def test_tracking_is_independent_and_resume_is_per_method(self):
        with patch.object(tracking, "frozen_plan", return_value=self.keys):
            _, selected, counts = tracking.cohort(self.args)
        done = {}
        items = [(*key, object(), "ready") for key in selected]

        def simulate(records, attempt, args, *, tracking):
            for name, n, _, _ in records:
                yield {
                    "case": name,
                    "fingers": n,
                    "dot_gpu": (n == 2) == (tracking == "B"),
                    "lift_started": True,
                }

        with (
            patch.object(tracking, "iter_frozen", return_value=items),
            patch.object(tracking, "verify_case"),
            patch.object(tracking, "batched", side_effect=simulate),
        ):
            for row in tracking.records(self.args, self.stage, selected, done, self.output):
                key = (row["case"], row["fingers"])
                done[key, row["method"]] = row
                dest = tracking.result_path(self.output, key, row["method"])
                dest.parent.mkdir(parents=True, exist_ok=True)
                checkpoint(dest, row)
        self.assertEqual(len(done), 4)
        self.assertEqual(done, tracking.completed(self.output, selected))
        tracking.publish(self.output, selected, counts, done)
        self.assertIn("B만 성공 1건, C만 성공 1건", (self.output / "report.md").read_text())
        with (self.output / "summary.csv").open(encoding="utf-8-sig") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 2)
        key = self.keys[0]
        row = done.pop((key, "C"))
        checkpoint(tracking.result_path(self.output, key, "C"), dict(row, dot_error="retry"))
        self.assertEqual(done, tracking.completed(self.output, selected))


@unittest.skipUnless(find_spec("mujoco_warp") and find_spec("warp"), "Optional CUDA installation")
class TrackingKernelTests(unittest.TestCase):
    def test_last_observation_gate_height_rotation_and_failed_load(self):
        import warp as wp

        from video_grasps.gpu_lift.tracking_kernel import track_centers

        if not wp.is_cuda_available():
            self.skipTest("CUDA not available")
        with wp.ScopedDevice("cuda:0"):
            xyz = np.array(
                [[0, 0, 0.03], [0.01, 0, 0.04], [0.05, 0.02, 0.01], [0.09, 0.04, 0.08]], dtype=np.float32
            )
            poses = wp.array(np.stack([xyz, xyz]), dtype=wp.vec3)
            rotation = np.repeat(np.eye(3)[None, :, :], 4, axis=0)
            rotation[2] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
            rot = wp.array(np.stack([rotation, rotation]).astype(np.float32), dtype=wp.mat33)
            local = wp.array(np.array([[[0.024, 0, 0]]] * 2, dtype=np.float32), dtype=wp.vec3)
            schedule = wp.array(
                np.array([[0, 0, 0], [0, 0, 0], [0, 0.04, 0], [0, 0.1, 0]], np.float32), dtype=wp.vec3
            )
            for mode in (0, 1):
                centers = wp.zeros((2, 1), dtype=wp.vec3)
                goals = wp.zeros((2, 4, 1), dtype=wp.vec3)
                for t in (1, 2, 3):
                    lift = wp.array(np.array([int(t > 1), 0], np.int32), dtype=int)
                    tick = wp.array(np.array([t], np.int32), dtype=int)
                    wp.launch(
                        track_centers,
                        dim=(2, 1),
                        inputs=[
                            tick,
                            schedule,
                            lift,
                            1,
                            wp.full(2, 1, dtype=int),
                            mode,
                            local,
                            poses,
                            rot,
                            centers,
                            goals,
                        ],
                    )
                g = goals.numpy()[:, :, 0]
                np.testing.assert_allclose(g[0, 1], [0.024, 0, 0.03], atol=1e-7)
                np.testing.assert_allclose(g[0, 2], [0.034, 0, 0.08], atol=1e-7)
                np.testing.assert_allclose(
                    g[0, 3], [0.05, 0.044, 0.14] if mode else [0.034, 0, 0.14], atol=1e-7
                )
                np.testing.assert_allclose(g[1, 3], [0.05, 0.044, 0.01], atol=1e-7)
