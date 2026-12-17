"""Exercise M's geometric correction, archived diagnostics and resume on synthetic inputs."""

import csv
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import test_gpu_mesh_sites as fixtures
from scipy.spatial.transform import Rotation
from test_contact_tracking_replay import synthetic_j
from test_contact_tracking_study import _j_archive

from experiments.contact_ik.plan import ROOT, entry, read
from experiments.contact_ik.study import save
from experiments.contact_tracking import study as k_study
from experiments.dot_pivot import plan, study
from experiments.dot_pivot.controller import pivot_z
from experiments.lift_support import study as l_study
from experiments.lift_support.controller import LiftStart
from video_grasps.compare.inputs import HANDS
from video_grasps.compare.prepare import MODELS
from video_grasps.files import digest


class TestPivot(unittest.TestCase):
    def test_signed_rotation_with_nonzero_initial_orientation(self):
        initial = Rotation.from_rotvec([0.07, -0.02, 0.04])
        start = LiftStart(
            np.zeros(3), np.eye(3), np.zeros(3), initial.as_rotvec(), np.array([-0.2, 0.0, 0.0])
        )
        self.assertAlmostEqual(pivot_z(start, start.turn), 0.0)
        for angle in (-0.2, 0.0, 0.2):
            turn = (Rotation.from_rotvec([0, angle, 0]) * initial).as_rotvec()
            self.assertAlmostEqual(pivot_z(start, turn), 0.2 * np.sin(angle))
            yaw = (Rotation.from_rotvec([0.0, 0.0, angle]) * initial).as_rotvec()
            self.assertAlmostEqual(pivot_z(start, yaw), 0.0)

    def test_center_metrics_use_physical_centroid_and_aligned_samples(self):
        with TemporaryDirectory() as tmp:
            native, episode = Path(tmp) / "native.npz", Path(tmp) / "episode.npz"
            goal = np.zeros((4, 2, 3))
            goal[:, :, 2] = np.array([0.0, 0.01, 0.03, 0.11])[:, None]
            center = np.zeros((5, 2, 3))
            center[:, :, 2] = np.array([0.3, 0.3, 0.3, 0.31, 0.37])[:, None]
            center[:, 0, 2] -= 0.01
            center[:, 1, 2] += 0.01
            correction = np.array([0, 0, 0, -0.03, -0.02])
            wrist = np.zeros((5, 3))
            wrist[:, 2] = 0.003 + correction
            np.savez(episode, probe_goal_world_m=goal)
            np.savez(
                native,
                phase=np.array(["approach", "squeeze", "lift", "lift", "hold"]),
                time_s=0.002 * np.arange(5),
                dot_sample=[0, 0, 1, 2, 3],
                M_target_world_m=center,
                M_pivot_z_m=correction,
                M_wrist_delta_m=wrist,
                M_support_z_n=np.zeros((105, 2)),
            )
            result = plan.center_metrics(native, episode, "M")
            self.assertAlmostEqual(result["center_end_cm"], 7.0)
            self.assertAlmostEqual(result["center_error_cm"], -3.0)
            self.assertAlmostEqual(result["center_rmse_cm"], np.sqrt(10 / 3))
            self.assertAlmostEqual(result["pivot_peak_cm"], 3.0)
            self.assertAlmostEqual(result["pivot_end_cm"], -2.0)
            self.assertAlmostEqual(result["wrist_min_cm"], -1.0)

    def test_regressions_subset_and_expanding_resume(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                {
                    "case": "cube/0",
                    "fingers": n,
                    "J": {"success": False},
                    "K": {"success": k},
                    "L": {"success": l},
                }
                for n, k, l in ((2, True, False), (3, False, True), (4, True, True), (5, False, False))
            ]
            source = {"failed": 4, "jobs": rows}
            args = study.arguments(["--input", tmp, "--scope", "regressions"])
            with patch.object(plan, "verified_l", return_value={plan.key(j): j for j in rows}):
                selected = plan.select(args, source)
            self.assertEqual(selected, [rows[0]])
            current = {"arm": "M", "scope": "regressions", "jobs": selected}
            save(root / "config.json", current)
            extended = dict(current, scope="failures", jobs=rows)
            self.assertEqual(study.completed(root, extended), {})
            save(root / "config.json", extended)
            with self.assertRaisesRegex(ValueError, "narrower scope"):
                study.completed(root, current)

    @unittest.skipUnless((ROOT / "runs/attention_full/models/wrench_0.pt").is_file(), "Needs frozen KP")
    @unittest.skipUnless((MODELS / HANDS[3]).is_dir(), "Needs native hand")
    @patch.dict(os.environ, CGR_MODEL_DIR=str(MODELS))
    def test_synthetic_runner_resume_and_archive_checks(self):
        box = fixtures.TestMeshSites()
        box.setUp()
        self.addCleanup(box.doCleanups)
        source, row = synthetic_j(box, 3)
        _j_archive(source, [row])
        k_root, l_root, root = [box.work / n for n in ("K", "L", "M")]
        inputs = ["--input", str(source), "--workers", "1"]
        k_study.run(k_study.arguments([*inputs, "--output", str(k_root)]))
        l_study.run(l_study.arguments([*inputs, "--comparison", str(k_root), "--output", str(l_root)]))
        protected = {p: digest(p) for d in (source, k_root, l_root) for p in d.rglob("*") if p.is_file()}

        def run(*extra):
            study.run(
                study.arguments(["--input", str(l_root), "--output", str(root), "--workers", "1", *extra])
            )

        run("--plan")
        self.assertFalse(root.exists())
        run()
        result = read(entry(root, row))
        self.assertEqual(result["status"], "evaluated")
        self.assertIn("center_rmse_cm", result["L"])
        self.assertIn("center_rmse_cm", result["M"])
        self.assertGreater(result["M"]["pivot_peak_cm"], 0)
        with (root / "comparison.csv").open(encoding="utf-8-sig") as f:
            table = list(csv.DictReader(f))
        self.assertEqual(len(table), 1)
        self.assertEqual(table[0]["M_success"], str(result["M"]["success"]))
        self.assertEqual(float(table[0]["M_pivot_end_cm"]), result["M"]["pivot_end_cm"])
        before = digest(root / "comparison.csv")
        with patch.object(study, "ProcessPoolExecutor", side_effect=AssertionError("Unexpected extra trial")):
            run("--resume", "--plan")
            run("--resume")
            run("--status")
        self.assertEqual(before, digest(root / "comparison.csv"))
        self.assertTrue(all(digest(p) == sha for p, sha in protected.items()))
        (root / result["work"] / "native.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed M files"):
            run("--resume", "--plan")
