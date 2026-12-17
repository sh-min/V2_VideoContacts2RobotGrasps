"""Replay L and M on a synthetic cube using the same frozen J trial."""

import os
import unittest
from unittest.mock import patch

import numpy as np
import test_gpu_mesh_sites as fixtures
from scipy.spatial.transform import Rotation
from test_contact_tracking_replay import synthetic_j

from experiments.contact_ik.metrics import measure
from experiments.contact_ik.plan import read
from experiments.dot_pivot import replay
from experiments.lift_support import replay as support
from video_grasps.compare.inputs import HANDS
from video_grasps.compare.prepare import MODELS, ROOT
from video_grasps.files import digest


class TestPivotReplay(unittest.TestCase):
    @unittest.skipUnless((ROOT / "runs/attention_full/models/wrench_0.pt").is_file(), "Needs frozen KP")
    @unittest.skipUnless((MODELS / HANDS[5]).is_dir(), "Needs native hand")
    @patch.dict(os.environ, CGR_MODEL_DIR=str(MODELS))
    def test_paired_native_replay(self):
        box = fixtures.TestMeshSites()
        box.setUp()
        self.addCleanup(box.doCleanups)
        source, row = synthetic_j(box, 5)
        paths = replay.input_paths(source, row)
        l_dir, m_dir = box.work / "L", box.work / "M"
        l_dir.mkdir()
        m_dir.mkdir()
        _, reference = support.replay(source, row, l_dir)
        frozen = {p: digest(p) for root in (source, l_dir) for p in root.rglob("*") if p.is_file()}
        with patch("experiments.contact_ik.solver.solve", side_effect=AssertionError("Unexpected refit")):
            result, native = replay.replay(source, row, m_dir)
        self.assertTrue(all(digest(p) == expected for p, expected in frozen.items()))
        self.assertEqual(native, m_dir / "native.npz")
        self.assertEqual(result, read(m_dir / "metrics.json"))
        verdict = measure(paths["fit"], native, read(paths["summary"])["weight_n"])
        self.assertEqual(result["physical_success"], verdict["success"])
        with self.assertRaisesRegex(ValueError, "empty"):
            replay.replay(source, row, m_dir)

        with np.load(reference) as old, np.load(native) as new, np.load(paths["targets"]) as targets:
            for field in ("time_s", "phase", "dot_sample", "finger_names", "reference"):
                np.testing.assert_array_equal(old[field], new[field])
            lift = np.flatnonzero(new["phase"] == "lift")[0]
            for field in ("qpos", "tip_load_n", "motor_command", "hand_force_world_n"):
                np.testing.assert_array_equal(old[field][: lift + 1], new[field][: lift + 1])
            # L and M preserve the same force and moment in their respective live object frames.
            rot_l, rot_m = [
                Rotation.from_quat(z["qpos"][:, [-3, -2, -1, -4]]).as_matrix() for z in (old, new)
            ]
            for field in ("target_world_n", "target_moment_world_nm"):
                a = np.einsum("t...i,tij->t...j", old[field], rot_l)
                b = np.einsum("t...i,tij->t...j", new[field], rot_m)
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
            anchors = targets["point_object"] @ rot_m.transpose(0, 2, 1) + new["qpos"][:, None, -7:-4]
            np.testing.assert_allclose(new["M_target_world_m"], anchors, rtol=0, atol=1e-10)
            self.assertFalse(any(k.startswith(("L_", "K_")) for k in new.files))
            for name in ("wrist_delta_m", "wrist_rotvec", "support_z_n", "correction_world_n"):
                data = new["M_" + name]
                self.assertTrue(np.isfinite(data).all())
                np.testing.assert_array_equal(old["L_" + name][:lift], data[:lift])
            self.assertLessEqual(np.linalg.norm(new["M_correction_world_n"], axis=-1).max(), 1.0 + 1e-10)
            self.assertLessEqual(new["M_support_z_n"].max(), 0.5 + 1e-10)
            self.assertLessEqual(np.linalg.norm(new["M_wrist_rotvec"], axis=-1).max(), np.deg2rad(15) + 1e-10)
            pivot = new["M_pivot_z_m"]
            self.assertEqual(pivot.shape, new["time_s"].shape)
            np.testing.assert_allclose(pivot[: lift + 1], 0.0, atol=1e-12)
            self.assertGreater(np.abs(pivot[lift:]).max(), 1e-6)
            z = new["M_wrist_delta_m"][:, 2]
            np.testing.assert_allclose(z[lift:] - z[lift], pivot[lift:], rtol=0, atol=1e-10)

            # Reconstruct the commanded centroid height independently from the J wrist
            # and measured L/M lift-start pose, in the rotating wrist frame.
            rise = support.load_reference(paths, row)[2].wrist_rise[lift:]
            with np.load(paths["fit"]) as fit:
                wrist = fit["wrist"][:3, 3] + new["M_wrist_delta_m"][lift:]
                wrist[:, 2] += rise
                rot = Rotation.from_rotvec(new["M_wrist_rotvec"][lift:]) * Rotation.from_matrix(
                    fit["wrist"][:3, :3]
                )
            initial_center = anchors[lift].mean(axis=0)
            local_center = rot[0].inv().apply(initial_center - wrist[0])
            commanded_center = wrist + rot.apply(local_center)
            np.testing.assert_allclose(
                commanded_center[:, 2] - initial_center[2], rise - rise[0], rtol=0, atol=1e-10
            )
