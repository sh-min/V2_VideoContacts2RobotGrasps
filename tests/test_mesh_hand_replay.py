"""Check mesh hand transfer on synthetic data, without a CUDA device."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import test_gpu_mesh_sites as fixtures

from video_grasps.compare import transfer
from video_grasps.compare.full import checkpoint
from video_grasps.compare.inputs import HANDS
from video_grasps.compare.prepare import MODELS, ROOT
from video_grasps.files import digest, save_npz
from video_grasps.gpu_lift import frozen_hand, pilot
from video_grasps.initialization.settling import fingerprint


class MeshHandTests(unittest.TestCase):
    def test_gpu_reference_matches_prepared_anchors_and_normals(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        targets = {
            "point_object": np.eye(3) * 0.03,
            "normal_object": np.eye(3),
            "aligned_centers_object_m": np.eye(3) * 0.034,
        }
        case = pilot.PilotCase(
            root,
            "cube",
            3,
            SimpleNamespace(pose=np.eye(4), world=lambda p: p),
            targets,
            np.ones((1, 3)),
            None,
            {"physical_object_sha256": "a" * 64, "position_result_sha256": "b" * 64},
        )
        path = case.folder / "targets.npz"
        save_npz(path, targets)
        summary = {
            "targets_sha256": digest(path),
            "timestep_s": 0.002,
            "normal_damping": "lift",
            "physical_object_sha256": case.fingerprint,
            "trials": [{"lift_command_started": True, "success": False, "command_n": [1.0, 1.0, 1.0]}],
        }
        checkpoint(root / "summary.json", summary)
        save_npz(
            root / "batch.npz",
            {
                "loads": case.loads,
                "pose": case.pose,
                "centers": targets["aligned_centers_object_m"],
                "phases": ["lift"],
                "time_s": [0.0],
                "lift": [True],
                "position": np.zeros((1, 1, 3)),
                "rotation": np.eye(3)[None, None],
                "goals": np.zeros((1, 1, 3, 3)),
                "forces": np.zeros((1, 1, 3, 3)),
                "torque": np.zeros((1, 1, 3)),
            },
        )
        saved, _ = frozen_hand._gpu_reference(case, root, 0)
        self.assertEqual(saved["controller"]["normal_damping"], "lift")
        targets["normal_object"] *= -1
        with self.assertRaisesRegex(ValueError, "normal_object"):
            frozen_hand._gpu_reference(case, root, 0)
        np.savez_compressed(path, **targets)
        with self.assertRaisesRegex(ValueError, "prepared mesh targets"):
            frozen_hand._gpu_reference(case, root, 0)

    @unittest.skipUnless((ROOT / "runs/attention_full/models/wrench_0.pt").is_file(), "Needs frozen KP")
    @unittest.skipUnless((MODELS / HANDS[3]).is_dir(), "Needs native Allegro model")
    @patch.dict(os.environ, CGR_MODEL_DIR=str(MODELS))
    def test_mass_normals_and_force_on_both_parts(self):
        box = fixtures.TestMeshSites()
        box.setUp()
        self.addCleanup(box.doCleanups)
        box.pairs = [(box.name, 3)]
        box.prepare_box()
        ((_, _, case, status),) = box.stream("lift", box.pairs)
        self.assertEqual(status, "ready")
        out = box.work / "replay"

        # Geometry identity is independent of the CoACD suffix.
        case.xml.write_text(case.xml.read_text().replace("object_collision_1", "object_collision_right"))
        model = mujoco.MjModel.from_xml_path(str(case.xml))
        self.assertEqual(fingerprint(model), case.fingerprint)
        dot = pilot.run_cpu(case, 0, out / "trial", normal_damping="lift")
        replay = frozen_hand.prepare_replay(
            case,
            out / "reference",
            backend="cpu",
            selected=0,
            trial_dir=out / "trial",
            report=dot,
        )
        self.assertEqual(replay.fingerprint, case.fingerprint)
        self.assertEqual(replay.report["reference_targets_sha256"], digest(case.folder / "targets.npz"))
        self.assertEqual(replay.report["controller"]["normal_damping"], "lift")
        self.assertEqual(replay.report["force_qp"]["arm"], "I")
        np.testing.assert_array_equal(replay.targets["normal_object"], case.targets["normal_object"])

        # Inspect the real hand contacts independently of the controller's parts list.
        observe = transfer.Controller.observe
        contacted = set()

        def check(controller, m, d, frame):
            observe(controller, m, d, frame)
            hand_wrench = np.zeros(6)
            for j, c in enumerate(d.contact):
                a, b = c.geom
                if m.geom_bodyid[a] == controller.obj and b in controller.hands:
                    part, sign = a, -1
                elif m.geom_bodyid[b] == controller.obj and a in controller.hands:
                    part, sign = b, 1
                else:
                    continue
                local = np.empty(6)
                mujoco.mj_contactForce(m, d, j, local)
                if local[0] > 1e-6:
                    contacted.add(m.geom(part).name)
                force, torque = sign * local.reshape(2, 3) @ c.frame.reshape(3, 3)
                hand_wrench[:3] += force
                hand_wrench[3:] += torque + np.cross(c.pos - d.xipos[controller.obj], force)
            measured = np.r_[
                controller.trace["hand_force_world_n"][-1],
                controller.trace["hand_moment_world_nm"][-1],
            ]
            np.testing.assert_allclose(measured, hand_wrench, atol=1e-9)
            self.assertAlmostEqual(controller.weight, 0.24 * 9.81)

        with patch.object(transfer.Controller, "observe", check):
            row = pilot.run_hand(replay, out / "hand")
        self.assertEqual(contacted, {"object_collision", "object_collision_right"})
        self.assertEqual(row["dot"], dot["success"])
