"""Synthetic box checks for the paired GPU benchmark's frozen inputs."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np

from video_grasps.files import digest
from video_grasps.gpu_lift import pilot
from video_grasps.stage05_lift.episode import object_fingerprint


class PilotTests(unittest.TestCase):
    def test_preserves_failed_dot_trials_and_refuses_changed_input(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "inputs"
            source = Path(tmp) / "demo"
            source.mkdir()
            pose = np.eye(4)
            pose[2, 3] = 0.03
            pose_path = source / "settled_pose.npy"
            np.save(pose_path, pose)
            demo = SimpleNamespace(
                folder=source,
                pose_path=pose_path,
                pose=pose,
                hashes={
                    "settled_pose.npy": digest(pose_path),
                    "geometry.npz": "box",
                    "haco_reference.npz": "haco",
                },
                vertices=np.indices((2, 2, 2)).reshape(3, -1).T * 0.06 - 0.03,
            )
            folder = root / "apple/2f"
            folder.mkdir(parents=True)
            xml = folder / "scene.xml"
            xml.write_text("""<mujoco><worldbody>
              <body name="object"><freejoint name="object_free"/>
                <geom name="object_collision" type="box" size=".03 .03 .03" mass=".12"/>
              </body><geom name="support_surface" type="plane" size="1 1 .1"/>
            </worldbody></mujoco>""")
            model = mujoco.MjModel.from_xml_path(str(xml))
            fingerprint = object_fingerprint(
                model, model.geom("object_collision").id, model.geom("support_surface").id
            )
            np.savez(folder / "fit.npz", controls=[0.1])
            normals = np.array([[-1.0, 0, 0], [1.0, 0, 0]])
            targets = {
                "hand": pilot.HANDS[2],
                "finger_names": np.array(["left", "right"]),
                "trajectory_sha256": digest(folder / "fit.npz"),
                "geometry_sha256": "box",
                "model_sha256": "model",
                "haco_sha256": "haco",
                "point_object": normals * 0.03,
                "normal_object": normals,
                "source_frame_ids_per_finger": np.array([7, 8]),
                "triangle_id": [0, 1],
                "barycentric": np.eye(3)[:2],
            }
            np.savez(folder / "targets.npz", **targets)
            loads = np.array([[0.02, 0.02], [0.03, 0.03]])
            original = pilot.PilotCase(
                root, "apple", 2, demo, targets, loads, 1, {"physical_object_sha256": fingerprint}
            )
            run = Path(tmp) / "trial"
            report = pilot.run_cpu(original, 1, run)
            self.assertFalse(report["success"])
            run.rename(folder / "dot")
            trials = [{"command_n": x.tolist(), "result": report["result"]} for x in loads]
            (folder / "search.json").write_text(json.dumps({"trials": trials, "selected": 1}))
            with patch.object(pilot, "Demo", return_value=demo):
                case = pilot.load_case(root, "apple", 2)
                self.assertEqual(case.selected, 1)
                np.testing.assert_array_equal(case.loads, loads)
                with self.assertRaises(ValueError):
                    pilot.run_cpu(case, 0, folder / "new")
                with self.assertRaises(ValueError):
                    pilot.run_hand(case, root)
                with patch.object(pilot.torque, "run_pair", return_value=[{"dot": False}]) as replay:
                    output = Path(tmp) / "test"
                    self.assertFalse(pilot.run_hand(case, output)["dot"])
                    replay.assert_called_once_with(
                        (root, output, "apple", 2, 8, 0.52, pilot.torque.MODES),
                        alphas=(0.25,),
                        demo=demo,
                    )
                xml.write_text("<mujoco/>")
                with self.assertRaisesRegex(ValueError, "Changed pilot inputs"):
                    pilot.load_case(root, "apple", 2)
