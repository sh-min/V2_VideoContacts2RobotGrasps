"""Self-contained mesh box. No HRDexDB inputs or experiment outputs are needed."""

import json
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull

from experiments.approach_dots import lift
from experiments.lift_distance import schedules
from experiments.reachable_dots.scene import Scene
from video_grasps.compare.inputs import Demo
from video_grasps.compare.placement import DotPlacement
from video_grasps.gpu_lift.synthetic import cube
from video_grasps.stage03_surface_targets.dot_sets import screen


def falling_box(folder):
    c = cube(folder / "cube")
    model = mj.MjModel.from_xml_path(str(c.xml))
    demo = Demo.__new__(Demo)
    demo.pose = c.pose.copy()
    demo.pose[2, 3] += 0.027
    demo.rotation, demo.origin = demo.pose[:3, :3], demo.pose[:3, 3]
    hull = ConvexHull(c.vertices)
    demo.vertices, demo.hull_ids, demo.faces = c.vertices, hull.vertices, hull.simplices
    demo.center = demo.origin.copy()
    demo.hashes = {}
    placement = DotPlacement(c.xml, demo, check_surface_gap=True)
    # Both side faces and a bottom site that becomes invalid after settling.
    normals = np.vstack((c.targets["normal_object"], [0, 0, -1]))
    triangles = np.argmax(normals @ hull.equations[:, :3].T, axis=1)
    points = 0.02 * normals
    bary = np.array(
        [
            np.linalg.lstsq(np.vstack((tri.T, np.ones(3))), np.r_[point, 1], rcond=None)[0]
            for point, tri in zip(points, demo.vertices[demo.faces[triangles]])
        ]
    )
    material = {
        "point": points,
        "normal": normals,
        "tri": triangles,
        "bary": bary,
        "is_face": np.ones(3, bool),
    }
    sites = screen(material, demo.vertices, demo.faces, placement)
    binding = SimpleNamespace(finger_names=("left", "right"))
    audit = {"object_mass_kg": 0.12, "physical_object_sha256": c.fingerprint}
    return Scene(demo, binding, model, placement, sites, {"case": "cube/0"}, audit, c.xml, [])


def side_targets(scene):
    s = scene.sites
    return {
        "point_object": s["point"][:2],
        "normal_object": s["normal"][:2],
        "triangle_id": s["tri"][:2],
        "barycentric": s["bary"][:2],
        "alignment_m": s["offset"][:2],
        "aligned_centers_object_m": s["center"][:2],
        "finger_names": np.array(scene.binding.finger_names),
        "reference_pose": scene.demo.pose.copy(),
    }


class InputChecks(unittest.TestCase):
    def test_contact_and_mass_identity(self):
        with TemporaryDirectory() as tmp:
            scene = falling_box(Path(tmp))
            targets = side_targets(scene)
            lift._verified_case(scene, targets)
            with self.assertRaisesRegex(ValueError, "settled target pose"):
                lift._verified_case(scene, dict(targets, reference_pose=np.eye(4)))
            with self.assertRaisesRegex(ValueError, "alignment"):
                lift._verified_case(scene, dict(targets, alignment_m=np.array([0.0, 0.001])))
            with self.assertRaisesRegex(ValueError, "measured mass"):
                lift._verified_case(replace(scene, audit=dict(scene.audit, object_mass_kg=0.2)), targets)


@unittest.skipUnless(find_spec("mujoco_warp") and find_spec("warp"), "Requires Warp")
class SettledLift(unittest.TestCase):
    def test_new_sites_then_one_q15(self):
        import warp as wp

        wp.config.quiet = True
        if not wp.is_cuda_available():
            self.skipTest("Needs CUDA")
        with TemporaryDirectory() as tmp, wp.ScopedDevice("cuda:0"):
            original, cache = falling_box(Path(tmp)), {}
            scene, state = lift.settled_scene(original, cache)
            self.assertEqual(original.sites["reason"].tolist(), ["ok"] * 3)
            self.assertEqual(scene.sites["reason"].tolist(), ["ok", "ok", "table"])
            self.assertAlmostEqual(original.demo.origin[2], 0.047)
            self.assertAlmostEqual(scene.demo.center[2], 0.020, delta=0.001)
            self.assertIsNot(original.placement, scene.placement)
            other_hand = replace(original, binding=SimpleNamespace(finger_names=("a", "b", "c")))
            other, other_state = lift.settled_scene(other_hand, cache)
            self.assertEqual(len(cache), 1)
            self.assertFalse(np.shares_memory(scene.sites["point"], other.sites["point"]))
            self.assertFalse(np.shares_memory(state["free_state"], other_state["free_state"]))
            np.testing.assert_array_equal(state["free_state"], other_state["free_state"])
            batch, metrics, qp = lift.run(scene, side_targets(scene), state)
            json.dumps((metrics, qp), allow_nan=False)
            self.assertAlmostEqual(qp["required_up_n"], 0.12 * (9.81 + 0.6))
            self.assertEqual(batch["arms"].tolist(), ["Q15"])
            self.assertEqual(float(batch["dot_object_mu"]), 1.4)
            self.assertFalse(batch["dot_present"][0, :150].any())
            self.assertTrue(batch["dot_present"][0, 150:].all())
            np.testing.assert_allclose(batch["position"][0, :151], state["free_state"][:, :3], atol=1e-7)
            np.testing.assert_allclose(batch["insert_qvel"][0, :6], state["free_state"][-1, 7:13])
            timeline, phases, _ = schedules(0.002)
            np.testing.assert_array_equal(batch["phases"][0], phases[1, :1551])
            np.testing.assert_array_equal(batch["command_z_m"][0], timeline[1, :1551, 1])
            np.testing.assert_array_equal(batch["eval_indices"][0], np.r_[375, 1350:1551])
            self.assertTrue(metrics["started"])
            self.assertTrue(metrics["strict_8"])
            self.assertTrue(metrics["top8_air_strict"])
            no_start = lift._metrics(dict(batch, lift=np.zeros(1)), scene.demo.vertices)
            self.assertEqual(no_start["status"], "no_start")
            for stage in ("reach", "hold", "strict"):
                for height in (3, 5, 8):
                    self.assertIs(no_start[f"{stage}_{height}"], False)
            self.assertFalse(no_start["top8_air"])
