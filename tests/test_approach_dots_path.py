"""Synthetic obstacles and native coupled hands. No recordings or dynamic replay."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import test_projected_dots_fit as cube
import test_reachable_dots as synthetic
import trimesh

from experiments.approach_dots import path
from experiments.dot_reachability.models import CALIBRATION
from experiments.dot_reachability.surface import triangles
from experiments.projected_dots.fit import ProjectedFitter
from video_grasps.compare import decomposition, fit
from video_grasps.compare.torque import get_hand
from video_grasps.stage04_approach.surface_fit import pad_frames


class TestContacts(unittest.TestCase):
    def test_native_contact_and_joint_checks(self):
        geo = SimpleNamespace(
            d=SimpleNamespace(qpos=np.zeros(2)), robot={1, 2, 3}, pads={1: 0}, part_set={4, 5}
        )
        fitter = SimpleNamespace(geo=geo, joints=[0, 1])
        with patch.object(path, "limits", return_value=(0.0, True)) as limits:
            for pair, depth, approaching, expected in [
                ((4, 2), 0.0, True, "nonpad"),
                ((3, 5), 1e-6, False, "nonpad"),
                ((2, 1), 0.0002, False, "self_collision"),
                ((0, 1), 0.0002, True, "table"),
                ((1, 5), 0.0001, True, "approach_clearance"),
                ((1, 5), 0.0001, False, None),
                ((4, 1), 0.0011, False, "penetration"),
                ((4, 0), 0.01, False, None),
            ]:
                with self.subTest(pair=pair, depth=depth, approaching=approaching):
                    geo.d.contact = [SimpleNamespace(geom=pair, dist=-depth)]
                    self.assertEqual(path._violation(fitter, np.array([0.002]), approaching), expected)
            limits.return_value = (0.0, False)
            self.assertEqual(path._violation(fitter, np.zeros(1), False), "coupling")
            limits.return_value = (1.0, True)
            self.assertEqual(path._violation(fitter, np.zeros(1), False), "joint")


@unittest.skipUnless((CALIBRATION / "native_linkage_table.npz").exists(), "Requires native hand assets")
class TestApproach(unittest.TestCase):
    def box(self):
        fixture = cube.TestProjectedFit()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fitter, p, n = fixture.scene(2)
        wrist = np.diag([-1.0, 1.0, -1.0, 1.0])
        wrist[2, 3] = 0.18
        pose = fitter.project(p, n, (wrist, np.array([100.0])), 25)
        self.assertTrue(pose["passed"])
        return fitter, p, n, pose

    def test_retracted_then_native_linkage_closure(self):
        fitter, p, n, pose = self.box()
        report, motion = path.plan_path(fitter, p, n, pose)
        json.dumps(report, allow_nan=False)
        self.assertTrue(report["passed"], report)
        self.assertEqual(report["tested"], report["rejected"] + 1)
        wrist, controls, q = (motion[k] for k in ("wrist", "controls", "joint_positions"))
        # The gripper has multiple joints driven by one calibrated actuator.
        self.assertEqual(controls.shape, (report["samples"], 1))
        self.assertGreater(q.shape[1], 1)
        np.testing.assert_allclose(q, [fitter.geo.hand.controls_to_qpos(c) for c in controls])
        np.testing.assert_allclose(wrist[-1], pose["wrist"])
        np.testing.assert_allclose(controls[-1], pose["controls"])
        np.testing.assert_allclose(q[-1], pose["joint_positions"])
        np.testing.assert_array_equal(motion["reference_pose"], fitter.demo.pose)
        self.assertAlmostEqual(np.linalg.norm(wrist[0, :3, 3] - wrist[-1, :3, 3]), path.RETRACT_M)
        self.assertLessEqual(
            np.linalg.norm(np.diff(wrist[:, :3, 3], axis=0), axis=1).max(), path.STEP_M + 1e-12
        )
        self.assertLessEqual(abs(np.diff(q, axis=0)).max(), path.STEP_RAD)
        approach = motion["phase"] == "approach"
        self.assertTrue(approach[0] and not approach[-1])
        np.testing.assert_allclose(controls[approach] - controls[0], 0)
        np.testing.assert_allclose(wrist[~approach] - wrist[-1], 0)
        self.assertGreater(controls[-1, 0], controls[0, 0])
        self.assertGreaterEqual(motion["gap_m"][approach].min(), path.OPEN_MIN_M)
        self.assertGreaterEqual(motion["gap_m"].min(), -path.GAP)

    def test_rotated_translated_reference_and_adaptive_closure(self):
        fitter, p, n, pose = self.box()
        transform = np.array([[0, -1, 0, 0.08], [1, 0, 0, -0.03], [0, 0, 1, 0.005], [0, 0, 0, 1]])
        demo = fitter.demo
        demo.pose[:] = transform @ demo.pose
        rotated = ProjectedFitter(fitter.geo.m, demo, fitter.geo.binding)
        wrist = transform @ pose["wrist"]
        moved = rotated.check(p, n, wrist, pose["controls"])
        self.assertTrue(moved["passed"])
        with patch.object(path, "STEP_RAD", 0.002):
            report, motion = path.plan_path(rotated, p, n, moved)
            self.assertTrue(report["passed"], report)
            self.assertGreater(np.count_nonzero(motion["phase"] == "close"), 16)
            self.assertLessEqual(abs(np.diff(motion["joint_positions"], axis=0)).max(), path.STEP_RAD)
        np.testing.assert_array_equal(motion["reference_pose"], demo.pose)
        np.testing.assert_allclose(motion["wrist"][:, :3, :3] - wrist[:3, :3], 0)
        np.testing.assert_allclose(motion["wrist"][-1], wrist)

    def test_closed_pose_alone_cannot_prove_reachability(self):
        fitter, p, n, pose = self.box()
        with patch.object(path, "_opening", side_effect=lambda g, w, u, gap: u):
            report, motion = path.plan_path(fitter, p, n, pose)
        self.assertIsNone(motion)
        self.assertFalse(report["passed"])
        self.assertGreater(report["rejected"], 0)
        self.assertEqual(report["tested"], report["rejected"])
        with self.assertRaisesRegex(ValueError, "does not reproduce"):
            path.plan_path(fitter, p, n, dict(pose, joint_positions=np.array(pose["joint_positions"]) + 0.1))

    def test_blocked_midpoint_rejects_even_with_clear_endpoints(self):
        fitter, p, n, pose = self.box()
        check = path._violation
        origin = np.asarray(pose["wrist"])[:3, 3]
        root = fitter.geo.m.body("robot_root").id

        def obstacle(fitter, gap, approaching):
            distance = np.linalg.norm(fitter.geo.d.xpos[root] - origin)
            if approaching and 0.0195 < distance < 0.0205:
                return "nonpad"
            return check(fitter, gap, approaching)

        with patch.object(path, "_violation", side_effect=obstacle):
            report, motion = path.plan_path(fitter, p, n, pose)
        self.assertIsNone(motion)
        self.assertEqual(report["failed"], ["nonpad"])
        self.assertEqual(report["tested"], report["rejected"])
        np.testing.assert_allclose(fitter.geo.d.qpos[fitter.geo.qadr], pose["joint_positions"])

    @unittest.skipUnless((synthetic.MODELS / "ranked.json").is_file(), "Requires native motor atlas")
    def test_native_finger_groups_on_thin_contact_surfaces(self):
        # Small contact blocks 0.4 mm from each pad. All endpoints fit; some
        # reachable endpoints still lead to a blocked path on these fixtures.
        for count in (3, 4, 5):
            with self.subTest(fingers=count), TemporaryDirectory() as tmp:
                binding = get_hand(count, CALIBRATION)
                hand = binding.hand
                with np.load(synthetic.MODELS / f"fingerprints_{count}.npz") as atlas:
                    controls = atlas["atlas_controls"][0]
                _, axes = pad_frames(binding, np.eye(4), controls)
                blocks, anchors = [], []
                for axis, gid in zip(axes, binding.geom_ids, strict=True):
                    vertices = triangles(hand.model, gid).reshape(-1, 3)
                    vertices = vertices @ hand.data.geom_xmat[gid].reshape(3, 3).T + hand.data.geom_xpos[gid]
                    projection = vertices @ axis
                    anchor = vertices[projection >= projection.max() - 1e-8].mean(0) + 0.0004 * axis
                    block = trimesh.creation.box(extents=(0.004, 0.004, 0.003))
                    block.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], axis))
                    block.apply_translation(anchor + axis * 0.0015)
                    blocks.append(block)
                    anchors.append(anchor)
                mesh = trimesh.util.concatenate(blocks)
                wrist = np.eye(4)
                wrist[2, 3] = 0.25
                demo = SimpleNamespace(
                    vertices=mesh.vertices,
                    faces=mesh.faces,
                    pose=wrist,
                    rotation=wrist[:3, :3],
                    world=lambda p, frame=wrist: p + frame[:3, 3],
                )
                xml, original = fit.make_scene(demo, binding, Path(tmp))
                model = decomposition.compound_scene(xml, original, [(m.vertices, m.faces) for m in blocks])
                fitter = ProjectedFitter(model, demo, binding)
                points = np.asarray(anchors)
                pose = fitter.check(points, -axes, wrist, controls)
                self.assertTrue(pose["passed"], pose["failed"])
                report, motion = path.plan_path(fitter, points, -axes, pose)
                self.assertEqual(report["passed"], count == 3, report)
                self.assertEqual(report["tested"], report["rejected"] + int(report["passed"]))
                if motion is None:
                    self.assertIn("approach_clearance", report["failed"])
                else:
                    np.testing.assert_array_equal(motion["finger_names"], binding.finger_names)
                    np.testing.assert_allclose(motion["joint_positions"][-1], pose["joint_positions"])
                    self.assertEqual(report["reasons"]["up"], "approach_clearance")
