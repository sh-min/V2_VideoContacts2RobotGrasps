"""Test constrained generation on synthetic objects and the frozen hand assets."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import test_reachable_dots_scene as fixture
import trimesh

from experiments.dot_reachability.models import CALIBRATION
from experiments.dot_reachability.surface import triangles
from experiments.reachable_dots import generate, proposals, study
from experiments.reachable_dots.fit import Fitter
from video_grasps.compare import decomposition, fit
from video_grasps.compare.torque import get_hand
from video_grasps.stage04_approach.surface_fit import pad_frames

MODELS = study.ROOT / "runs/attention_full/models"


@unittest.skipUnless(
    (MODELS / "ranked.json").is_file() and (CALIBRATION / "native_linkage_table.npz").exists(),
    "Requires frozen KP and hand assets",
)
class TestGeneration(unittest.TestCase):
    def case(self):
        f = fixture.TestReachableScene()
        f.setUp()
        self.addCleanup(f.doCleanups)
        scene = f.load()
        config = {
            "reference": str(MODELS.parent),
            "object_folds": {"box": 0},
            "unranked_objects": ["box"],
            "weight": 1.0,
            "options": 6,
            "budget": 24,
            "passes": 2,
            "beam_width": 3,
            "radius_m": 0.01,
        }
        prior = study.prior_for(2, MODELS / "fingerprints_2.npz")
        return scene, prior, config

    def test_paired_checkpoint_and_resume(self):
        scene, prior, config = self.case()
        report, dots = generate.generate(scene, prior, config, branches=2, steps=24)
        self.assertEqual(report["status"], "placed")
        self.assertTrue(report["pose"]["passed"])
        self.assertEqual(report["candidates"]["kp_scored"], 24)
        self.assertEqual(report["fits"], 8)
        self.assertEqual({t["stage"] for t in report["trials"]}, {"initial", "moved"})
        self.assertLessEqual(max(report["displacement_mm"]), 10.000001)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            job = {"case": "box/0", "fingers": 2, "record": "fixture"}
            path = study.folder(root, job)
            row = study.publish(path, job, "config", report, dots)
            self.assertEqual(row, study.cached(root, job, "config"))
            with np.load(path / "after.npz") as t, np.load(path / "pose.npz") as pose:
                self.assertEqual(str(t["selection_sha256"]), study.digest(path / "selection.json"))
                self.assertEqual(str(pose["targets_sha256"]), study.digest(path / "after.npz"))
                check = Fitter(scene.model, scene.demo, scene.binding).check(
                    t["point_object"], t["normal_object"], pose["wrist"], pose["controls"]
                )
                self.assertTrue(check["passed"])
                np.testing.assert_array_equal(pose["joint_names"], scene.binding.hand.joint_names)
                np.testing.assert_allclose(pose["joint_positions"], check["joint_positions"])
                np.testing.assert_allclose(check["object_point_world_m"], pose["object_point_world_m"])
                np.testing.assert_array_equal(t["reference_pose"], scene.demo.pose)
                np.testing.assert_array_equal(t["source_frame_ids_per_finger"], [10, 10])
            (path / "pose.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed DOT checkpoint"):
                study.cached(root, job, "config")

    def test_all_rejected_before_attention(self):
        scene, prior, config = self.case()

        def reject(p, n):
            return np.zeros(len(p), bool), np.zeros(len(p)), np.zeros(len(p), int)

        with patch.object(prior, "evaluate", side_effect=reject), patch.object(proposals, "attention") as kp:
            report, dots = generate.generate(scene, prior, config, branches=2, steps=10)
        kp.assert_not_called()
        self.assertIsNone(dots)
        self.assertEqual(report["status"], "outside_hand_bounds")

    def test_failed_ik_never_emits_targets(self):
        scene, prior, config = self.case()
        original = Fitter.fit

        def force_reject(*args):
            pose = original(*args)
            return dict(pose, passed=False, score=2.0, failed=["local_gap"])

        with patch.object(Fitter, "fit", force_reject):
            report, dots = generate.generate(scene, prior, config, branches=1, steps=8)
        self.assertIsNone(dots)
        self.assertEqual(report["status"], "no_verified_pose")
        self.assertEqual(report["fits"], 4)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "trial"
            study.publish(path, {"case": "box/0", "fingers": 2}, "config", report, dots)
            self.assertEqual({p.name for p in path.iterdir()}, {"result.json", "selection.json"})

    def test_feasible_contact_surfaces_all_hands(self):
        # Place a thin rigid fixture 0.4 mm from the support plane of each native pad.
        for n in (2, 3, 4, 5):
            with self.subTest(n=n), TemporaryDirectory() as path:
                binding = get_hand(n, CALIBRATION)
                hand = binding.hand
                with np.load(MODELS / f"fingerprints_{n}.npz") as atlas:
                    controls = atlas["atlas_controls"][0]
                _, axes = pad_frames(binding, np.eye(4), controls)
                pieces, anchors = [], []
                for axis, geom in zip(axes, binding.geom_ids, strict=True):
                    vertices = triangles(hand.model, geom).reshape(-1, 3)
                    vertices = (
                        vertices @ hand.data.geom_xmat[geom].reshape(3, 3).T + hand.data.geom_xpos[geom]
                    )
                    support = vertices @ axis
                    p = vertices[support >= support.max() - 1e-8].mean(0) + axis * 0.0004
                    block = trimesh.creation.box(extents=(0.004, 0.004, 0.003))
                    block.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], axis))
                    block.apply_translation(p + axis * 0.0015)
                    pieces.append(block)
                    anchors.append(p)
                mesh = trimesh.util.concatenate(pieces)
                pose = np.eye(4)
                pose[2, 3] = 0.25
                demo = SimpleNamespace(
                    vertices=mesh.vertices,
                    faces=mesh.faces,
                    pose=pose,
                    rotation=pose[:3, :3],
                    world=lambda p, pose=pose: p + pose[:3, 3],
                )
                xml, original = fit.make_scene(demo, binding, Path(path))
                model = decomposition.compound_scene(xml, original, [(m.vertices, m.faces) for m in pieces])
                checked = Fitter(model, demo, binding).check(np.asarray(anchors), -axes, pose, controls)
                self.assertTrue(checked["passed"], checked["failed"])
                np.testing.assert_allclose(checked["local_gap_mm"], 0.4, atol=0.001)
