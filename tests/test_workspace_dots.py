"""Exercise the new initializer and matched IK on synthetic scenes only."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import test_contact_ik_solver as cube
import test_reachable_dots as synthetic
from scipy.spatial.transform import Rotation

from experiments.contact_ik.solver import _Geometry
from experiments.dot_reachability.models import CALIBRATION, URDF
from experiments.workspace_dots import ARMS, DEFAULT_SAMPLES
from experiments.workspace_dots.bank import Bank
from experiments.workspace_dots.generate import generate
from experiments.workspace_dots.study import _match
from experiments.workspace_dots.workspace import Workspace, _align, workspace_for
from video_grasps.stage04_approach.surface_fit import pad_frames


class TestDigitSearch(unittest.TestCase):
    def test_exact_pose_only_exists_after_recombination(self):
        p = np.array([[0.05, 0.0, 0.0], [0.0, 0.06, 0.0], [0.0, 0.0, 0.07]])
        a = -np.eye(3)
        points = np.repeat(p[None], 3, axis=0)
        # No whole row realizes the three targets. Each digit has a
        # different correct command, and the target wrist is not identity.
        for i in range(3):
            points[i, (i + 1) % 3] *= 1.25
            points[i, (i + 2) % 3] *= 0.75
        bank = Bank(
            points,
            np.repeat(a[None], 3, axis=0),
            np.repeat(np.arange(3)[:, None], 3, axis=1),
            ((0,), (1,), (2,)),
            tuple(np.array([i]) for i in range(3)),
        )
        rotation = Rotation.from_rotvec([0.2, -0.7, 1.3]).as_matrix()
        shift = [0.03, -0.04, 0.23]
        target, direction = p @ rotation.T + shift, a @ rotation.T
        workspace = Workspace(bank)
        seeds = workspace.candidates(target, -direction)
        k = seeds.costs.argmin()
        np.testing.assert_array_equal(seeds.controls[k], [0, 1, 2])
        np.testing.assert_allclose(seeds.rotations[k], rotation, atol=1e-10)
        np.testing.assert_allclose(seeds.translations[k], shift, atol=1e-10)
        self.assertLess(seeds.costs[k], 1e-10)
        with self.assertRaisesRegex(ValueError, "normal"):
            workspace.candidates(target, direction * 0)

    def test_mirrored_shape_does_not_allow_improper_rotation(self):
        p = np.eye(3)[None] * 0.04
        a = np.eye(3)[None]
        reflection = np.diag([-1.0, 1.0, 1.0])
        right, _, cost = _align(p, a, p[0] @ reflection, a[0] @ reflection)
        self.assertGreater(cost.sum(), 0.1)
        self.assertAlmostEqual(np.linalg.det(right[0]), 1.0)


@unittest.skipUnless(
    URDF.exists() and (CALIBRATION / "native_linkage_table.npz").exists(), "Requires native hand models"
)
class TestNativeWorkspace(unittest.TestCase):
    def test_shared_wrist_and_group_commands_reproduce_all_pads(self):
        f = cube.TestContactIKSolver()
        f.setUp()
        self.addCleanup(f.doCleanups)
        for n in range(2, 6):
            with self.subTest(fingers=n):
                model, binding, targets = f.scene(n)
                geo = _Geometry(model, f.demo, binding)
                search = workspace_for(n, binding.hand.entry["source"]["model_sha256"], DEFAULT_SAMPLES)
                points, normals = (
                    f.demo.world(targets["point_object"]),
                    targets["normal_object"] @ f.demo.rotation.T,
                )
                (wrist, ctrl), info = search.seed(geo, points, normals)
                self.assertEqual(len(info["rows"]), 1 if n == 2 else n)
                self.assertLessEqual(info["screened"], 64)
                self.assertLessEqual(info["interference_mm"]["table"], 0.1)
                self.assertAlmostEqual(np.linalg.det(wrist[:3, :3]), 1.0)
                self.assertTrue(((ctrl >= geo.lo) & (ctrl <= geo.lo + geo.span)).all())
                actual, axes = pad_frames(binding, wrist, ctrl)
                np.testing.assert_allclose(
                    np.linalg.norm(actual - points, axis=1) * 1000, info["pad_center_error_mm"], atol=1e-6
                )
                cos = (-axes * normals).sum(axis=1)
                np.testing.assert_allclose(cos, np.cos(np.deg2rad(info["angle_deg"])), atol=1e-8)
                if n > 2:
                    self.assertGreater(len(set(info["rows"])), 1)

    @unittest.skipUnless((synthetic.MODELS / "ranked.json").exists(), "Requires frozen KP models")
    def test_initial_dot_match_and_equal_first_seed_across_budgets(self):
        f = synthetic.TestGeneration()
        self.addCleanup(f.doCleanups)
        scene, prior, config = f.case()
        reports = {}
        for arm in ARMS:
            with self.subTest(arm=arm), patch.object(prior, "seed", wraps=prior.seed) as atlas:
                report, targets = generate(scene, prior, config, arm=arm)
                self.assertEqual(report["status"], "placed")
                self.assertIsNotNone(targets)
                json.dumps(report, allow_nan=False)
                reports[arm] = report
                _match(reports["C"], report)
                original = arm in "CD"
                self.assertEqual(atlas.call_count, len(report["trials"]) if original else 0)
                for trial in report["trials"]:
                    first, second = trial["starts"]
                    self.assertEqual("workspace_seed" in first, not original)
                    self.assertNotIn("workspace_seed", second)
                    for s in (first, second):
                        self.assertLessEqual(s["nfev"], 40 if arm in "CE" else 120)

        def initial(arm):
            return [
                t["starts"][0]["workspace_seed"] for t in reports[arm]["trials"] if t["stage"] == "initial"
            ]

        self.assertEqual(initial("E"), initial("F"))
