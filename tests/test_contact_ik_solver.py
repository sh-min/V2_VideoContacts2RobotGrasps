"""Kinematic checks on synthetic split cubes, without HRDexDB rollouts."""

import unittest
from unittest.mock import patch

import numpy as np
import test_compare_surface as fixtures
import trimesh
from scipy.spatial.transform import Rotation

from experiments.contact_ik import solver
from video_grasps.compare import decomposition, fit
from video_grasps.compare.prepare import MODELS, ROOT
from video_grasps.compare.torque import get_hand


@unittest.skipUnless(MODELS.is_dir(), "Requires native hand models")
class TestContactIKSolver(unittest.TestCase):
    def setUp(self):
        temp = fixtures.SurfaceTests()
        temp.setUp()
        self.addCleanup(temp.doCleanups)
        self.demo = temp.box(0.06)
        self.work = temp.root

    def scene(self, n):
        binding = get_hand(n, ROOT / "runs/timestep_check/inputs")
        xml, source = fit.make_scene(self.demo, binding, self.work / f"{n}f")
        pieces = []
        for dx in (-0.015, 0.015):
            box = trimesh.creation.box(extents=(0.03, 0.06, 0.06))
            box.apply_translation((dx, 0, 0))
            pieces.append((box.vertices, box.faces))
        model = decomposition.compound_scene(xml, source, pieces)
        contacts = np.array(
            [[-0.03, 0, 0], [0.03, 0, 0], [0.03, 0.02, 0.01], [0.03, -0.02, 0.01], [0.03, -0.01, -0.01]]
        )
        points = contacts[binding.hand.entry["human_fingers"]]
        normals = np.zeros_like(points)
        normals[:, 0] = np.sign(points[:, 0])
        targets = {"point_object": points, "normal_object": normals}
        return model, binding, targets

    @unittest.skipUnless(
        (ROOT / "runs/timestep_check/inputs/native_linkage_table.npz").is_file(),
        "Requires 2F linkage calibration",
    )
    def test_consistent_closed_fit_and_open_start_all_hands(self):
        for n in range(2, 6):
            with self.subTest(fingers=n):
                model, binding, targets = self.scene(n)
                initial = fit.solve(model, self.demo, binding, targets)
                before = {k: v.copy() for k, v in {**vars(initial), **targets}.items()}
                with patch.object(solver, "_minimize", wraps=solver._minimize) as optimize:
                    result = solver.solve(model, self.demo, binding, targets, initial)
                self.assertEqual(optimize.call_count, len(solver.IK_SEED_FRACTIONS) + 1)
                for key, value in {**vars(initial), **targets}.items():
                    np.testing.assert_array_equal(value, before[key])
                self.assertIsNot(result, initial)
                geom = solver._Geometry(model, self.demo, binding)
                self.assertEqual(len(geom.parts), 2)
                for controls in [result.controls, result.opened]:
                    u = (controls - geom.lo) / geom.span
                    self.assertTrue(np.all((u >= -1e-10) & (u <= 1 + 1e-10)))
                geom.place(result.wrist, (result.controls - geom.lo) / geom.span, np.zeros(3))
                expected = np.linalg.norm(geom.tips()[0] - self.demo.world(targets["point_object"]), axis=1)
                np.testing.assert_allclose(result.error, expected, atol=1e-8)
                np.testing.assert_allclose(result.gap, geom.distances()[0], atol=1e-6)
                np.testing.assert_array_equal(result.start_wrist[:2], result.wrist[:2])
                geom.place(result.start_wrist, (result.opened - geom.lo) / geom.span, np.zeros(3))
                gap, excess, _, _ = geom.distances()
                self.assertGreater(gap.min(), 0.00015)
                self.assertLess(excess.max(), 0.0001)

    def test_native_jacobian_matches_perturbation_at_finite_rotation(self):
        model, binding, _ = self.scene(3)
        geo = solver._Geometry(model, self.demo, binding)

        def evaluate(x):
            wrist = np.eye(4)
            wrist[:3, 3] = x[:3] * solver.LENGTH
            wrist[:3, :3] = Rotation.from_rotvec(x[3:6]).as_matrix()
            geo.place(wrist, x[6:], x[3:6])
            points, axes, dp, da = geo.tips()
            return np.stack([points, axes]), np.stack([dp, da])

        x = np.r_[[0.0, 0.0, 3.0, 0.3, -0.25, 0.1], np.full(len(geo.lo), 0.55)]
        direction = np.linspace(-1.0, 1.0, len(x))
        step = 1e-6
        observed = (evaluate(x + step * direction)[0] - evaluate(x - step * direction)[0]) / (2 * step)
        np.testing.assert_allclose(evaluate(x)[1] @ direction, observed, atol=1e-8)
