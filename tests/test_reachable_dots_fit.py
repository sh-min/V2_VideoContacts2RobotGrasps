"""Static synthetic checks for the reach-constrained generator."""

import json
import unittest

import numpy as np
import test_contact_ik_solver as fixtures
from scipy.spatial.transform import Rotation

from experiments.dot_reachability import solver as fixed_dot
from experiments.dot_reachability.models import CALIBRATION, URDF
from experiments.dot_reachability.solver import ANGLE, GAP, TARGET, starts
from experiments.reachable_dots.fit import Fitter, _patch


class TestObjectPatch(unittest.TestCase):
    def test_occluded_seam_uses_outermost_face(self):
        axis = np.vstack([np.eye(3), -np.eye(3)])

        def box(lower, upper):
            lo, hi = np.array([-0.02, -0.02, lower]), np.array([0.02, 0.02, upper])
            return lo, hi, axis, np.r_[hi, -lo]

        parts = [box(-0.02, 0.0), box(-0.003, 0.002)]
        for hulls in (parts, parts[::-1]):
            p, outward, valid = _patch(hulls, np.zeros(3), np.array([0.0, 0.0, 1.0]))
            self.assertTrue(valid.all())
            np.testing.assert_allclose(p[:, 2], 0.002)
            np.testing.assert_allclose(outward[:, 2], 1.0)
            self.assertLessEqual(np.linalg.norm(p, axis=1).max(), TARGET)

    def test_cutout_can_reach_adjacent_surface_without_fabricating_center(self):
        lo, hi = np.array([0.002, -0.02, -0.02]), np.array([0.02, 0.02, 0.0])
        axes = np.vstack([np.eye(3), -np.eye(3)])
        p, _, valid = _patch([(lo, hi, axes, np.r_[hi, -lo])], np.zeros(3), np.array([0.0, 0.0, 1.0]))
        self.assertFalse(valid[0])
        self.assertTrue(valid.any())
        self.assertTrue((p[valid, 0] >= 0.002).all())


@unittest.skipUnless(
    URDF.exists() and (CALIBRATION / "native_linkage_table.npz").exists(),
    "Needs native hand models and linkage calibration",
)
class TestStaticFit(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.TestContactIKSolver()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def scene(self, n):
        model, binding, t = self.fixture.scene(n)
        fitter = Fitter(model, self.fixture.demo, binding)
        p, axes = t["point_object"], t["normal_object"]
        geo = fitter.geo
        wrist, frac = next(starts(geo, self.fixture.demo.world(p)))
        return fitter, p, axes, (wrist, geo.lo + frac * geo.span)

    def test_fit_and_recheck_same_shared_witness(self):
        for n in (2, 3, 4, 5):
            with self.subTest(n=n):
                fitter, points, axes, start = self.scene(n)
                saved = [v.copy() for v in (points, axes, *start)]
                result = fitter.fit(points, axes, start, 24)
                json.dumps(result, allow_nan=False)
                for old, now in zip(saved, (points, axes, *start)):
                    np.testing.assert_array_equal(old, now)
                pose = result["wrist"], result["controls"]
                recheck = fitter.check(points, axes, *pose)
                self.assertEqual(result["failed"], recheck["failed"])
                self.assertAlmostEqual(result["score"], recheck["score"])
                for field in ("pad_point_world_m", "object_point_world_m", "angle_deg"):
                    np.testing.assert_allclose(result[field], recheck[field])
                if n == 2:
                    self.assertTrue(result["passed"])
                    self.assertTrue(all(result["surface_valid"]))
                    anchors = self.fixture.demo.world(points)
                    pad = np.array(result["pad_point_world_m"])
                    obj = np.array(result["object_point_world_m"])
                    self.assertLessEqual(np.linalg.norm(obj - anchors, axis=1).max(), TARGET)
                    self.assertLessEqual(np.linalg.norm(pad - anchors, axis=1).max(), TARGET)
                    self.assertLessEqual(np.linalg.norm(pad - obj, axis=1).max(), GAP)
                    self.assertLessEqual(result["max_angle_deg"], ANGLE)
                    self.assertLessEqual(result["max_abs_gap_mm"], GAP * 1000)

    def test_contact_elsewhere_on_the_same_patch_is_retained(self):
        # The front of this slightly rotated gripper contacts the cube near
        # the side of each pad, not at the pad point closest to each DOT.
        fitter, p, axes, _ = self.scene(2)
        p[:, 1] = [-0.004, 0.004]
        wrist = np.diag([-1.0, 1.0, -1.0, 1.0])
        wrist[2, 3] = 0.18
        wrist[:3, :3] = Rotation.from_euler("z", 8, degrees=True).as_matrix() @ wrist[:3, :3]
        controls = np.array([69.0])
        demo, geo = self.fixture.demo, fitter.geo
        old = fixed_dot.diagnose(
            geo,
            fixed_dot.front_surfaces(geo),
            fixed_dot.object_surface(geo),
            demo.world(p),
            axes @ demo.rotation.T,
            fitter.joints,
            wrist,
            controls,
        )
        self.assertEqual(old["failed"], ["local_gap"])
        new = fitter.check(p, axes, wrist, controls)
        self.assertTrue(new["passed"])
        self.assertLessEqual(new["max_local_gap_mm"], 1000 * GAP)
        self.assertLessEqual(new["max_pad_mm"], 1000 * TARGET)

    def test_wrong_dot_and_invalid_start_never_pass(self):
        fitter, p, axes, start = self.scene(2)
        fitted = fitter.fit(p, axes, start, 24)
        pose = fitted["wrist"], fitted["controls"]
        shifted = p.copy()
        shifted[0] += axes[0] * 0.025
        wrong = fitter.check(shifted, axes, *pose)
        self.assertFalse(wrong["passed"])
        self.assertIn("surface_missing", wrong["failed"])
        self.assertIn("target", wrong["failed"])
        inverted = fitter.check(p, -axes, *pose)
        self.assertFalse(inverted["passed"])
        self.assertIn("normal", inverted["failed"])
        with self.assertRaises(ValueError):
            fitter.check(p, axes, pose[0], [1e5])
        with self.assertRaises(ValueError):
            fitter.fit(p, axes, start, 0)
