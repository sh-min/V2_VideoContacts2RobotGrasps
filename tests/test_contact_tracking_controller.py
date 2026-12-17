"""K control invariants on synthetic hands and moving target points."""

import unittest
from types import SimpleNamespace

import numpy as np
import test_contact_ik_solver as fixtures
from scipy.spatial.transform import Rotation

from experiments.contact_ik.solver import _Geometry
from experiments.contact_tracking.controller import (
    Settings,
    TrackingController,
    _tip_feedback,
    _wrist_step,
)
from video_grasps.compare.prepare import MODELS, ROOT
from video_grasps.compare.torque import MotorController
from video_grasps.stage06_robot_hand.dot_recording import DotForceRecording


class TestTrackingControl(unittest.TestCase):
    def test_force_softens_with_load_and_respects_individual_cap(self):
        s = Settings()
        loads = np.array([0, s.load_scale_n, 20 * s.load_scale_n, 0.0])
        error = np.array([[3, 4, 0]] * 3 + [[0, 0, -0.001]])
        v = np.zeros_like(error)
        v[-1, 2] = 0.02
        force, weight = _tip_feedback(s, error, v, loads, 1.0)
        np.testing.assert_allclose(weight, [1.0, 0.5, 1 / 401, 1.0])
        np.testing.assert_allclose(force[:3], weight[:3, None] * [0.6, 0.8, 0.0])
        np.testing.assert_allclose(force[-1], [0, 0, -0.08])
        np.testing.assert_array_equal(_tip_feedback(s, error, v, loads, 0.0)[0], 0.0)

    def test_wrist_caps_speed_total_and_rotates_around_dot_center(self):
        s, dt = Settings(), 0.002
        dx, dr = np.zeros(3), np.zeros(3)
        arm = np.array([0.10, 0, 0])
        for i in range(2):
            shift = np.array([0, 0, 0.01 if not i else 0.5])
            turn = np.array([0, 0, 0.1 if not i else 0.9])
            for _ in range(650):
                x, r = _wrist_step(s, dt, 1, shift, turn, arm, dx, dr)
                self.assertLessEqual(np.linalg.norm(x - dx), s.wrist_speed_m_s * dt + 1e-12)
                self.assertLessEqual(np.linalg.norm(r - dr), s.wrist_rate_rad_s * dt + 1e-12)
                self.assertLessEqual(np.linalg.norm(x), s.wrist_limit_m + 1e-12)
                self.assertLessEqual(np.linalg.norm(r), s.wrist_angle_rad + 1e-12)
                dx, dr = x, r
            if not i:
                np.testing.assert_allclose(dx + arm, shift + Rotation.from_rotvec(turn).apply(arm), atol=1e-8)
            else:
                self.assertAlmostEqual(np.linalg.norm(dx), s.wrist_limit_m)
                self.assertAlmostEqual(np.linalg.norm(dr), s.wrist_angle_rad)
        frozen = _wrist_step(s, dt, 0, -shift, -turn, arm, dx, dr)
        np.testing.assert_array_equal(frozen, (dx, dr))

    @unittest.skipUnless(
        MODELS.is_dir() and (ROOT / "runs/timestep_check/inputs/native_linkage_table.npz").is_file(),
        "Requires native hand models and linkage calibration",
    )
    def test_all_hands_same_projection_and_integral_before_and_after_clipping(self):
        fixture = fixtures.TestContactIKSolver()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        for n in range(2, 6):
            with self.subTest(fingers=n):
                model, binding, targets = fixture.scene(n)
                targets["reference_pose"] = fixture.demo.pose
                geo = _Geometry(model, fixture.demo, binding)
                wrist = np.eye(4)
                wrist[2, 3] = 0.35
                geo.place(wrist, np.full(len(geo.lo), 0.5), np.zeros(3))
                phases = np.array(["settle", "approach", "squeeze", "lift", "hold"])
                record = DotForceRecording(
                    np.arange(5) * 0.002, phases, np.zeros((5, n, 3)), np.zeros(5), "from_approach"
                )
                common = model, binding, record, np.zeros((5, 3)), np.zeros((1, 3))
                j = MotorController(*common, mode="impedance", alpha=0.25)
                k = TrackingController(*common, targets=targets, fit=SimpleNamespace(wrist=wrist))
                points = geo.tips()[0]
                active = np.arange(n) % 2 == 0
                direction = np.random.default_rng(n).normal(size=(n, 3))
                direction /= np.linalg.norm(direction, axis=1, keepdims=True)
                rotation = Rotation.from_rotvec([0.1, 0.2, -0.3]).as_matrix()
                for scale, extra in [(0.2, 0), (0.2, 0.3), (4.0, 1.0)]:
                    j.feedback = k.feedback = (
                        scale * direction,
                        np.zeros_like(direction),
                        points,
                        active,
                        rotation,
                    )
                    k.correction = extra * direction
                    original = j.contact_effort(model, geo.d)
                    revised = k.contact_effort(model, geo.d)
                    np.testing.assert_array_equal(j.integral, k.integral)
                    if extra == 0.3:
                        self.assertGreater(np.linalg.norm(original - revised), 1e-8)
                    else:
                        np.testing.assert_allclose(original, revised, atol=1e-12)
