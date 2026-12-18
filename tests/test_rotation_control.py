"""Test the CUDA lift using generated geometry and known contact frames only."""

import contextlib
import io
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from experiments.rotation_control import ARMS, Gains, cohort
from experiments.rotation_control import __main__ as cli
from video_grasps.gpu_lift.synthetic import cube


class Selection(unittest.TestCase):
    def test_exact_threshold_and_launch_required(self):
        row = {"status": "ok", "Q_started": True, "Q_peak_cm": 0.99999}
        self.assertTrue(cohort.selected(row))
        self.assertFalse(cohort.selected(dict(row, Q_peak_cm=1.0)))
        self.assertFalse(cohort.selected(dict(row, Q_started=False, Q_peak_cm=None)))
        self.assertFalse(cohort.selected({"status": "error"}))


@unittest.skipUnless(find_spec("warp") and find_spec("mujoco_warp"), "Requires Warp")
class GPU(unittest.TestCase):
    def setUp(self):
        import warp as wp

        wp.config.quiet = True
        if not wp.is_cuda_available():
            self.skipTest("Requires CUDA")
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(wp.ScopedDevice("cuda:0"))
        self.tmp = Path(stack.enter_context(TemporaryDirectory()))

    def cube_inputs(self, offset=0.0):
        from experiments.settle_first import isolated

        case = cube(self.tmp / "box")
        case.pose[2, 3] += 0.018
        h, w = isolated.run(case, mj.MjModel.from_xml_path(str(case.xml)))
        case.pose = isolated.poses(h[-1:])[0]
        case.targets["point_object"][:, 1] = offset
        case.report = {"weight_n": 0.12 * 9.81}
        return case, np.array([1.8, 1.3]), (h, w), 0.021

    def test_shared_launch_and_feedback_sign(self):
        from experiments.rotation_control.gpu import rollout

        b = rollout(*self.cube_inputs(0.010))
        self.assertTrue(b["lift"].all())
        self.assertEqual(b["arms"].tolist(), list(ARMS))
        self.assertFalse(b["tangent_correction_n"][:2].any())
        self.assertGreater(np.linalg.norm(b["tangent_correction_n"][2], axis=-1).max(), 0.001)
        self.assertFalse(b["desired_torque_nm"][0].any())
        self.assertGreater(np.linalg.norm(b["desired_torque_nm"][1], axis=-1).max(), 1.0e-4)
        self.assertTrue(np.array_equal(b["sample_index"], np.arange(375, 1300, 5)))
        self.assertEqual(b["insert_index"].tolist(), [150] * 3)
        self.assertTrue(np.allclose(b["setpoint_n"].sum(axis=2), 3.1, atol=1e-5))
        g = Gains()
        for w in (1, 2):
            R = b["rotation"][w, b["sample_index"]].astype(float)
            error = Rotation.from_matrix(R @ R[0].T).as_rotvec()
            omega = b["omega_world_rad_s"][w]
            acc = -(g.frequency**2) * error - 2 * g.frequency * g.damping_ratio * omega
            m = R @ b["inertia_body"] @ R.transpose(0, 2, 1)
            desired = np.einsum("tij,tj->ti", m, acc)
            bound = g.max_moment_ratio * b["weight_n"] * b["lever_scale_m"]
            desired *= np.minimum(1.0, bound / np.maximum(1.0e-12, np.linalg.norm(desired, axis=1)))[:, None]
            np.testing.assert_allclose(b["desired_torque_nm"][w], desired, atol=1e-6)
        extra = b["tangent_correction_n"][2, 1:]
        axes = b["contact_inward"][2, :-1]
        self.assertLess(np.abs(np.sum(extra * axes, axis=-1)).max(), 1.0e-5)

    def test_active_contacts_only_and_resisting_moment(self):
        import warp as wp

        from experiments.rotation_control import control

        # A known positive pitch needs more upward force on the +X side.
        for n in range(2, 6):

            def store(x, dtype=float):
                return wp.array(np.asarray(x), dtype=dtype)

            def history():
                return wp.zeros((3, 2), dtype=wp.vec3)

            xyz = np.zeros((3, 2, n, 3))
            xyz[:, :, 0, 0] = 0.05
            xyz[:, :, 1, 0] = -0.05
            axes = np.zeros_like(xyz)
            axes[:, :, :2, 2] = 1
            R = np.tile(np.eye(3), (3, 2, 1, 1))
            R[:, 1] = Rotation.from_rotvec([0, 0.1, 0]).as_matrix()
            R[2, 1] = np.eye(3)
            vel = np.zeros((3, 6))
            vel[2, 4] = 0.5
            current = np.ones((3, n))
            solution = wp.zeros((3, 2, n), dtype=wp.vec3)
            commands = wp.zeros((3, 2, n), dtype=float)
            moments = history()
            args = [
                store([2], int),
                0,
                1,
                n,
                24,
                store([1, 1, 1], int),
                2.0,
                0.05,
                0.002,
                10.0,
                0.15,
                2.5,
                0.62,
                0.05,
                wp.vec3(),
                wp.mat33(*(0.0003 * np.eye(3)).ravel()),
                store([2.0, 2.0]),
                history(),
                store(R, wp.mat33),
                store(vel),
                store(axes, wp.vec3),
                store(axes[:, :, :, 2]),
                store(xyz, wp.vec3),
                store(axes, wp.vec3),
                store(current),
                store(current),
                solution,
                commands,
                moments,
                history(),
                history(),
                history(),
            ]
            wp.launch(control.plan, dim=2, inputs=args)
            for w in (1, 2):
                forces = solution.numpy()[w, 1]
                levels = commands.numpy()[w, 1]
                self.assertLess(moments.numpy()[w, 1, 1], 0)
                self.assertLess(np.cross(xyz[w, 1], forces).sum(0)[1], 0)
                self.assertGreater(levels[0], levels[1])
                self.assertLessEqual(abs(levels - 1).max(), 0.02001)
                self.assertAlmostEqual(float(levels.sum()), n, places=5)
                self.assertFalse(forces[2:].any())
                self.assertTrue((levels[2:] == 1.0).all())

    def test_saturated_targets_and_missing_contacts(self):
        from experiments.rotation_control.gpu import rollout
        from experiments.rotation_control.report import evaluate

        case, initial, state, lever = self.cube_inputs()
        b = rollout(case, np.full(2, 2.50), state, lever)
        self.assertTrue(b["lift"].all())
        np.testing.assert_allclose(b["setpoint_n"], 2.50, rtol=0, atol=1e-5)
        # Both DOTs start above the cube and cannot meet the contact gate.
        case.targets["point_object"][:, 2] = 0.04
        b = rollout(case, initial, state, lever)
        self.assertFalse(b["lift"].any())
        for k in ("desired_torque_nm", "solution_n", "tangent_correction_n"):
            self.assertFalse(b[k].any())
        result = evaluate(b)
        for tag in ARMS:
            self.assertFalse(result[tag + "_started"])
            self.assertFalse(result[tag + "_reach_1"])
            self.assertFalse(result[tag + "_strict_8"])

    def test_five_finger_load_bounds(self):
        from experiments.rotation_control.gpu import rollout

        case, _, state, lever = self.cube_inputs()
        axes = np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, 1]], float)
        case.n = len(axes)
        case.offsets = np.zeros(case.n)
        case.targets.update(
            normal_object=axes, point_object=0.02 * axes, finger_names=np.arange(5).astype(str)
        )
        initial = np.array([2.5, 2.5, 2.1, 2.1, 0.15])
        b = rollout(case, initial, state, lever)
        self.assertTrue(b["lift"].all())
        self.assertTrue((np.linalg.norm(b["solution_n"][1:, 0], axis=-1) >= 0.14999).all())
        np.testing.assert_allclose(b["setpoint_n"].sum(axis=-1), initial.sum(), rtol=0, atol=1e-5)

    def test_cli_resume_and_artifacts(self):
        inputs = self.cube_inputs()
        job = {"case": "box/0", "fingers": 2, "old_q_peak_cm": 0.03, "hand_ok": True}
        spec = {"method": cohort.METHOD, "arms": list(ARMS), "jobs": [job]}
        root = self.tmp / "trial"
        args = ["--output", str(root)]
        with (
            patch.object(cli, "plan", return_value=spec),
            patch.object(cli, "inputs", return_value=inputs) as loader,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            cli.main([*args, "--plan"])
            self.assertFalse(root.exists())
            cli.main(args)
            cli.main([*args, "--status"])
            cli.main([*args, "--resume"])
            loader.assert_called_once()
        _, done = cli.restore(root, True)
        row = done["box/0", 2]
        for tag in ARMS:
            self.assertTrue(row[tag + "_started"])
            self.assertTrue(row[tag + "_reach_1"])
        self.assertIn("Q → S", (root / "comparison.md").read_text())
        path = root / row["work"] / "batch.npz"
        path.write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "Modified trajectory"):
            cli.restore(root, True)
