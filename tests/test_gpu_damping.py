"""Post-launch normal damping on synthetic free bodies and GPU probe states."""

import unittest
from importlib.util import find_spec

import mujoco
import numpy as np

from video_grasps.gpu_lift import __main__ as cli
from video_grasps.gpu_lift.damping import DampingStudy
from video_grasps.gpu_lift.heights import measure
from video_grasps.stage05_lift.normal_lift import NORMAL_DAMPING, damping_velocity


class DampingTests(unittest.TestCase):
    def test_body_anchor_speed_matches_mujoco_for_offset_com(self):
        model = mujoco.MjModel.from_xml_string("""
            <mujoco><worldbody><body pos=".1 .2 .3" quat=".5 .5 .5 .5">
            <freejoint/><geom type="box" pos="0 .032 0" size=".01 .02 .03"/>
            </body></worldbody></mujoco>""")
        d = mujoco.MjData(model)
        d.qvel[:] = [.08, -.15, .1, .25, -.7, .32]
        mujoco.mj_forward(model, d)
        points = np.array([[.01, .04, -.02], [-.01, .02, .03]])
        rotation = d.xmat[1].reshape(3, 3)
        velocities = []
        for point in points:
            jac = np.empty((3, model.nv))
            mujoco.mj_jac(model, d, jac, None, d.xpos[1] + rotation @ point, 1)
            velocities.append(jac @ d.qvel)
        moving = np.array(velocities)
        zeros = np.zeros_like(moving)
        relative = damping_velocity("object", moving, zeros, d.qvel, rotation, points)
        np.testing.assert_allclose(relative, 0, atol=1e-12)

    def test_lift_damps_velocity_error_and_restores_hold(self):
        goal = np.array([[0., 0., .1]])
        extra = (np.zeros(6), np.eye(3), np.zeros_like(goal))
        np.testing.assert_array_equal(damping_velocity("lift", goal, goal, *extra), 0)
        np.testing.assert_array_equal(damping_velocity("lift", goal, goal * 0, *extra), goal)
        np.testing.assert_array_equal(damping_velocity("off", goal, goal * 0, *extra), 0)
        np.testing.assert_array_equal(damping_velocity("absolute", goal, goal, *extra), goal)
        with self.assertRaises(ValueError):
            damping_velocity("bad", goal, goal, *extra)

    def test_output_isolated_and_g_runs_first(self):
        flags = ["frozen", "--hybrid", "--no-settle", "--hrdex-mass", "--force-qp"]
        e = cli.arguments(flags + ["--preload"])
        full = cli.arguments(flags + ["--damping"])
        g = cli.arguments(flags + ["--damping", "--arms", "G"])
        self.assertEqual(full.arms, ["G", "F", "H"])
        self.assertEqual(full.preload_baseline, e.output)
        self.assertEqual(len({e.output, full.output, g.output}), 3)

    def test_report_pairs_lift_starts_and_keeps_errors_in_total(self):
        study = DampingStudy.__new__(DampingStudy)
        study.run_arms = ("G",)
        study.pairs = [("box/0", i) for i in range(2, 6)]
        study.masses = {"box": .12}
        study.metadata = {"original_count": 4}
        study.settings = {"preload_n": 1.}
        drop = dict(lift_started=True, height_status="below_3", dot_gpu=False, peak_cm=1., table_return=True)
        good = dict(lift_started=True, height_status="strict_8", dot_gpu=True)
        missed = dict(lift_started=False, height_status="no_start", dot_gpu=False)
        error = dict(dot_error="bad state", height_status="error")
        study.data = {
            "E": dict(zip(study.pairs, [drop, missed, good, error])),
            "G": dict(zip(study.pairs, [good, good, missed, good])),
        }
        text = study.report()
        self.assertIn("| G | 3/4 | 1 | 1 | 1 | 0/1 (0.0%) | 1/1 (100.0%) |", text)
        self.assertIn("| 단거리 낙하 | G | DOT | 1/1 (100.0%) | 1/1 | — | 1/1 (100.0%) |", text)

    def test_height_milestones_and_full_contact_window(self):
        data = dict(
            lift=np.array([0, 1]), phases=np.array(["squeeze", "lift"] + ["hold"] * 6 + ["unused"]),
            time_s=np.arange(9) / 10, conditions=np.tile([0., 1., 0.], (2, 9, 1)),
            bottom=np.zeros((2, 9)), matched=np.ones((2, 9, 2)),
        )
        self.assertEqual(measure(data, 0, 1)["status"], "no_start")
        for target, expected in [(.02999, "below_3"), (.03, "strict_3"), (.05, "strict_5"), (.08, "strict_8")]:
            data["bottom"][1, 1:8] = target
            self.assertEqual(measure(data, 1, 1)["status"], expected)
        data["bottom"][1, 3] = .04
        result = measure(data, 1, 1)
        self.assertTrue(result["reach_8"] and result["strict_3"])
        self.assertFalse(result["hold_5"])
        data["matched"][1, 5, 1] = 0
        self.assertEqual(measure(data, 1, 1)["status"], "failed_hold_or_contact")

    @unittest.skipUnless(find_spec("warp"), "Optional Warp environment")
    def test_warp_normal_and_tangent_control_in_mixed_launch_batch(self):
        import warp as wp
        from video_grasps.gpu_lift.kernels import servo

        if not wp.is_cuda_available():
            self.skipTest("CUDA not available")
        rot = np.roll(np.eye(3), 1, axis=0)
        axes = np.array([[.6, 0., .8], [0., .8, -.6]])
        anchors = np.array([[0., .02, .03], [.01, -.02, .01]])
        probes = np.array([[0., 0., .1], [.03, .02, .09]])
        qvel = np.array([.04, .01, .08, .2, -.3, .6])
        with wp.ScopedDevice("cuda:0"):
            def worlds(x, dtype):
                return wp.array(np.stack([x, x]), dtype=dtype)

            for name, code in NORMAL_DAMPING.items():
                ctrl = wp.zeros((2, 6), dtype=float)
                wp.launch(servo, dim=(2, 2), inputs=[
                    wp.array([1], dtype=int), wp.array([[1., 0., 0.], [1., 0., .1]], dtype=wp.vec3),
                    wp.array([0, 1], dtype=int), wp.zeros(2, dtype=int), 0,
                    wp.ones((2, 2), dtype=float), wp.zeros((2, 2), dtype=wp.vec3),
                    worlds(-axes @ rot, wp.vec3), worlds(anchors, wp.vec3), code, 0, 7, 6,
                    900., 8., 5., wp.vec3(), worlds(rot[None], wp.mat33),
                    wp.zeros((2, 13), dtype=float), worlds(np.r_[qvel, probes.ravel()], float),
                    worlds(axes[None], wp.vec3), ctrl,
                ])
                for w, actual in enumerate(ctrl.numpy()):
                    goal = np.array([0., 0., .1 * w])
                    tangent = 8 * (goal - probes)
                    tangent -= (tangent * axes).sum(1)[:, None] * axes
                    relative = damping_velocity(name if w else "absolute", probes, goal, qvel, rot, anchors)
                    expected = tangent + (1. - 8 * (relative * axes).sum(1))[:, None] * axes
                    np.testing.assert_allclose(actual.reshape(2, 3), expected, atol=2e-6, err_msg=name)
