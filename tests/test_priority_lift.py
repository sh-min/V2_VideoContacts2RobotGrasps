"""Synthetic GPU checks for nested force priorities and launch replay."""

import contextlib
import io
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mujoco as mj
import numpy as np

from experiments.priority_lift import ARMS
from experiments.settle_first import isolated
from video_grasps.gpu_lift.synthetic import cube

if find_spec("warp") and find_spec("mujoco_warp"):
    import warp as wp

    from experiments.priority_lift import control as h

    @wp.kernel
    def batch_solve(
        axes: wp.array(dtype=h.Rows),
        arms: wp.array(dtype=h.Rows),
        previous: wp.array(dtype=h.Rows),
        low: wp.array(dtype=h.Digits),
        high: wp.array(dtype=h.Digits),
        budget: wp.array(dtype=float),
        up: wp.array(dtype=float),
        moment: wp.array(dtype=wp.vec3),
        out: wp.array2d(dtype=h.Record),
    ):
        i = wp.tid()
        h.solve(
            axes[i], arms[i], previous[i], low[i], high[i], budget[i], up[i], moment[i], 0.62, 5, 4, out, i
        )


def solve(axes, arms, previous, lo, hi, budget, up, moment):
    arr = [
        wp.array(x, dtype=d)
        for x, d in zip(
            (axes, arms, previous, lo, hi, budget, up, moment),
            (h.Rows, h.Rows, h.Rows, h.Digits, h.Digits, float, float, wp.vec3),
            strict=True,
        )
    ]
    out = wp.zeros((4, len(axes)), dtype=h.Record)
    wp.launch(batch_solve, len(axes), inputs=[*arr, out])
    return out.numpy()[3].astype(float)


def cases(n):
    rng = np.random.default_rng(18)
    axes = rng.normal(size=(n, 5, 3))
    axes /= np.linalg.norm(axes, axis=2, keepdims=True)
    arms = rng.normal(size=axes.shape)
    prior = rng.normal(size=axes.shape)
    names = np.arange(n)
    active = np.arange(5)[None, :] <= names[:, None] % 5
    initial = rng.uniform(0.15, 2.5, size=axes.shape[:2])
    initial[names % 9 == 1] = 2.5
    initial[names % 17 == 1] = 0.15
    low = np.where(active, np.maximum(0.15, initial - 0.1), 0)
    high = np.where(active, np.minimum(2.5, initial + 0.1), 0)
    return (
        axes,
        arms,
        prior,
        low,
        high,
        (initial * active).sum(1),
        rng.uniform(0.05, 5, size=n),
        rng.normal(size=(n, 3)),
    )


@unittest.skipUnless(find_spec("warp") and find_spec("mujoco_warp"), "Requires Warp")
class TestPriority(unittest.TestCase):
    def setUp(self):
        wp.config.quiet = True
        if not wp.is_cuda_available():
            self.skipTest("Requires CUDA")
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(wp.ScopedDevice("cuda:0"))
        self.tmp = Path(stack.enter_context(TemporaryDirectory()))

    def test_random_hierarchy(self):
        axes, arms, prior, low, high, budget, up, moment = cases(512)
        r = solve(axes, arms, prior, low, high, budget, up, moment)
        self.assertTrue((r[:, 21, :3] > 0).all())
        values = r[:, :20].reshape(len(axes), 4, 5, 4)
        f = values[:, :, :, :3]
        load = values[:, :, :, 3]
        np.testing.assert_allclose((f * axes[:, None]).sum(-1), load, atol=1e-5)
        self.assertTrue(
            (np.linalg.norm(f - load[:, :, :, None] * axes[:, None], axis=-1) <= 0.62 * load + 1e-5).all()
        )
        self.assertLess(np.abs(load.sum(2) - budget[:, None]).max(), 1e-5)
        self.assertTrue((load >= low[:, None] - 1e-5).all() and (load <= high[:, None] + 1e-5).all())
        # Independently compute both attainable Fz extremes with sorted load allocation.
        for j, sign in enumerate((-1, 1)):
            z = axes[:, :, 2]
            score = sign * z + 0.62 * np.sqrt(1 - z * z)
            idx = np.argsort(-score, axis=1)
            cap = np.take_along_axis(high - low, idx, axis=1)
            added = np.clip((budget - low.sum(1))[:, None] - cap.cumsum(1) + cap, 0, cap)
            best = (score * low).sum(1) + (added * np.take_along_axis(score, idx, axis=1)).sum(1)
            np.testing.assert_allclose(sign * best, r[:, 20, j], atol=1e-5)
        total = f.sum(2)
        goal = np.clip(up, r[:, 20, 0], r[:, 20, 1])
        self.assertLess(np.abs(total[:, :, 2] - goal[:, None]).max(), 1e-5)
        self.assertLess(np.abs(total[:, 1:] - total[:, 1:2]).max(), 1e-5)
        self.assertTrue(
            (np.linalg.norm(total[:, 1, :2], axis=1) <= np.linalg.norm(total[:, 0, :2], axis=1) + 1e-5).all()
        )
        tau = np.cross(arms[:, None], f).sum(2)
        np.testing.assert_allclose(tau[:, 2], tau[:, 3], atol=1e-5)
        loss = np.linalg.norm(tau - moment[:, None], axis=-1)
        self.assertTrue((loss[:, 2] <= loss[:, 1] + 1e-5).all())
        dist = np.linalg.norm(f - prior[:, None], axis=(2, 3))
        self.assertTrue((dist[:, 3] <= dist[:, 2] + 1e-5).all())
        self.assertGreater((dist[:, 3] < dist[:, 2] - 0.001).sum(), 0)

    def test_nearly_parallel_and_saturated(self):
        # Include nearly singular wrench maps and repeated active-face pivots.
        n = 36000
        args = cases(n)
        axes, arms = args[:2]
        i = np.arange(n)
        eps = 10.0 ** -(i % 9)
        axes *= eps[:, None, None]
        axes[:, :2, 0] += [1, -1]
        axes[:, 2:4, 1] += [1, -1]
        axes[:, 4, 2] -= 1
        axes[i % 4 == 0] *= eps[i % 4 == 0, None, None]
        axes[i % 4 == 0, :, 2] += 1
        axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
        arms[i % 3 == 0] = -axes[i % 3 == 0]
        r = solve(*args)
        self.assertTrue((r[:, 21, :3] > 0).all())
        forces = r[:, :20].reshape(n, 4, 5, 4)[..., :3]
        total = forces.sum(2)
        goal = np.clip(args[6], r[:, 20, 0], r[:, 20, 1])
        self.assertLess(np.abs(total[:, :, 2] - goal[:, None]).max(), 1e-5)
        self.assertLess(np.abs(total[:, 1:] - total[:, 1:2]).max(), 1e-5)
        torque = np.cross(arms, forces[:, 2] - forces[:, 3]).sum(1)
        self.assertLess(np.abs(torque).max(), 1e-5)

    def test_known_solution(self):
        # Two opposite side contacts. With zero lateral resultant, 0.2 Nm
        # about Y and 1 N vertical, the vertical split must be 0.4, 0.6.
        a = np.zeros((2, 5, 3))
        a[:, 0, 0] = -1
        a[:, 1, 0] = 1
        lo = np.tile([1.0, 1.0, 0.0, 0.0, 0.0], (2, 1))
        prior = np.zeros_like(a)
        r = solve(
            a,
            -a,
            prior,
            lo,
            lo,
            np.full(2, 2.0),
            np.array([1.0, 4.0]),
            np.array([[0.0, 0.2, 0.0], [0.0, 0.0, 0.0]]),
        )
        np.testing.assert_allclose(r[0, 15:17, :3], [[-1.0, 0.0, 0.4], [1.0, 0.0, 0.6]], atol=1e-5)
        np.testing.assert_allclose(r[1, 15:17, 2], 0.62, atol=1e-5)
        self.assertTrue((r[:, 21, :3] > 0).all())

    def cube_inputs(self):
        case = cube(self.tmp / "box")
        case.pose[2, 3] += 0.018
        h0, w = isolated.run(case, mj.MjModel.from_xml_path(str(case.xml)))
        case.pose = isolated.poses(h0[-1:])[0]
        case.report = {"weight_n": 0.12 * 9.81}
        return case, np.array([1.8, 1.3]), (h0, w), 0.021

    def test_seven_worlds_and_resume(self):
        from experiments.priority_lift import __main__ as cli
        from experiments.priority_lift.cohort import METHOD

        inputs = self.cube_inputs()
        root = self.tmp / "trial"
        args = ["--output", str(root)]
        job = {"case": "box/0", "fingers": 2, "old_q_peak_cm": 0.03, "hand_ok": True}
        spec = {"method": METHOD, "arms": list(ARMS), "jobs": [job]}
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
        self.assertLess(row["H4_max_fz_lock_error_n"], 1e-5)
        self.assertIn("H3 → H4", (root / "comparison.md").read_text())
        with np.load(root / row["work"] / "batch.npz") as b:
            np.testing.assert_array_equal(b["arms"], ARMS)
            self.assertFalse(b["tangent_correction_n"][:2].any())
            self.assertTrue(b["tangent_correction_n"][3:].any())
            np.testing.assert_allclose(b["solution_n"][3:, 0, :, 2].sum(-1), b["required_up_n"][0], atol=1e-5)
        (root / row["work"] / "batch.npz").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Modified trajectory"):
            cli.restore(root, True)

    def test_no_lift(self):
        from experiments.priority_lift.gpu import rollout
        from experiments.priority_lift.report import evaluate

        case, loads, state, lever = self.cube_inputs()
        case.targets["point_object"][:, 2] = 0.04
        b = rollout(case, loads, state, lever)
        self.assertFalse(b["lift"].any())
        self.assertFalse(b["stage_force_n"].any())
        result = evaluate(b)
        self.assertFalse(any(result[tag + "_strict_3"] for tag in ARMS))
