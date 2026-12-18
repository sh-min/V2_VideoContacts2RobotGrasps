"""Synthetic center perturbations and per-scenario force allocation checks."""

import unittest
from dataclasses import replace
from importlib.util import find_spec
from itertools import product
from unittest.mock import patch

import numpy as np

from experiments.approach_dots.physics import lift_score
from experiments.physical_shortlist import uncertainty
from video_grasps.stage03_surface_targets.dot_sets import Support


class TestCenterSensitivity(unittest.TestCase):
    def setUp(self):
        self.com = np.array([0.008, -0.003, 0.014])
        self.half = np.array([0.02, 0.03, 0.04])
        self.mesh = self.com + self.half * np.asarray(list(product((-1, 1), repeat=3)))
        self.support = Support(self.com, np.array([0.0, 1.2, 0.0]), 0.06, 0.62, 0.15, 2.5)
        self.rotation = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
        self.inputs = {"rotation": self.rotation, "gravity": 9.81}

    def test_extremes_with_axis_ties_and_degenerate_vertices(self):
        mesh = np.vstack((self.mesh[::-1], self.mesh[0]))
        for fraction in (0.0, 0.1, 1.0):
            result = uncertainty.scenarios(self.support, mesh, fraction)
            expected = [self.com]
            if fraction:
                for v in np.diag(self.half):
                    expected.extend([self.com - fraction * v, self.com + fraction * v])
            np.testing.assert_allclose(result, expected, rtol=0, atol=1e-14)
        line = self.com + np.array([[-1, -1, 0], [1, 1, 0]]) * self.half
        np.testing.assert_allclose(
            uncertainty.scenarios(self.support, line, 1), np.vstack((self.com, line)), atol=1e-14
        )

    def _compare(self, device, fingers):
        rng = np.random.default_rng(fingers)
        p = self.com + rng.normal(size=(3, fingers, 3)) * 0.02
        n = rng.normal(size=p.shape)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        centers = uncertainty.scenarios(self.support, self.mesh, 0.1)
        before = [x.copy() for x in (p, n, centers, self.support.com)]
        expected = [
            [lift_score(replace(self.support, com=c), x, y, **self.inputs) for c in centers]
            for x, y in zip(p, n, strict=True)
        ]
        # Split groups mid-candidate to exercise both axes and the final short batch.
        with patch.object(uncertainty, "_BATCH_QPS", 10):
            result = uncertainty.scores(self.support, p, n, centers, device=device, **self.inputs)
        self.assertEqual(result.dtype, np.dtype("float64"))
        self.assertEqual(result.shape, (3, 7))
        self.assertGreater(np.ptp(result, axis=1).max(), 1e-3)
        np.testing.assert_allclose(result, expected, atol=5e-5, rtol=1e-6)
        for new, old in zip((p, n, centers, self.support.com), before, strict=True):
            np.testing.assert_array_equal(new, old)

    def test_recomputes_rotated_moment_arms_and_forces(self):
        self._compare("cpu", 3)

    @unittest.skipUnless(find_spec("warp"), "Requires Warp CUDA")
    def test_cuda_matches_independent_solves(self):
        import warp as wp

        if not wp.is_cuda_available():
            self.skipTest("CUDA unavailable")
        for fingers in range(2, 6):
            with self.subTest(fingers=fingers):
                self._compare("cuda:0", fingers)

    def test_bad_hypotheses_and_empty_batch(self):
        for fraction in (-0.1, np.nan, 1.01):
            with self.assertRaises(ValueError):
                uncertainty.scenarios(self.support, self.mesh, fraction)
        with self.assertRaises(ValueError):
            uncertainty.scenarios(self.support, np.zeros((0, 3)), 0.1)
        empty = np.empty((0, 2, 3))
        for centers in (np.empty((0, 3)), np.full((1, 3), np.nan)):
            with self.assertRaises(ValueError):
                uncertainty.scores(self.support, empty, empty, centers, **self.inputs, device="cpu")
        result = uncertainty.scores(self.support, empty, empty, self.com[None], **self.inputs, device="cpu")
        self.assertEqual(result.shape, (0, 1))
