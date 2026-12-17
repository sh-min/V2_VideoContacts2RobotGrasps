"""Synthetic geometry tests of the surface/hand workspace intersection."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.dot_reachability.solver import TARGET
from experiments.surface_workspace.match import OPTIONS, match
from experiments.workspace_dots.bank import Bank
from experiments.workspace_dots.workspace import Workspace


def workspace(points, axes, joint=False):
    n = points.shape[1]
    groups = (tuple(range(n)),) if joint else tuple((i,) for i in range(n))
    cols = tuple(np.array([i]) for i in range(len(groups)))
    return Workspace(Bank(points, axes, np.zeros((len(points), len(groups))), groups, cols))


def matches(ws, points, normals, costs=None, rotations=None, translations=None):
    if costs is None:
        costs = np.zeros((ws.n, len(points)))
    if rotations is None:
        rotations = np.eye(3)[None]
    if translations is None:
        translations = np.zeros((len(rotations), 3))
    return list(match(ws, rotations, translations, points, normals, costs))


class TestSurfaceMatch(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[-0.02, 0, 0], [0.02, 0, 0]])
        self.a = np.array([[1.0, 0, 0], [-1.0, 0, 0]])

    def test_cartesian_and_normal_limits_apply_to_the_same_sample(self):
        # Row 0 is correctly placed but reversed, row 1 faces correctly but
        # is too far, row 2 meets both thresholds exactly.
        xyz = np.repeat(self.p[None], 3, axis=0)
        xyz[1, :, 1] += TARGET + 1e-5
        xyz[2, :, 1] += TARGET
        axes = np.repeat(self.a[None], 3, axis=0)
        axes[0] *= -1
        axes[2] = self.a @ Rotation.from_euler("z", 60, degrees=True).as_matrix()
        self.assertEqual(matches(workspace(xyz[:2], axes[:2]), self.p, -self.a), [])
        [(w, options)] = matches(workspace(xyz, axes), self.p, -self.a)
        self.assertEqual(w, 0)
        for digit, [(score, ids, row)] in enumerate(options):
            self.assertAlmostEqual(score, 0.5)
            self.assertEqual((ids, row), ((digit,), 2))
        axes[2] = self.a @ Rotation.from_euler("z", 60.01, degrees=True).as_matrix()
        self.assertEqual(matches(workspace(xyz, axes), self.p, -self.a), [])

    def test_one_common_wrist_but_independent_digits_can_choose_different_rows(self):
        xyz = np.repeat(self.p[None], 2, axis=0)
        xyz[0, 0, 2] += 0.03
        xyz[1, 1, 2] -= 0.03
        axes = np.repeat(self.a[None], 2, axis=0)
        r = Rotation.from_rotvec([0.3, 0.7, -0.1]).as_matrix()
        t = np.array([0.4, -0.11, 0.3])
        p, n = self.p @ r.T + t, -self.a @ r.T
        shifts = t + np.array([0.0, 0.03, -0.03])[:, None] * r[:, 2]
        rotations = np.repeat(r[None], 3, axis=0)
        ws = workspace(xyz, axes)
        [(w, groups)] = matches(ws, p, n, rotations=rotations, translations=shifts)
        self.assertEqual(w, 0)
        self.assertEqual([choices[0][2] for choices in groups], [1, 0])
        self.assertEqual(matches(ws, p, n, rotations=rotations[1:], translations=shifts[1:]), [])
        self.assertEqual(
            matches(workspace(xyz, axes, joint=True), p, n, rotations=r[None], translations=t[None]), []
        )

    def test_linkage_recovers_only_compatible_row_and_prioritizes_observations(self):
        xyz = np.repeat(self.p[None], 3, axis=0)
        xyz[0, 0, 2] += 0.02
        xyz[1, 1, 2] += 0.02
        xyz[2, :, 2] += 0.003
        axes = np.repeat(self.a[None], 3, axis=0)
        p = np.vstack([self.p, self.p + [0.0, 0.002, 0.0]])
        costs = np.array([[1.0, 2.0, 0.02, 2.0], [2.0, 1.0, 2.0, 0.03]])
        [(_, [choices])] = matches(workspace(xyz, axes, joint=True), p, np.tile(-self.a, (2, 1)), costs)
        self.assertEqual(choices[0][1], (2, 3))
        self.assertEqual({row for _, _, row in choices}, {2})
        self.assertEqual(len(choices), 4)

    def test_caps_unique_options_after_filtering(self):
        xyz = np.repeat(self.p[None], 3, axis=0)
        axes = np.repeat(self.a[None], 3, axis=0)
        p = np.concatenate([self.p + [0.0, y, 0.0] for y in np.linspace(-0.007, 0.007, 15)])
        normals = np.tile(-self.a, (15, 1))
        ws = workspace(xyz, axes)
        [(_, groups)] = matches(ws, p, normals)
        self.assertEqual(matches(ws, p[:0], normals[:0]), [])
        for choices in groups:
            self.assertEqual(len(choices), OPTIONS)
            self.assertEqual(len({site for _, site, _ in choices}), OPTIONS)
            self.assertEqual(choices, sorted(choices))
            self.assertEqual({row for _, _, row in choices}, {0})
