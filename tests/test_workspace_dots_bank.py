"""Kinematics only. These tests use native robot assets and no recordings."""

import unittest

import numpy as np

from experiments.dot_reachability.models import CALIBRATION, URDF
from experiments.workspace_dots.bank import build_bank
from video_grasps.compare.prepare import MODELS
from video_grasps.compare.torque import get_hand
from video_grasps.stage04_approach.surface_fit import pad_frames


@unittest.skipUnless(
    MODELS.is_dir() and URDF.is_file() and (CALIBRATION / "native_linkage_table.npz").is_file(),
    "Requires the native hand assets and Robotiq linkage table",
)
class TestWorkspaceBank(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bindings = {n: get_hand(n, CALIBRATION) for n in range(2, 6)}

    def test_sample_reproducibility_and_bounds(self):
        for n, binding in self.bindings.items():
            with self.subTest(fingers=n):
                h = binding.hand
                before = h.data.qpos.copy()
                bank = build_bank(binding, 128)
                repeat = build_bank(binding, 128)
                np.testing.assert_array_equal(h.data.qpos, before)
                self.assertEqual(bank.samples, 128)
                self.assertEqual(bank.points.shape, (128, n, 3))
                self.assertEqual(bank.axes.shape, bank.points.shape)
                np.testing.assert_allclose(np.linalg.norm(bank.axes, axis=-1), 1.0, atol=1e-10)
                np.testing.assert_array_equal(bank.controls, repeat.controls)
                np.testing.assert_array_equal(bank.points, repeat.points)
                self.assertTrue(np.all(np.ptp(bank.points, axis=0).max(axis=1) > 0.01))
                lo, hi = h.control_bounds.T
                self.assertTrue(((bank.controls >= lo) & (bank.controls <= hi)).all())
                np.testing.assert_array_equal(np.sort(np.concatenate(bank.columns)), np.arange(len(lo)))
                if n == 2:
                    self.assertEqual(bank.groups, ((0, 1),))
                    np.testing.assert_allclose(bank.controls, np.linspace(lo, hi, 128))
                else:
                    self.assertEqual(bank.groups, tuple((i,) for i in range(n)))
                if n == 5:
                    np.testing.assert_array_equal(np.flatnonzero(np.ptp(bank.controls, axis=0) == 0), [0, 1])
                    np.testing.assert_allclose(bank.controls[:, :2], 0)

    def test_mixed_rows_reproduce_actual_fk(self):
        rng = np.random.default_rng(197)
        for n, binding in self.bindings.items():
            with self.subTest(fingers=n):
                bank = build_bank(binding, 256)
                for _ in range(12):
                    controls = np.full(binding.hand.model.nu, np.nan)
                    rows = np.empty(n, dtype=int)
                    for group, cols in zip(bank.groups, bank.columns, strict=True):
                        index = rng.integers(bank.samples)
                        rows[list(group)] = index
                        controls[cols] = bank.controls[index, cols]
                    points, axes = pad_frames(binding, np.eye(4), controls)
                    np.testing.assert_allclose(points, bank.points[rows, np.arange(n)], atol=1e-12)
                    np.testing.assert_allclose(axes, bank.axes[rows, np.arange(n)], atol=1e-12)
                    if n == 5:
                        # All native tendon targets survive recombination and allocation.
                        command = binding.hand.control_matrix @ binding.hand.data.qpos
                        np.testing.assert_allclose(command, controls, atol=1e-12)

    def test_rows_for_wrist_alignment_vary_across_fingers(self):
        # Repeating Halton bases across digit chains can force unrelated
        # motors into near lockstep even with independently scrambled seeds.
        bank = build_bank(self.bindings[5], 4096)
        active = bank.controls[:, np.ptp(bank.controls, axis=0) > 0]
        correlations = np.corrcoef(active.T)
        self.assertLess(np.max(abs(correlations - np.eye(len(correlations)))), 0.05)

    def test_bad_count(self):
        for count in [0, 1, 1.5]:
            with self.assertRaisesRegex(ValueError, "FK samples"):
                build_bank(self.bindings[4], count)
