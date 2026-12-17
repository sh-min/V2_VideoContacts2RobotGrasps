"""Proposal ranking with synthetic targets and the frozen native hand assets."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.dot_reachability.models import CALIBRATION
from experiments.reachable_dots import prior
from video_grasps.compare.prepare import MODELS, ROOT
from video_grasps.compare.torque import get_hand
from video_grasps.stage04_approach.surface_fit import pad_frames


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def synthetic(n, rng):
    controls = np.arange(24)[:, None]
    positions = rng.normal(scale=0.04, size=(len(controls), n, 3))
    axes = unit(rng.normal(size=positions.shape))
    hand = SimpleNamespace(
        name="fixture",
        entry={"source": {"model_sha256": "id"}, "human_fingers": list(range(n))},
        control_bounds=np.array([[0, len(controls)]]),
        data=SimpleNamespace(qpos=np.zeros(1)),
        set_qpos=lambda q: None,
    )
    binding = SimpleNamespace(hand=hand, finger_names=list("abcde"[:n]))
    atlas = {
        "hand": hand.name,
        "finger_count": n,
        "finger_names": binding.finger_names,
        "human_fingers": hand.entry["human_fingers"],
        "model_sha256": "id",
        "atlas_tokens": prior.contact_tokens(positions, -axes),
        "atlas_controls": controls,
    }
    with (
        patch.object(prior, "load_data", return_value=atlas),
        patch.object(prior, "pad_frames", side_effect=list(zip(positions, axes))),
    ):
        return prior.Prior(binding, "synthetic"), positions, axes


class TestPrior(unittest.TestCase):
    def test_matches_exhaustive_proper_wrist_rotation(self):
        rng = np.random.default_rng(4829)
        scoring, positions, axes = synthetic(5, rng)
        p = rng.normal(scale=0.03, size=(271, 5, 3))
        normals = unit(rng.normal(size=p.shape))
        # A mirrored posture is not an exact fit. A rigidly moved one is.
        reflection = np.diag([1, 1, -1])
        p[0], normals[0] = positions[2] @ reflection, -axes[2] @ reflection
        rot = Rotation.from_rotvec([1, 0.2, -0.5]).as_matrix()
        p[-1], normals[-1] = positions[4] @ rot + 0.15, -axes[4] @ rot
        valid, cost, indices = scoring.evaluate(p, normals)
        self.assertTrue(valid.all())
        self.assertGreater(cost[0], 1e-3)
        self.assertLess(cost[-1], 1e-6)
        self.assertEqual(indices[-1], 4)
        local = prior._features(positions, -axes)
        goals = prior._features(p, normals)
        u, _, vt = np.linalg.svd(local[None].swapaxes(-1, -2) @ goals[:, None])
        u[..., -1] *= np.sign(np.linalg.det(u @ vt))[..., None]
        delta = local[None] @ (u @ vt) - goals[:, None]
        expected = np.sqrt((delta**2).sum(axis=(-1, -2)) / 10)
        np.testing.assert_array_equal(indices, expected.argmin(axis=1))
        np.testing.assert_allclose(cost, expected.min(axis=1), atol=1e-6)
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = rot, [-0.01, 0.03, 0.3]
        wrist, controls = scoring.seed(p[-1], normals[-1], indices[-1], pose)
        np.testing.assert_allclose(
            positions[4] @ wrist[:3, :3].T + wrist[:3, 3], p[-1] @ rot.T + pose[:3, 3], atol=1e-10
        )
        np.testing.assert_array_equal(controls, [4])

    def test_reject_malformed_sets(self):
        scoring, p, a = synthetic(3, np.random.default_rng(91))
        self.assertEqual(scoring.evaluate(p[:0], a[:0])[0].shape, (0,))
        with self.assertRaises(ValueError):
            scoring.evaluate(p, a * 0)
        with self.assertRaises(ValueError):
            scoring.evaluate(p[:, :-1], a[:, :-1])
        with self.assertRaises(ValueError):
            scoring.seed(p[0], a[0], -1, np.eye(4))


FROZEN = ROOT / "runs/attention_full/models"


@unittest.skipUnless(
    MODELS.is_dir()
    and (CALIBRATION / "native_linkage_table.npz").is_file()
    and all((FROZEN / f"fingerprints_{n}.npz").exists() for n in range(2, 6)),
    "Requires native hands, frozen controls and the linkage table",
)
class TestNativePrior(unittest.TestCase):
    def test_all_native_atlases(self):
        for n in range(2, 6):
            with self.subTest(n=n):
                binding = get_hand(n, CALIBRATION)
                before = binding.hand.data.qpos.copy()
                scoring = prior.Prior(binding, FROZEN / f"fingerprints_{n}.npz")
                np.testing.assert_array_equal(binding.hand.data.qpos, before)
                p, axes = map(np.asarray, zip(*(pad_frames(binding, np.eye(4), u) for u in scoring.controls)))
                valid, cost, index = scoring.evaluate(p, -axes)
                self.assertTrue(valid.all())
                self.assertLess(cost.max(), 1e-6)
                np.testing.assert_array_equal(index, np.arange(192))

    def test_full_fronts_allow_distance_slack_and_prefer_down(self):
        binding = get_hand(2, CALIBRATION)
        scoring = prior.Prior(binding, FROZEN / "fingerprints_2.npz")
        self.assertAlmostEqual(scoring.max_span, 0.09562, places=5)
        line = np.array([[1, 0, 0], [-1, 0, 0]], dtype=float)
        p = np.array([0.09, 0.10552, 0.112, 0.06])[:, None, None] * line / 2
        normals = np.tile(line, (4, 1, 1))
        normals[-1, 1] = normals[-1, 0]
        valid, _, index = scoring.evaluate(p, normals)
        np.testing.assert_array_equal(valid, [True, True, False, False])
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_rotvec([0.7, 0, 0]).as_matrix()
        wrist, _ = scoring.seed(p[0], normals[0], index[0], pose)
        self.assertAlmostEqual(np.linalg.det(wrist[:3, :3]), 1.0)
        self.assertLess(wrist[2, 2], -0.999)
        self.assertGreater(wrist[2, 3], 0)
