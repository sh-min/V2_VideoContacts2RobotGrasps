"""Synthetic checks for approach-DOT search, reach filtering and the Q planner."""

import json
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
import test_reachable_dots as synthetic

from experiments.approach_dots import ARMS, physics, search
from experiments.dot_reachability.models import CALIBRATION
from experiments.projected_dots.fit import ProjectedFitter
from experiments.surface_workspace import search as baseline
from experiments.surface_workspace.seeds import SurfaceSeeds
from video_grasps.stage03_surface_targets.dot_sets import Support


class TestLiftScore(unittest.TestCase):
    def setUp(self):
        self.com = np.array([0.01, 0.03, -0.04])
        self.p = np.array([[-0.02, 0.05, 0.0], [0.02, 0.05, 0.0]])
        self.n = np.array([[-1.0, 0, 0], [1.0, 0, 0]])
        self.support = Support(self.com, np.array([0, 0, 1.2]), 0.06, 0.62, 0.15, 2.5)
        self.rotation = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])

    def test_horizontal_correction_rotates_back_to_the_object_frame(self):
        p, n, s, rot = self.p, self.n, self.support, self.rotation
        d = physics.lift_details(s, p + self.com, n)
        self.assertTrue(0 < d["up_ratio"] < 1)
        self.assertAlmostEqual(d["torque_mm"], 50 * d["up_ratio"])
        rotated = Support(self.com, s.weight_up @ rot, s.length_m, s.mu, s.min_normal_n, s.limit_n)
        args = rotated, p @ rot + self.com, n @ rot
        delta = physics.wrist_shift(*args, rotation=rot)
        np.testing.assert_allclose(rot @ delta, [0, -d["torque_mm"] / 1000, 0], atol=1e-10)
        self.assertAlmostEqual(physics.lift_score(*args, rotation=rot), d["score"])
        self.assertLess(physics.lift_score(rotated, args[1] + delta, args[2], rotation=rot), d["score"])

    def test_no_upward_force_does_not_move_the_wrist(self):
        args = self.support, self.p + self.com, np.tile([0.0, 0, 1], (2, 1))
        self.assertLess(physics.lift_details(*args)["up_ratio"], 0)
        np.testing.assert_array_equal(physics.wrist_shift(*args), np.zeros(3))

    def test_offset_in_world_xy_for_interior_boundary_exterior_and_degenerate_sets(self):
        world = (
            np.array(
                [
                    [[-1, -1, 5], [1, -1, 3], [0, 1, 6]],
                    [[-1, 0, 1], [1, 0, 1], [0, 2, 1]],
                    [[-1, 2, 0], [1, 2, 8], [0, 3, 4]],
                    [[3, 4, -8], [3, 4, 10], [3, 4, 7]],
                    [[3, 4, -8], [3, 4, 10], [5, 4, 7]],
                ]
            )
            * 0.001
        )
        p = world @ self.rotation + self.com
        offset = physics.offset_mm(self.support, p, self.rotation)
        np.testing.assert_allclose(offset, [0.0, 0.0, 2.0, 5.0, 5.0], atol=1e-12)
        self.assertAlmostEqual(physics.offset_mm(self.support, p[2, :2], self.rotation), 2.0)

    @unittest.skipUnless(find_spec("warp"), "Requires Warp CUDA for solver parity")
    def test_batched_cuda_matches_reference_for_all_finger_counts(self):
        import warp as wp

        if not wp.is_cuda_available():
            self.skipTest("CUDA unavailable")
        rng = np.random.default_rng(2027)
        for fingers in range(2, 6):
            p = self.com + rng.normal(size=(20, fingers, 3)) * 0.03
            n = rng.normal(size=p.shape)
            n /= np.linalg.norm(n, axis=-1, keepdims=True)
            for weight in (0.25, 1.2, 6.8):
                s = Support(self.com, np.array([0.0, weight, 0.0]), 0.06, 0.62, 0.15, 2.5)
                expected = physics.batch_lift_scores(s, p, n, rotation=self.rotation, device="cpu")
                actual = physics.batch_lift_scores(s, p, n, rotation=self.rotation)
                np.testing.assert_allclose(actual, expected, atol=5e-5, rtol=1e-6)


@unittest.skipUnless(
    (synthetic.MODELS / "ranked.json").is_file() and (CALIBRATION / "native_linkage_table.npz").exists(),
    "Requires frozen KP and hand assets",
)
class TestSearch(unittest.TestCase):
    def setUp(self):
        f = synthetic.TestGeneration()
        self.addCleanup(f.doCleanups)
        self.scene, _, self.config = f.case()

    def seeds(self):
        s = self.scene
        return SurfaceSeeds(s, ProjectedFitter(s.model, s.demo, s.binding))

    def test_arms_share_budget_and_search_verified_surface_sites(self):
        base, status = baseline.initial_sets(self.seeds(), self.config, {})
        self.assertIsNone(status)
        for arm, flags in ARMS.items():
            with self.subTest(arm=arm):
                seeds, log = self.seeds(), {}
                result, status = search.initial_sets(seeds, self.config, log, device="cpu", **flags)
                self.assertIsNone(status)
                self.assertTrue(result)
                self.assertLessEqual(log["wrist_count"], baseline.GUIDES * baseline.WRISTS_PER_GUIDE)
                self.assertLessEqual(log["kp_scored"], self.config["budget"])
                self.assertEqual(log["shifted_wrists"] > 0, flags["shift"])
                self.assertEqual(log["lift_scored"] > 0, flags["torque"])
                self.assertEqual(log["eligible_wrists"], len(log["wrists"]))
                self.assertEqual(log["valid_sets"], sum(w["valid_sets"] for w in log["wrists"]))
                self.assertEqual(
                    log["min_offset_mm"], min(w["min_offset_mm"] for w in log["wrists"] if w["valid_sets"])
                )
                json.dumps(log, allow_nan=False)
                for proposal, rank in zip(result, log["initial_order"], strict=True):
                    self.assertEqual(proposal.atlas_index, rank["workspace_index"])
                    self.assertAlmostEqual(proposal.cost + rank["lift_penalty"], rank["cost"])
                    if not flags["torque"]:
                        self.assertEqual(rank["lift_penalty"], 0)
                    p, n = proposal.sites["point"], proposal.sites["normal"]
                    seeds.measure(seeds.poses[proposal.atlas_index], p, n)
                    self.assertTrue((p[:, None, :] == self.scene.sites["point"]).all(-1).any(1).all())
                if arm == "A":
                    self.assertEqual([q.cost for q in base], [q.cost for q in result])
                    for original, found in zip(base, result, strict=True):
                        np.testing.assert_array_equal(original.sites["point"], found.sites["point"])

    def test_inconsistent_finger_assignments_are_rejected_before_scoring(self):
        def reject(centres, *args):
            return np.zeros(len(centres), dtype=bool), np.full(len(centres), np.nan)

        with (
            patch.object(search, "mismatch", side_effect=reject),
            patch.object(search, "batch_lift_scores") as qp,
        ):
            for arm in ("A", "D"):
                log = {}
                result, status = search.initial_sets(self.seeds(), self.config, log, **ARMS[arm])
                self.assertFalse(result)
                self.assertEqual(status, "no_workspace_set")
                self.assertGreater(log["workspace_rejected"], 0)
                self.assertEqual(log["valid_sets"], 0)
                self.assertIsNone(log["min_offset_mm"])
            qp.assert_not_called()
