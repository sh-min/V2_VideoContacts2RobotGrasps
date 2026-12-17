"""End-to-end G checks on generated tabletop geometry. No human dataset run."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import test_reachable_dots as synthetic

from experiments.dot_reachability.models import CALIBRATION
from experiments.dot_reachability.solver import ANGLE, TARGET
from experiments.projected_dots.fit import ProjectedFitter
from experiments.reachable_dots import study
from experiments.reachable_dots.fit import Fitter
from experiments.surface_workspace import search
from experiments.surface_workspace.generate import generate
from experiments.surface_workspace.seeds import SurfaceSeeds
from video_grasps.stage04_approach.surface_fit import pad_frames


class TestAssembly(unittest.TestCase):
    def test_collision_pruning_respects_nonconsecutive_coupled_assignment(self):
        p = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.002, 0.0, 0.0], [0.03, 0.0, 0.0]])
        groups = ((0, 2), (1,))
        options = [[(0.0, (0, 1), 5)], [(0.0, (2,), 7), (0.5, (3,), 8)]]
        ids, rows = search._join(groups, options, {"point": p, "center": p}, 0.004)
        np.testing.assert_array_equal(ids, [[0, 3, 1]])
        np.testing.assert_array_equal(rows, [[5, 8]])
        options[-1].pop()
        self.assertFalse(len(search._join(groups, options, {"point": p, "center": p}, 0.004)[0]))


@unittest.skipUnless(
    (synthetic.MODELS / "ranked.json").is_file() and (CALIBRATION / "native_linkage_table.npz").exists(),
    "Needs native hand models and frozen KP weights",
)
class TestSurfaceGeneration(unittest.TestCase):
    def setUp(self):
        f = synthetic.TestGeneration()
        self.addCleanup(f.doCleanups)
        self.scene, self.prior, self.config = f.case()

    def test_all_first_poses_are_real_and_final_artifacts_replay(self):
        s = self.scene
        with (
            patch.object(self.prior, "evaluate", side_effect=AssertionError("Used 192-pose ranking")),
            patch.object(self.prior, "seed", side_effect=AssertionError("Used old seed")),
        ):
            r, dots = generate(s, self.prior, self.config)
        self.assertEqual(r["status"], "placed")
        self.assertLessEqual(r["fits"], 12)
        self.assertGreater(r["candidates"]["surface_sites"], self.config["options"])
        self.assertGreater(r["candidates"]["eligible_wrists"], 0)
        self.assertLessEqual(r["candidates"]["kp_scored"], self.config["budget"])
        self.assertLessEqual(max(r["displacement_mm"]), 10.000001)
        self.assertEqual({t["stage"] for t in r["trials"]}, {"initial", "projected"})
        json.dumps(r, allow_nan=False)
        for t in r["trials"]:
            seed = t["starts"][0]["workspace_seed"]
            self.assertEqual(len(seed["rows"]), 1)
            p, a = pad_frames(s.binding, np.asarray(seed["wrist"]), np.asarray(seed["controls"]))
            points = s.demo.world(np.asarray(t["points_object_m"]))
            outward = np.asarray(t["normals_object"]) @ s.demo.rotation.T
            self.assertLessEqual(np.linalg.norm(points - p, axis=1).max(), TARGET + 1e-9)
            self.assertGreaterEqual((-a * outward).sum(1).min(), np.cos(np.deg2rad(ANGLE)) - 1e-9)
            self.assertEqual(t["source_frames"], [10, 10])
            self.assertTrue(all(x["nfev"] <= 120 for x in t["starts"]))
        with TemporaryDirectory() as tmp:
            job = {"case": "box/0", "fingers": 2, "arm": "G"}
            path = study.folder(Path(tmp), job)
            row = study.publish(path, job, "config", r, dots)
            self.assertEqual(study.cached(Path(tmp), job, "config"), row)
            self.assertTrue(row["placed"])
            with np.load(path / "after.npz") as d, np.load(path / "pose.npz") as pose:
                self.assertEqual(str(pose["targets_sha256"]), study.digest(path / "after.npz"))
                test = Fitter(s.model, s.demo, s.binding).check(
                    d["point_object"], d["normal_object"], pose["wrist"], pose["controls"]
                )
                self.assertTrue(test["passed"])
                np.testing.assert_allclose(test["gap_mm"], r["pose"]["gap_mm"])

    def test_empty_intersection_stops_before_ik(self):
        with patch.object(search, "match", return_value=[]), patch.object(ProjectedFitter, "fit") as fit:
            r, dots = generate(self.scene, self.prior, self.config)
        fit.assert_not_called()
        self.assertEqual(r["status"], "no_workspace_set")
        self.assertIsNone(dots)
        self.assertEqual(r["candidates"]["kp_scored"], 0)

    def test_moved_site_cannot_leave_verified_workspace(self):
        scene = self.scene
        seeds = SurfaceSeeds(scene, ProjectedFitter(scene.model, scene.demo, scene.binding))
        initial, status = search.initial_sets(seeds, self.config, {})
        self.assertIsNone(status)
        first = initial[0]
        p = first.sites["point"]
        n = first.sites["normal"]
        seeds.seed(p, n, first.atlas_index, scene.demo.pose)
        far = p.copy()
        far[1] += np.array([0.3, 0.0, 0.0])
        ok, _, idx = seeds.evaluate(np.stack([p, far]), np.stack([n, n]))
        np.testing.assert_array_equal(ok, [True, False])
        self.assertEqual(idx[1], -1)
        with self.assertRaisesRegex(ValueError, "Unregistered"):
            seeds.seed(far, n, idx[1], scene.demo.pose)

    def test_contact_evidence_is_mandatory(self):
        role = self.scene.binding.hand.entry["human_fingers"][0]
        self.scene.demo.clouds[role] = (np.empty((0, 3)), np.empty(0))
        r, dots = generate(self.scene, self.prior, self.config)
        self.assertEqual(r["status"], "missing_evidence")
        self.assertIsNone(dots)
