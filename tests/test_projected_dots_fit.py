"""No dataset executions. Use native hands with synthetic compound boxes."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import test_contact_ik_solver as cube
import test_reachable_dots as synthetic
from scipy.spatial.transform import Rotation

from experiments.dot_reachability.models import CALIBRATION, URDF
from experiments.dot_reachability.solver import GAP, starts
from experiments.projected_dots.fit import SOLVER_LIMIT, ProjectedFitter, separation
from experiments.projected_dots.generate import generate
from experiments.reachable_dots import study
from experiments.reachable_dots.fit import Fitter


@unittest.skipUnless(
    URDF.exists() and (CALIBRATION / "native_linkage_table.npz").exists(), "Requires hand assets"
)
class TestProjectedFit(unittest.TestCase):
    def setUp(self):
        self.fixture = cube.TestContactIKSolver()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def scene(self, n):
        model, binding, t = self.fixture.scene(n)
        return ProjectedFitter(model, self.fixture.demo, binding), t["point_object"], t["normal_object"]

    def test_opposing_pads_separate_by_changing_shared_motor_command(self):
        solver, points, normals = self.scene(2)
        wrist = np.diag([-1.0, 1.0, -1.0, 1.0])
        wrist[2, 3] = 0.18
        controls = np.array([100.0])
        before = solver.check(points, normals, wrist, controls)
        self.assertIn("penetration", before["failed"])
        gap, _, dg, _ = solver.geo.distances()
        self.assertTrue((gap < -0.003).all())
        np.testing.assert_allclose(separation(gap, dg), -gap[:, None] * normals, atol=1e-8)
        # Moving the wrist alone cannot separate two opposing pads.
        pose = solver.project(points, normals, (wrist, controls), 25)
        self.assertTrue(pose["passed"], pose["failed"])
        self.assertLess(pose["controls"][0], controls[0])
        np.testing.assert_allclose(pose["projection"]["before_gap_mm"], before["gap_mm"])
        self.assertLess(max(np.abs(pose["gap_mm"])), 1000 * GAP)
        np.testing.assert_allclose(
            (np.array(pose["separated_pad_world_m"]) - pose["pad_point_world_m"]) * 1000,
            pose["projection"]["remaining_separation_vector_mm"],
            atol=1e-9,
        )
        self.assertEqual(controls[0], 100)
        self.assertFalse(solver.project(points, normals, (wrist, controls), 1)["passed"])

    def test_signed_constraints_and_jacobian_do_not_cancel_across_fingers(self):
        solver, p, a = self.scene(2)
        wrist = np.diag([-1.0, 1.0, -1.0, 1.0])
        wrist[:3, 3] = [0.003, 0, 0.18]
        controls = np.array([80.0])
        gap = np.array(solver.check(p, a, wrist, controls)["gap_mm"]) / 1000
        self.assertLess(gap.min(), -GAP)
        self.assertGreater(gap.max(), GAP)

        def inspect(fun, y, *, constraints, **kwargs):
            g = constraints["fun"]
            np.testing.assert_allclose(g(y), (gap + SOLVER_LIMIT) / GAP)
            direction = np.eye(len(y))[0]
            analytical = constraints["jac"](y) @ direction
            np.testing.assert_allclose(analytical, [-1, 1], atol=1e-6)
            h = 1e-4
            measured = (g(y + h * direction) - g(y - h * direction)) / (2 * h)
            np.testing.assert_allclose(measured, analytical, atol=1e-6)
            return SimpleNamespace(status=0)

        with patch("experiments.projected_dots.fit.minimize", side_effect=inspect) as optimize:
            result = solver.project(p, a, (wrist, controls), 8)
        optimize.assert_called_once()
        self.assertFalse(result["passed"])
        self.assertIn("penetration", result["failed"])

    def test_rechecked_poses_match_baseline_gate_for_all_hands(self):
        for n in range(2, 6):
            with self.subTest(n=n):
                solver, p, a = self.scene(n)
                geo = solver.geo
                wrist, u = next(starts(geo, self.fixture.demo.world(p)))
                result = solver.fit(p, a, (wrist, geo.lo + geo.span * u), steps=40)
                json.dumps(result, allow_nan=False)
                self.assertLessEqual(result["nfev"], 40)
                self.assertGreater(result["projection"]["sqp_evals"], 0)
                after = np.asarray(result["wrist"])
                relative = Rotation.from_matrix(wrist[:3, :3].T @ after[:3, :3]).as_rotvec()
                self.assertLessEqual(np.max(abs(relative)), 2.0 + 1e-8)
                self.assertLessEqual(np.max(abs(wrist[:3, 3] - after[:3, 3])), 0.1 + 1e-8)
                test = Fitter(geo.m, self.fixture.demo, geo.binding).check(p, a, after, result["controls"])
                self.assertEqual(test["failed"], result["failed"])
                self.assertEqual(test["passed"], result["passed"])
                np.testing.assert_allclose(test["gap_mm"], result["projection"]["after_gap_mm"])
                if n == 2:
                    self.assertTrue(result["passed"])


@unittest.skipUnless(
    (synthetic.MODELS / "ranked.json").is_file() and (CALIBRATION / "native_linkage_table.npz").exists(),
    "Requires frozen KP and hand assets",
)
class TestProjectedGeneration(unittest.TestCase):
    def setUp(self):
        fixture = synthetic.TestGeneration()
        self.addCleanup(fixture.doCleanups)
        self.scene, self.prior, self.config = fixture.case()

    def test_outside_bounds_has_no_projection_or_saved_dots(self):
        with patch(
            "experiments.projected_dots.generate.initial_sets", return_value=([], "outside_hand_bounds")
        ):
            report, dots = generate(self.scene, self.prior, self.config, branches=1, steps=20)
        self.assertEqual(report["status"], "outside_hand_bounds")
        self.assertFalse(report["trials"])
        self.assertIsNone(dots)
        self.assertNotIn("closest_metrics", report)

    def test_alternating_proposals_and_replay(self):
        scene = self.scene
        report, dots = generate(scene, self.prior, self.config, branches=2, steps=40, rounds=2)
        self.assertEqual(report["status"], "placed")
        self.assertEqual({t["stage"] for t in report["trials"]}, {"initial", "projected"})
        self.assertLessEqual(report["fits"], 8)
        self.assertTrue(any(row["changed"] for row in report["searches"]))
        for t in report["trials"]:
            self.assertLessEqual(max(t["displacement_mm"]), 10.000001)
            for start in t["starts"]:
                self.assertLessEqual(start["nfev"], 40)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "pair"
            study.publish(folder, {"case": "box/0", "fingers": 2}, "test", report, dots)
            with np.load(folder / "after.npz") as anchors, np.load(folder / "pose.npz") as pose:
                self.assertEqual(str(pose["targets_sha256"]), study.digest(folder / "after.npz"))
                actual = Fitter(scene.model, scene.demo, scene.binding).check(
                    anchors["point_object"], anchors["normal_object"], pose["wrist"], pose["controls"]
                )
                self.assertTrue(actual["passed"])
                np.testing.assert_allclose(actual["pad_point_world_m"], pose["pad_point_world_m"])
                np.testing.assert_allclose(actual["gap_mm"], report["projection"]["after_gap_mm"])
                selected = report["trials"][report["selected_trial"]]
                np.testing.assert_allclose(anchors["point_object"], selected["points_object_m"])

    def test_failed_projection_cannot_publish_a_set(self):
        original = ProjectedFitter.fit

        def reject(*args):
            return dict(original(*args), passed=False, failed=["penetration"], score=2.0)

        with patch.object(ProjectedFitter, "fit", reject):
            report, dots = generate(self.scene, self.prior, self.config, branches=1, steps=6, rounds=2)
        self.assertIsNone(dots)
        self.assertEqual(report["status"], "no_verified_pose")
        self.assertIn("gap_mm", report["closest_metrics"])
        self.assertEqual(report["closest_failed"], ["penetration"])
        self.assertNotIn("pose", report)
        json.dumps(report, allow_nan=False)
