"""Static synthetic checks, without replaying a recorded lift."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import test_contact_ik_solver as fixtures
from trimesh.triangles import closest_point

from experiments.dot_reachability import analysis, solver, study
from experiments.dot_reachability.models import CALIBRATION, URDF, check_wonik
from experiments.dot_reachability.surface import front_surfaces


class TestReach(unittest.TestCase):
    @unittest.skipUnless(URDF.is_file(), "Requires Wonik URDF and assets")
    def test_source(self):
        check = check_wonik()
        self.assertEqual(9, check["joint_count"])
        self.assertLess(check["max_fk_error_mm"], 0.01)

    def test_incomplete_is_silent(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            analysis.analyze(root, 100)
            self.assertEqual([], list(root.iterdir()))
            (root / "completed.json").write_text("{}")
            analysis.analyze(root, 100)
            self.assertFalse((root / "analysis.md").exists())

    @unittest.skipUnless((CALIBRATION / "native_linkage_table.npz").exists(), "Needs native models")
    def test_fixed_dot_and_scheduled_report(self):
        fixture = fixtures.TestContactIKSolver()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        model, binding, targets = fixture.scene(2)
        before = targets["point_object"].copy()
        solution = solver.solve(model, fixture.demo, binding, targets, {}, 10)
        np.testing.assert_array_equal(before, targets["point_object"])
        self.assertEqual(len(solution["starts"]), 7)
        self.assertGreater(len({str(t["wrist"]) for t in solution["starts"]}), 1)
        best = solution["starts"][solution["selected"]]
        self.assertTrue(best["passed"])
        self.assertLessEqual(best["max_local_gap_mm"], 1.0)
        job = dict(case="box/0", fingers=2, dot=False, hard=False, I_fit=False)
        root = fixture.work / "output"
        spec = dict(scope="all", total=1, jobs=[job])
        study.save(root / "config.json", spec)
        study.save(study.entry(root, job), dict(job, status="evaluated", **solution))
        study.finish(root, spec)
        analysis.analyze(root, float("inf"))
        self.assertIn("1/1", (root / "analysis.md").read_text())
        with (root / "comparison.csv").open(encoding="utf-8-sig") as f:
            self.assertEqual(next(csv.DictReader(f))["multi_passed"], "True")
        self.assertEqual(1, json.loads((root / "completed.json").read_text())["count"])

    @unittest.skipUnless(URDF.is_file(), "Needs native models")
    def test_native_fronts_against_exhaustive_projection(self):
        fixture = fixtures.TestContactIKSolver()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        rng = np.random.default_rng(42)
        for n in (2, 3, 4, 5):
            model, binding, _ = fixture.scene(n)
            geo = solver._Geometry(model, fixture.demo, binding)
            surface = front_surfaces(geo)[0]
            for offset in rng.normal(size=(3, 3)) * 0.012:
                point = binding.points_body[0] + offset
                samples = closest_point(surface.faces * 1000,
                                        np.broadcast_to(point * 1000, (len(surface.faces), 3))) / 1000
                expected = np.linalg.norm(samples - point, axis=1).min()
                self.assertAlmostEqual(surface.closest(point)[1], expected, places=8)
