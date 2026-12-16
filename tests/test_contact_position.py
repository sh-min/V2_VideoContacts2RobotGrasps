"""Synthetic regression tests. No HRDexDB recordings are evaluated."""

import csv
import subprocess
import unittest
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import test_compare_surface as fixtures
import trimesh
from test_compare_surface import binding

from video_grasps.compare import decomposition
from video_grasps.compare.full import read
from video_grasps.compare.prepare import ROOT
from video_grasps.contact_position import collision, optimize, report, worker
from video_grasps.contact_position.__main__ import pending
from video_grasps.files import digest
from video_grasps.hull_abcd import worker as hull_worker
from video_grasps.stage03_surface_targets.dot_sets import Support


class Placement:
    radius_m = 0.004
    support = Support(np.zeros(3), np.array([0.0, 0.0, 1.1772]), 0.052, 0.8, 0.05, 5.0)

    def check(self, p, n):
        centers = p + self.radius_m * n
        return {
            "valid": np.ones(len(p), bool),
            "centers_object_m": centers,
            "offset_m": np.zeros(len(p)),
            "table_gap_m": np.ones(len(p)),
        }


class TestSearch(unittest.TestCase):
    def test_exact_gravity_plane_and_bounded_movement(self):
        t = fixtures.SurfaceTests()
        t.setUp()
        self.addCleanup(t.doCleanups)
        demo = t.box(0.06)
        placement = Placement()
        p = np.array([[-0.03, 0.0042, 0], [0.03, 0.0042, 0]])
        normal = np.array([[-1.0, 0, 0], [1.0, 0, 0]])
        xyz, tri, bary, _ = decomposition.closest(p, demo.vertices, demo.faces)
        initial = {
            "point_object": xyz,
            "normal_object": normal,
            "triangle_id": tri,
            "barycentric": bary,
            "aligned_centers_object_m": xyz + placement.radius_m * normal,
            "source_frame_ids_per_finger": np.array([10, 10]),
        }
        cfg = {"radius_m": 0.01, "passes": 2, "beam_width": 3}
        self.assertFalse(placement.support.solve(xyz, normal)["balanced"])
        self.assertGreater(optimize.axis_deficit(xyz, normal, placement.support), 0.01)
        result, log = optimize.optimize(demo, binding(2), initial, placement, cfg)
        after, n = result["point_object"], result["normal_object"]
        self.assertTrue(placement.support.solve(after, n)["balanced"])
        self.assertLess(optimize.axis_deficit(after, n, placement.support), 1.0e-6)
        self.assertLessEqual(max(log["displacement_mm"]), 10.0 + 1e-6)
        self.assertGreater(max(log["displacement_mm"]), 0.0)
        reconstructed = np.einsum(
            "ij,ijk->ik",
            result["barycentric"],
            demo.vertices[demo.faces[result["triangle_id"]]],
        )
        np.testing.assert_allclose(after, reconstructed, atol=1.0e-9)
        np.testing.assert_allclose(initial["point_object"], p, atol=1.0e-9)

    def test_separation_and_feasible_start(self):
        pool = {
            "point": np.array([[-0.03, 0, 0], [0.03, 0, 0], [0.03, 0.003, 0]]),
            "normal": np.array([[-1.0, 0, 0], [1.0, 0, 0], [-1.0, 0, 0]]),
        }
        pool["center"] = pool["point"] + 0.004 * pool["normal"]
        pool["center"][2] = pool["center"][1]
        ids, number = optimize.search(pool, np.array([0, 1, 0]), Placement(), 0.1, 2, 3)
        self.assertEqual(number, 1)
        np.testing.assert_array_equal(ids, [0, 1])

    def test_coplanar_coacd_and_index_mapping(self):
        mesh = trimesh.creation.box()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "archive.npz"
            flat = mesh.vertices.copy()
            flat[:, 0] = 0.12
            self.assertFalse(collision.solid(flat))
            np.savez(
                path,
                count=2,
                raw_count=3,
                fragment_indices=[0],
                v0=flat,
                f0=mesh.faces,
                v1=mesh.vertices,
                f1=mesh.faces,
            )
            before = digest(path)
            parts, audit = collision.read_solids(path)
            self.assertEqual(len(parts), 1)
            self.assertEqual(audit["omitted_raw_indices"], [0, 1])
            self.assertEqual(audit["planar_archive_indices"], [0])
            self.assertEqual(digest(path), before)
            np.savez(path, count=1, v0=flat, f0=mesh.faces)
            with self.assertRaisesRegex(ValueError, "No 3D"):
                collision.read_solids(path)
            with self.assertRaises(ValueError):
                collision.solid(np.full((4, 3), np.nan))

    def test_errors_and_placement_failures_separate(self):
        cfg = {"jobs": [{"item": {"case": "a/0"}, "hands": [2, 3, 4]}]}
        rows = [
            {
                "case": "a/0",
                "fingers": 2,
                "before_placed": False,
                "after_placed": False,
                "before_group": "missing_evidence",
                "after_group": "missing_evidence",
            },
            {
                "case": "a/0",
                "fingers": 3,
                "before_placed": True,
                "after_placed": True,
                "before_group": "torque",
                "after_group": "balanced",
                "before_balanced": False,
                "after_balanced": True,
                "mean_move_mm": 1.0,
            },
        ]
        errors = [{"case": "a/0", "fingers": 4}]
        stats = report.aggregate(cfg, rows, errors)[0]
        self.assertEqual(
            (stats["planned"], stats["evaluated"], stats["errors"]), (3, 2, 1)
        )
        self.assertEqual(
            (stats["before_torque"], stats["gained"], stats["neither"]), (1, 1, 1)
        )
        with self.assertRaises(ValueError):
            report.aggregate(cfg, rows, [])

    def test_bad_shape_is_reported_without_stopping_queue(self):
        with TemporaryDirectory() as tmp:
            job = {"item": {"case": "bad/1"}, "hands": [3, 4]}
            with (
                patch.object(worker.generate, "prepare", return_value=None),
                patch.object(worker, "collider", side_effect=ValueError("planar")),
                patch.object(worker, "hand", return_value=None),
            ):
                rows, errors = worker.group(Path(tmp), {"batch": tmp}, job)
            self.assertFalse(rows)
            self.assertEqual([e["stage"] for e in errors], ["collision", "collision"])
            self.assertIn("planar", errors[0]["traceback"])


@unittest.skipUnless(
    (ROOT / "runs/attention_full/models/wrench_0.pt").is_file(), "Need frozen KP"
)
class TestPositionPipeline(unittest.TestCase):
    def setUp(self):
        self.t = fixtures.SurfaceTests()
        self.t.setUp()
        self.addCleanup(self.t.doCleanups)
        demo = self.t.box(0.06)
        self.root = self.t.root / "position"
        self.batch = Path(self.t.config["batch"])
        self.item = read(ROOT / "runs/attention_full/config.json")["recordings"][0]
        attempt = self.batch / self.item["source"]
        copytree(demo.folder, attempt / attempt.parent.name)
        self.cmd = [
            "bash",
            "run_compare.sh",
            "contact_position",
            "--batch",
            str(self.batch),
            "--cases",
            self.item["case"],
            "--output",
            str(self.root),
            "--workers",
            "2",
            "--beam-width",
            "2",
            "--passes",
            "1",
        ]

    def cli(self, *extra, ok=True):
        proc = subprocess.run(
            self.cmd + list(extra),
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(proc.returncode == 0, ok, proc.stdout + proc.stderr)
        return proc

    def test_all_hands_same_initial_d_and_resume(self):
        self.cli("--plan")
        self.assertFalse(self.root.exists())
        self.cli()
        cfg = read(self.root / "config.json")
        self.assertEqual(len(read(self.root / "completed.json")["pairs"]), 4)
        rows, jobs = pending(self.root, cfg)
        self.assertEqual(len(rows), 4)
        self.assertEqual(jobs, [])
        # Reproduce the original D algorithm on the same synthetic box.
        original = self.t.root / "reference"
        reference = dict(cfg, cache=str(self.t.root / "d_cache"), config_sha256="test")
        before = hull_worker.group(original, reference, cfg["jobs"][0])
        self.assertEqual(len(before), 4)
        for r in rows:
            self.assertTrue(r["before_placed"] and r["after_placed"])
            self.assertLessEqual(r["max_move_mm"], 10.0 + 1e-6)
            path = worker.folder(self.root, r["case"], r["fingers"])
            ref = original / "D" / r["case"] / f"{r['fingers']}f"
            self.assertEqual(
                r["before_group"], read(ref / "result.json")["row"]["group"]
            )
            with (
                np.load(ref / "targets.npz") as frozen,
                np.load(path / "before.npz") as actual,
            ):
                for key in [
                    "point_object",
                    "normal_object",
                    "aligned_centers_object_m",
                    "source_frame_ids_per_finger",
                ]:
                    np.testing.assert_array_equal(actual[key], frozen[key])
            with np.load(path / "before.npz") as x, np.load(path / "after.npz") as y:
                for key in ["human_fingers", "reference_pose", "hand", "finger_names"]:
                    np.testing.assert_array_equal(x[key], y[key])
        path = worker.folder(self.root, self.item["case"], 3)
        baseline = digest(path / "result.json")
        self.assertIn("Verified 4/4", self.cli("--resume").stdout)
        self.assertEqual(baseline, digest(path / "result.json"))
        self.assertIn(
            "same code", self.cli("--resume", "--radius-mm", "7", ok=False).stderr
        )
        (path / "after.npz").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "Changed position"):
            pending(self.root, cfg)

    def test_error_isolated_and_retried_only_on_resume(self):
        other = read(ROOT / "runs/attention_full/config.json")["recordings"][1]
        first = self.batch / self.item["source"]
        second = self.batch / other["source"]
        copytree(first / first.parent.name, second / second.parent.name)
        pose = second / second.parent.name / "initial_object_pose_world.npy"
        good = pose.read_bytes()
        pose.write_bytes(b"broken input")
        self.cmd.insert(self.cmd.index("--output"), other["case"])
        self.cmd.extend(["--fingers", "3"])
        self.cli(ok=False)
        self.assertFalse((self.root / "completed.json").exists())
        with (self.root / "errors.csv").open(encoding="utf-8-sig") as stream:
            errors = list(csv.DictReader(stream))
        self.assertEqual([e["case"] for e in errors], [other["case"]])
        kept = worker.folder(self.root, self.item["case"], 3) / "result.json"
        timestamp = kept.stat().st_mtime_ns
        pose.write_bytes(good)
        self.assertIn("Verified 1/2", self.cli("--resume").stdout)
        self.assertEqual(kept.stat().st_mtime_ns, timestamp)
        self.assertEqual(len(read(self.root / "completed.json")["pairs"]), 2)
