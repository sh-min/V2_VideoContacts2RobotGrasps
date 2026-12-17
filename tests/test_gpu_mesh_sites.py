"""Synthetic mesh lift preparation. No HRDexDB trials or lift rollouts."""

import unittest
from pathlib import Path
from shutil import copytree
from unittest.mock import patch

import mujoco
import numpy as np
import test_compare_surface as fixtures
import trimesh

from video_grasps.compare.full import checkpoint, read
from video_grasps.compare.prepare import ROOT
from video_grasps.contact_position import collision, worker
from video_grasps.dot_stage1 import __main__ as stage1
from video_grasps.dot_stage1 import generate
from video_grasps.files import digest
from video_grasps.gpu_lift import mesh_sites
from video_grasps.hull_abcd import solids
from video_grasps.initialization import settling


@unittest.skipUnless((ROOT / "runs/attention_full/models/wrench_0.pt").is_file(), "Need frozen KP")
class TestMeshSites(unittest.TestCase):
    def setUp(self):
        t = fixtures.SurfaceTests()
        t.setUp()
        self.addCleanup(t.doCleanups)
        demo = t.box(0.06)
        self.work = t.root
        self.root = self.work / "sites"
        self.root.mkdir()
        args = stage1.arguments([])
        args.batch = Path(t.config["batch"])
        self.items = read(args.reference / "config.json")["recordings"][:2]
        for item in self.items:
            attempt = args.batch / item["source"]
            copytree(demo.folder, attempt / attempt.parent.name)
        args.cases = [it["case"] for it in self.items]
        self.stage = self.work / "stage"
        self.stage.mkdir()
        stage = stage1.plan(args)
        checkpoint(self.stage / "config.json", stage)
        results = {}
        for job in stage["jobs"]:
            item = job["item"]
            dots = self.stage / "dots"
            (dots / item["case"]).mkdir(parents=True)
            source = generate.prepare(args.batch, dots, item).source_sha256
            for n in job["hands"]:
                key = f"{item['case']}/{n}f"
                folder = dots / key
                folder.mkdir()
                checkpoint(folder / "result.json", {"source_sha256": source})
                results[key] = digest(folder / "result.json")
        checkpoint(
            self.stage / "completed.json",
            {"config": digest(self.stage / "config.json"), "results": results},
        )
        self.name = args.cases[0]
        self.pairs = [(self.name, n) for n in range(2, 6)]
        self.masses = {self.items[0]["object"]: 0.24}

    def test_exact_cohort(self):
        pairs = [(self.name, 3), (self.items[1]["case"], 2)]
        cfg = mesh_sites.plan(self.stage, pairs)
        self.assertEqual(
            [(j["item"]["case"], j["hands"]) for j in cfg["jobs"]],
            [(self.name, [3]), (self.items[1]["case"], [2])],
        )
        with self.assertRaisesRegex(ValueError, "distinct pairs"):
            mesh_sites.plan(self.stage, pairs + pairs)
        (self.stage / "dots" / self.name / "3f/result.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Changed Stage 1 result"):
            mesh_sites.plan(self.stage, pairs)

    def prepare_box(self):
        cfg = mesh_sites.plan(self.stage, self.pairs)
        # Two synthetic parts share a seam. The second extends 1.1 mm below the material floor.
        cfg["cache"] = str(self.work / "cache")
        archive = collision.input_archive(cfg, cfg["jobs"][0])
        archive.parent.mkdir(parents=True)
        parts = []
        for x, extra in ((-0.015, 0.0), (0.015, 0.0011)):
            box = trimesh.creation.box(extents=(0.03, 0.06, 0.06 + extra))
            box.apply_translation((x, 0.0, -0.5 * extra))
            parts.append((box.vertices, box.faces))
        np.savez(archive, **solids.pack(parts))
        cfg["imports"] = {archive.name: collision.source(archive)}
        checkpoint(self.root / "config.json", cfg)
        _, pending = mesh_sites.prepare(self.root, cfg, 1, check_only=True)
        self.assertEqual(pending, cfg["jobs"])
        self.assertFalse((self.root / "pairs").exists())
        mesh_sites.prepare(self.root, cfg, 1)
        return cfg

    def stream(self, attempt, pairs):
        return list(
            mesh_sites.iter_mesh(
                self.root,
                self.work / attempt,
                [self.name],
                pending=set(pairs),
                masses=self.masses,
                preload_n=0.7,
            )
        )

    def test_measured_compound_scene_all_hands_and_resume(self):
        cfg = self.prepare_box()
        rows, pending = mesh_sites.prepare(self.root, cfg, 1, check_only=True)
        self.assertEqual(pending, [])
        self.assertEqual(len(rows), 4)
        self.assertTrue(all("after_force_possible" in row and row["after_placed"] for row in rows))
        ready = self.stream("lift", self.pairs)
        self.assertEqual([(name, n) for name, n, _, _ in ready], self.pairs)
        self.assertEqual({s for _, _, _, s in ready}, {"ready"})
        self.assertEqual(len({case.fingerprint for _, _, case, _ in ready}), 1)
        for name, n, case, _ in ready:
            src = worker.folder(self.root, name, n)
            self.assertEqual(case.report["parts"], 2)
            self.assertEqual(case.report["stage1_sha256"], digest(src / "after.npz"))
            self.assertEqual(case.report["position_result_sha256"], digest(src / "result.json"))
            self.assertEqual(case.report["pose_sha256"], digest(case.demo.pose_path))
            self.assertEqual(case.report["force_qp"]["planner_mass_kg"], 0.24)
            self.assertEqual(case.report["force_qp"]["preload_n"], 0.7)
            self.assertEqual(case.report["force_qp"]["arm"], "I")
            self.assertEqual(case.loads.shape, (1, n))
            model = mujoco.MjModel.from_xml_path(str(case.xml))
            self.assertEqual(case.fingerprint, settling.fingerprint(model))
            self.assertAlmostEqual(model.body("object").mass[0], 0.24)
            np.testing.assert_allclose(model.body("object").inertia, [0.24 * 0.06**2 / 6] * 3, rtol=1e-6)
            self.assertAlmostEqual(settling.bottom(settling.collision_vertices(model), case.pose), 0)
            self.assertAlmostEqual(case.report["table_shift_m"], 0.0011, places=7)
            np.testing.assert_array_equal(np.load(case.demo.pose_path), case.pose)
            np.testing.assert_array_equal(case.targets["reference_pose"], case.pose)
            with np.load(src / "after.npz") as source:
                np.testing.assert_array_equal(source["reference_pose"], case.targets["source_reference_pose"])
                for key in ("point_object", "normal_object", "triangle_id", "barycentric"):
                    np.testing.assert_array_equal(source[key], case.targets[key])
        # Weight exceeds the sum of two 5 N contact limits. An unbalanced set still reaches the QP.
        with patch.dict(self.masses, {self.items[0]["object"]: 1.2}):
            _, _, heavy, status = self.stream("heavy", self.pairs[:1])[0]
            self.assertEqual(status, "ready")
            self.assertFalse(heavy.report["support"]["balanced"])
            self.assertEqual(heavy.report["force_qp"]["planner_mass_kg"], 1.2)
            np.testing.assert_array_equal(heavy.targets["point_object"], ready[0][2].targets["point_object"])
        # A partial run may still evaluate completed pairs, never substitute a different contact set.
        (self.root / "completed.json").unlink()
        (worker.folder(self.root, self.name, 2) / "result.json").unlink()
        with patch.object(mesh_sites, "plan_forces", side_effect=mesh_sites.PlanningError("bad QP")):
            self.assertEqual(self.stream("partial", self.pairs[1:2])[0][2:], (None, "qp_error"))
        with self.assertRaisesRegex(ValueError, "Missing D"):
            self.stream("missing", self.pairs[:1])
        (worker.folder(self.root, self.name, 3) / "after.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed position checkpoint"):
            self.stream("changed", self.pairs[1:2])
