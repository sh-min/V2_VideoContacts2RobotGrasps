"""Integrated study, using a synthetic two-part cube for all simulation tests."""

import csv
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import test_gpu_mesh_sites as boxes

from video_grasps.compare.full import read
from video_grasps.gpu_lift import mesh_report
from video_grasps.gpu_lift import mesh_study as study


class TestMeshStudy(unittest.TestCase):
    def test_frozen_denominators(self):
        g = study.baseline()
        self.assertEqual(len(g), 1336)
        self.assertEqual(sum(r["dot_gpu"] is True for r in g.values()), 477)
        self.assertEqual(sum(r["hand_cpu"] is True for r in g.values()), 342)
        self.assertEqual(sum(mesh_report.is_small(r) for r in g.values()), 399)
        groups = dict(mesh_report.groups(g))
        self.assertEqual(len(groups["G 접촉 방향"]), 114)
        self.assertTrue(all(mesh_report.is_small(r) == bool(r["under1_group"]) for r in g.values()))
        key = groups["G 접촉 방향"][0]
        report = mesh_report.summary(g, {}, {key: {"dot_gpu": True, "hand_cpu": True}})
        self.assertIn("1/1336", report)
        self.assertIn("1/114", report)
        self.assertIn("1/399", report)
        self.assertIn("281/1336", report)
        self.assertIn("| G 접촉 방향 | DOT | 1/114 | — | 1/114", report)

    def test_same_cohort(self):
        if not (study.arguments([]).input / "completed.json").exists():
            self.skipTest("Need the Stage 1 recording roster")
        for scope, total in (("all", 1336), ("under1mm", 399), ("direction", 114)):
            chosen, _ = study.select(study.arguments(["--scope", scope]))
            self.assertEqual(len(chosen), total)
            if scope == "direction":
                self.assertEqual({r["under1_group"] for r in chosen.values()}, {"direction"})

    @unittest.skipUnless(find_spec("mujoco_warp") and find_spec("warp"), "Optional CUDA installation")
    def test_synthetic_full_run_and_resume(self):
        import warp as wp

        if not wp.is_cuda_available() or not (study.ROOT / "runs/attention_full/models/wrench_0.pt").exists():
            self.skipTest("Need CUDA and the frozen KP weights")
        fixture = boxes.TestMeshSites()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        cfg = fixture.prepare_box()
        root = fixture.work / "smoke"
        flags = ["--input", str(fixture.stage), "--output", str(root), "--workers", "2"]
        g = {
            key: {"object_mass_kg": 0.24, "under1_group": None, "dot_gpu": False, "hand_cpu": False}
            for key in fixture.pairs
        }
        # Substitute only the recording roster and location of the synthetic two-part archive.
        with (
            patch.object(study, "select", return_value=(g, fixture.masses)),
            patch.object(study.mesh_sites, "plan", return_value=cfg),
        ):
            study.run(study.arguments(flags + ["--plan"]))
            self.assertFalse(root.exists())
            study.run(study.arguments(flags))
            rows = study.gpu.completed_pairs(root / "I", fixture.pairs)
            self.assertEqual(set(rows), set(fixture.pairs))
            for r in rows.values():
                self.assertEqual(r["parts"], 2)
                self.assertEqual(r["normal_damping"], "lift")
                self.assertEqual(r["preload_n"], 1.0)
                self.assertEqual(r["planner_mass_kg"], 0.24)
                self.assertEqual(r["hand_status"], "evaluated")
                self.assertEqual(r["reference_backend"], "gpu")
                self.assertEqual(r.get("strict_8", False), r["dot_gpu"])
            with (root / "comparison.csv").open(encoding="utf-8-sig") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 4)
            report = (root / "comparison.md").read_text()
            self.assertIn("| 전체 | I | 4/4", report)
            with patch.object(study.gpu, "batched", side_effect=AssertionError("unnecessary rerun")):
                study.run(study.arguments(flags + ["--resume"]))
                study.run(study.arguments(flags + ["--status"]))
            self.assertEqual(report, (root / "comparison.md").read_text())
            self.assertEqual(read(root / "config.json")["arm"], "I")
            target = next((root / "I").glob("batch_*/_prepared/*/*/*f/targets.npz"))
            target.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed GPU targets"):
                study.run(study.arguments(flags + ["--resume", "--plan"]))
