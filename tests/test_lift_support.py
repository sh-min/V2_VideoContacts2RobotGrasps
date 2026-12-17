"""Condition L invariants and an end-to-end synthetic test with no HRDexDB rollouts."""

import csv
import os
import unittest
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import test_gpu_mesh_sites as fixtures
from scipy.spatial.transform import Rotation
from test_contact_tracking_replay import synthetic_j
from test_contact_tracking_study import _j_archive

from experiments.contact_ik.plan import ROOT, entry, key, read
from experiments.contact_ik.study import save
from experiments.contact_tracking import study as k_study
from experiments.lift_support import plan, report, study
from experiments.lift_support.controller import (
    LiftStart,
    Settings,
    SupportController,
    TrackingController,
    lift_step,
    support_request,
)
from video_grasps.compare.inputs import HANDS
from video_grasps.compare.prepare import MODELS
from video_grasps.files import digest


class TestSupportController(unittest.TestCase):
    def test_live_vertical_deficit_and_continuing_contact_feedback(self):
        # A loaded thumb and a detached pad long after K would have faded to zero.
        ctrl = SupportController.__new__(SupportController)
        ctrl.settings, ctrl.control_dt, ctrl.weight, ctrl.up_n = Settings(), 0.002, 1.0, 0.0
        ctrl.phase_time = {"lift": 0.5}
        ctrl.loads = np.array([0.0, 1.0])
        ctrl.feedback = (None, None, None, np.array([False, True]), None)
        ctrl.error = np.array([[0.005, 0.0, 0.0], [0.0, 0.0, 0.0]])
        ctrl.velocity = np.zeros_like(ctrl.error)
        ctrl.trace = defaultdict(list)
        ctrl.trace["hand_force_world_n"].append(np.zeros(3))
        ctrl.trace["K_pos_force_world_n"].append(np.zeros_like(ctrl.error))
        ctrl.trace["K_pos_weight"].append(np.zeros(2))
        with patch.object(TrackingController, "observe"):
            ctrl.observe(None, SimpleNamespace(time=0.8), {"phase": "lift"})
            np.testing.assert_allclose(ctrl.correction[0], [0.5, 0, 0])
            self.assertGreater(ctrl.correction[1, 2], 0.49)
            ctrl.trace["hand_force_world_n"].append(np.array([0, 0, 1.2]))
            for _ in range(50):
                ctrl.observe(None, SimpleNamespace(time=2.0), {"phase": "hold"})
            np.testing.assert_allclose(ctrl.correction, [[0.5, 0, 0], [0, 0, 0]])

    def test_contact_weighted_feedback_limits(self):
        s = Settings()
        active = np.array([True, True, False])
        w = np.array([0.0, 0.5, 0.0])

        def action(weight, measured, ramp=1.0):
            return support_request(s, weight, measured, active, w, ramp)

        np.testing.assert_allclose(action(1.0, 0.4), [0.2, 0.1, 0.0])
        np.testing.assert_allclose(action(1.0, 0.4, 0.5), [0.1, 0.05, 0.0])
        np.testing.assert_array_equal(action(1.0, 1.1), 0.0)
        np.testing.assert_array_equal(action(1.0, -100), action(1.0, 0.0))
        np.testing.assert_allclose(action(100, 0), [0.5, 0.25, 0.0])
        np.testing.assert_array_equal(support_request(s, 1.0, 0.0, ~np.ones(3, dtype=bool), w, 1.0), 0.0)
        np.testing.assert_array_equal(support_request(s, 1.0, 0.0, active, np.ones(3), 1.0), 0.0)

    def test_lift_tracks_relative_motion_without_sinking_or_changing_z(self):
        s, dt = Settings(), 0.002
        start = LiftStart(
            np.array([0.0, 0.0, 0.1]),
            Rotation.from_rotvec([0.1, -0.4, 0.0]).as_matrix(),
            np.array([0.002, 0.001, -0.018]),
            np.array([0.0, 0.0, 0.03]),
            np.array([0.05, 0, 0.02]),
        )
        x, r = start.offset.copy(), start.turn.copy()

        def follow(shift, angle):
            nonlocal x, r
            rot = Rotation.from_rotvec([0.0, 0.0, angle]).as_matrix() @ start.rotation
            for _ in range(500):
                a, b = lift_step(s, dt, start, start.center + shift, rot, x, r)
                self.assertEqual(a[2], start.offset[2])
                self.assertLessEqual(np.linalg.norm(a), s.wrist_limit_m + 1e-12)
                self.assertLessEqual(np.linalg.norm(b), s.wrist_angle_rad + 1e-12)
                self.assertLessEqual(np.linalg.norm(a - x), s.wrist_speed_m_s * dt + 1e-12)
                self.assertLessEqual(np.linalg.norm(b - r), s.wrist_rate_rad_s * dt + 1e-12)
                x, r = a, b

        follow([0, 0, -0.1], 0.0)
        np.testing.assert_allclose(x, start.offset, atol=1e-9)
        np.testing.assert_allclose(r, start.turn, atol=1e-9)
        follow([0.01, 0.0, 0.1], 0.1)
        arc = Rotation.from_rotvec([0.0, 0.0, 0.1]).apply(start.arm) - start.arm
        np.testing.assert_allclose(x, start.offset + [0.01, 0, 0] + arc, atol=1e-8)
        np.testing.assert_allclose(r, [0, 0, 0.13], atol=1e-8)
        follow([0.5, 0.5, -3], 1.0)
        self.assertAlmostEqual(np.linalg.norm(x), s.wrist_limit_m, places=6)
        self.assertAlmostEqual(np.linalg.norm(r), s.wrist_angle_rad, places=6)

    def test_diagnostics_measure_simultaneous_contact_in_exact_window(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "native.npz"
            pads = np.zeros((120, 4))
            pads[55:105, -1] = 0.05
            pads[55:80, 0] = 0.05
            pads[80:105, 1] = 0.05

            def check():
                np.savez(path, phase=np.repeat(["squeeze", "lift"], [5, 115]), tip_load_n=pads)
                return plan.diagnostics(path)

            self.assertTrue(check()["pair_full"])
            pads[104, -1] = 0
            self.assertAlmostEqual(check()["pair_fraction"], 49 / 50)
            pads[:, -1] = 0
            self.assertTrue(check()["pair_none"])


class TestSupportStudy(unittest.TestCase):
    def test_reuse_requires_same_settings_and_superset(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            j1, j2 = ({"case": "test/0", "fingers": n} for n in (2, 3))
            spec = {"arm": "L", "jobs": [j1], "scope": "failures", "settings": {"gain": 1}}
            save(root / "config.json", spec)
            self.assertEqual(study.completed(root, dict(spec, jobs=[j1, j2], scope="all")), {})
            for changed in (dict(spec, settings={}), dict(spec, jobs=[j2])):
                with self.assertRaisesRegex(ValueError, "Changed L"):
                    study.completed(root, changed)

    def test_no_k_imputation_and_separate_lost_successes(self):
        def metric(success):
            return {
                "success": success,
                "missing_pre": False,
                "pair_fraction": 1.0,
                "pair_full": True,
                "pair_none": False,
                "weak_up": False,
                "up_ratio": 1.0,
                "peak_cm": 9.0,
                "reach_3": True,
                "reach_5": True,
                "reach_8": True,
            }

        jobs = []
        records = {}
        for n, j, k, l in [(2, False, True, False), (3, False, False, True), (4, True, None, True)]:
            job = {
                "case": "test/0",
                "fingers": n,
                "object_mass_kg": 0.1,
                "J": metric(j),
                "K": metric(k) if k is not None else None,
            }
            jobs.append(job)
            records[key(job)] = dict(job, status="evaluated", L=metric(l))
        spec = {"jobs": jobs, "planned": 4, "dot_total": 3, "failed": 2}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            report.publish(root, spec, records)
            text = (root / "comparison.md").read_text()
            self.assertIn("L 2/4 (50.0%)", text)
            self.assertIn("1/2 (50.0%) | 2/2 | 1/2 (50.0%) | 0/1 (0.0%) | 1 | 1/1 (100.0%)", text)
            with (root / "comparison.csv").open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[-1]["K_success"], "")
            self.assertEqual(rows[-1]["L_success"], "True")
            report.publish(root, spec, {})
            self.assertNotIn("전체 두 단계 성공", (root / "comparison.md").read_text())

    @unittest.skipUnless((ROOT / "runs/attention_full/models/wrench_0.pt").is_file(), "Needs frozen KP")
    @unittest.skipUnless((MODELS / HANDS[3]).is_dir(), "Needs native hand")
    @patch.dict(os.environ, CGR_MODEL_DIR=str(MODELS))
    def test_synthetic_replay_comparison_and_resume(self):
        box = fixtures.TestMeshSites()
        box.setUp()
        self.addCleanup(box.doCleanups)
        source, row = synthetic_j(box, 3)
        _j_archive(source, [row])
        k_root, root = box.work / "K", box.work / "L"
        inputs = ["--input", str(source), "--workers", "1"]
        k_study.run(k_study.arguments([*inputs, "--output", str(k_root)]))
        k = read(entry(k_root, row))
        protected = {p: digest(p) for folder in (source, k_root) for p in folder.rglob("*") if p.is_file()}

        def run(*extra):
            args = study.arguments([*inputs, "--comparison", str(k_root), "--output", str(root), *extra])
            study.run(args)

        run("--plan")
        self.assertFalse(root.exists())
        run()
        result = read(entry(root, row))
        self.assertEqual(result["status"], "evaluated")
        self.assertEqual(result["K"]["success"], k["K"]["success"])
        native = root / result["work"] / "native.npz"
        with np.load(k_root / k["work"] / "native.npz") as old, np.load(native) as new:
            lift = np.isin(new["phase"], ["lift", "hold"])
            for field in ("qpos", "tip_load_n", "motor_command"):
                np.testing.assert_array_equal(new[field][~lift], old[field][~lift])
            for field in ("time_s", "phase", "dot_sample", "finger_names"):
                np.testing.assert_array_equal(old[field], new[field])
            np.testing.assert_array_equal(new["L_support_z_n"][~lift], 0.0)
            np.testing.assert_array_equal(new["L_support_z_n"][new["tip_load_n"] <= 1e-6], 0.0)
            self.assertLessEqual(new["L_support_z_n"].max(), 0.5)
            self.assertLessEqual(np.linalg.norm(new["L_correction_world_n"], axis=-1).max(), 1.0 + 1e-10)
            z = new["L_wrist_delta_m"][lift, 2]
            np.testing.assert_array_equal(z, z[0])
            self.assertGreater(np.max(new["L_pos_weight"][new["phase"] == "hold"]), 0.1)
            self.assertNotIn("K_pos_weight", new)
        before = digest(native)
        with patch.object(study, "ProcessPoolExecutor", side_effect=AssertionError("unexpected rerun")):
            run("--resume", "--scope", "all")
            run("--resume", "--plan")
            run("--status")
        self.assertEqual(digest(native), before)
        self.assertEqual(read(root / "config.json")["scope"], "all")
        self.assertTrue(all(digest(p) == sha for p, sha in protected.items()))
        native.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed L files"):
            run("--resume", "--plan")
