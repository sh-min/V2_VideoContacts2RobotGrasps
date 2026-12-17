"""Mass input ablation on synthetic contacts and temporary Stage 1 recordings."""

import csv
import io
import os
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mujoco
import numpy as np
import test_dot_stage1 as fixtures

from video_grasps.compare.full import checkpoint, read
from video_grasps.compare.inputs import HANDS
from video_grasps.compare.prepare import MODELS
from video_grasps.files import digest
from video_grasps.gpu_lift import __main__ as cli
from video_grasps.gpu_lift import force_qp as qp
from video_grasps.gpu_lift import frozen, qp_study, runner


class ForceTests(unittest.TestCase):
    def setUp(self):
        self.n = np.array([[-1.0, 0, 0], [1.0, 0, 0]])
        self.x = self.n * 0.03
        self.com = np.zeros(3)

    def solve(self, kg, **kwargs):
        return qp.plan_forces(self.x, self.n, self.com, kg, 9.81, **kwargs)

    def test_symmetric_pinch_acceleration_mass_and_friction(self):
        loads, plan = self.solve(0.12)
        heavy, _ = self.solve(0.24)
        static, _ = self.solve(0.12, settings=replace(qp.ForceSettings(), peak_accel_m_s2=0))
        self.assertAlmostEqual(plan["required_up_n"], 0.12 * (9.81 + 0.6))
        self.assertTrue((loads > static).all())
        np.testing.assert_allclose(heavy, 2 * loads, rtol=1.0e-4)
        np.testing.assert_allclose(loads, 0.12 * 10.41 / (2 * 0.62), rtol=0.003)
        self.assertLess(plan["torque_residual_nm"], 1.0e-8)
        self.assertLess(plan["force_residual_n"], 0.003)
        f = np.asarray(plan["predicted_forces_world_n"])
        np.testing.assert_allclose(-np.sum(self.n * f, axis=1), loads)
        self.assertTrue(
            np.all(np.linalg.norm(f + loads[:, None] * self.n, axis=1) <= 0.62 * loads + 1.0e-8)
        )

    def test_preload_is_a_soft_normal_target_with_the_same_weight(self):
        light, original = self.solve(0.018)
        preloaded, plan = self.solve(0.018, preload_n=1.0)
        # At 18 g the symmetric pinch is just above the floor on the friction boundary.
        s = qp.ForceSettings()
        expected = (
            s.friction
            * original["required_up_n"]
            / (2 * s.friction**2 + s.effort_weight * (1 + s.friction**2))
        )
        np.testing.assert_allclose(light, expected, atol=1.0e-6)
        np.testing.assert_allclose(preloaded, 1.0, atol=1.0e-5)
        self.assertEqual(original["required_up_n"], plan["required_up_n"])
        self.assertEqual(plan["normal_at_floor"], 0)
        self.assertEqual(plan["preload_n"], 1.0)
        self.assertNotIn("preload_n", original)
        heavy, plan = self.solve(0.24, preload_n=1.0)
        self.assertTrue((heavy > 1.9).all())
        self.assertLess(plan["force_residual_n"], 0.01)
        # Load balance may override the preference for opposed normals.
        self.n[0] = self.n[1]
        unilateral, _ = self.solve(0.018, preload_n=1.0)
        self.assertTrue((unilateral < 1.0).all())
        for invalid in (0.0, 0.14, 2.51, np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "preload"):
                self.solve(0.018, preload_n=invalid)

    def test_preload_defaults_and_recovery_counts(self):
        options = ["frozen", "--hybrid", "--no-settle", "--hrdex-mass", "--force-qp"]
        current = cli.arguments(options)
        arm = cli.arguments([*options, "--preload"])
        self.assertIsNone(current.preload_n)
        self.assertEqual(arm.preload_n, 1.0)
        self.assertEqual(arm.qp_baseline, current.output)
        self.assertNotEqual(arm.output, current.output)
        study = qp_study.ForceStudy.__new__(qp_study.ForceStudy)
        study.masses = {"box": 0.2}
        study.pairs = [("box/0", i) for i in range(2, 6)]
        study.data = {
            a: {k: {"dot_gpu": v} for k, v in zip(study.pairs, values, strict=True)}
            for a, values in (
                ("C", [True, True, False, None]),
                ("D", [False, False, True, True]),
                ("E", [True, None, True, False]),
            )
        }
        text = "\n".join(study.recovery_lines())
        self.assertIn("C 성공 → D 실패 | 1/2 (50.0%) | 1/2", text)
        self.assertIn("C 실패 → D 성공 | 1/1 (100.0%) | 1/1", text)
        self.assertIn("120 g 초과 | DOT 인양 | C 실패 → D 성공 | 1/1", text)

    def test_torque_changes_load_distribution_and_translation_invariance(self):
        center = np.array([0.009, 0, 0])
        loads, plan = qp.plan_forces(self.x, self.n, center, 0.12, 9.81)
        f = np.asarray(plan["predicted_forces_world_n"])
        self.assertGreater(f[1, 2], f[0, 2])
        np.testing.assert_allclose(
            np.linalg.norm(np.cross(self.x - center, f).sum(axis=0)),
            plan["torque_residual_nm"],
            atol=1.0e-9,
        )
        shifted, _ = qp.plan_forces(self.x + 0.3, self.n, center + 0.3, 0.12, 9.81)
        np.testing.assert_allclose(shifted, loads, atol=1.0e-6)

    def test_unbalanced_and_saturated_grasps_keep_a_plan(self):
        heavy, plan = self.solve(0.502)
        np.testing.assert_allclose(heavy, 2.5)
        self.assertEqual(plan["normal_at_cap"], 2)
        self.assertGreater(plan["force_residual_n"], 2.0)
        light, _ = self.solve(0.003)
        np.testing.assert_allclose(light, 0.15)
        self.n[0] = self.n[1]
        one_side, plan = self.solve(0.12)
        self.assertGreater(plan["force_residual_n"], 0.5)
        self.assertTrue((one_side >= 0.15).all())
        for bad in (0, -1, np.nan):
            with self.assertRaises(ValueError):
                self.solve(bad)

    def test_matched_denominator_and_missing_values(self):
        keys = [("box/0", n) for n in range(2, 5)]
        data = {arm: {} for arm in "ABCD"}
        data["C"] = {keys[0]: {"dot_gpu": False}, keys[1]: {"dot_gpu": True}}
        data["D"] = {keys[0]: {"dot_gpu": True}, keys[1]: {"dot_gpu": False}, keys[2]: {"dot_gpu": True}}
        lines = list(qp_study._group_lines("test", keys, data))
        self.assertIn("1/3 (33.3%) | 2/3 (66.7%) | 2/3 | 1 | 1 |", lines[1])

    def test_changed_qp_config_requires_new_output(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            checkpoint(root / "config.json", {"force_qp": {"trials": 2}, "code": {}})
            with self.assertRaisesRegex(ValueError, "QP configuration"):
                cli.resume_config(root, {"force_qp": {"trials": 1}, "code": {}}, check_only=True)


@unittest.skipUnless(all((MODELS / x).is_dir() for x in HANDS.values()), "Needs native models")
class FrozenQPTests(unittest.TestCase):
    def setUp(self):
        models = patch.dict(os.environ, CGR_MODEL_DIR=str(MODELS))
        models.start()
        self.addCleanup(models.stop)
        box = fixtures.StageOneTests()
        box.setUp()
        self.addCleanup(box.doCleanups)
        self.box = box
        self.path = box.root.parent
        self.masses = {box.job["item"]["object"]: 0.22}

    def prepare(self, arm, preload_n=None):
        return list(
            frozen.iter_frozen(
                self.box.root,
                self.path / arm,
                no_settle=True,
                masses=self.masses,
                qp_arm=arm,
                preload_n=preload_n,
            )
        )

    def test_arms_only_change_planning_mass_all_hands(self):
        self.box.generate([2, 3, 4, 5])
        with patch.object(frozen, "load_candidates", side_effect=AssertionError("legacy candidates")):
            c, d, e = self.prepare("C"), self.prepare("D"), self.prepare("E", 1.0)
        for (_, n, a, _), (_, _, b, _), (_, _, preload, _) in zip(c, d, e, strict=True):
            self.assertEqual(preload.loads.shape, (1, n))
            self.assertEqual(preload.fingerprint, b.fingerprint)
            self.assertEqual(preload.report["stage1_sha256"], b.report["stage1_sha256"])
            self.assertEqual(preload.report["force_qp"]["planner_mass_kg"], 0.22)
            self.assertEqual(preload.report["force_qp"]["preload_n"], 1.0)
            self.assertEqual((a.loads.shape, b.loads.shape), ((1, n), (1, n)))
            self.assertEqual(a.fingerprint, b.fingerprint)
            self.assertEqual(a.report["stage1_sha256"], b.report["stage1_sha256"])
            self.assertEqual(a.report["force_qp"]["planner_mass_kg"], 0.12)
            self.assertEqual(b.report["force_qp"]["planner_mass_kg"], 0.22)
            self.assertEqual(a.report["support"], b.report["support"])
            for case in (a, b):
                self.assertAlmostEqual(
                    mujoco.MjModel.from_xml_path(str(case.xml)).body("object").mass[0], 0.22
                )
                self.assertAlmostEqual(case.report["weight_n"], 0.22 * 9.81)
            for key in ("point_object", "normal_object", "aligned_centers_object_m", "finger_names"):
                np.testing.assert_array_equal(a.targets[key], b.targets[key])

    def test_numerical_error_no_fallback(self):
        self.box.generate()
        with (
            patch.object(frozen, "plan_forces", side_effect=qp.PlanningError("failed")),
            patch.object(frozen, "load_candidates", side_effect=AssertionError("legacy candidates")),
        ):
            (item,) = self.prepare("D")
        self.assertEqual(item[3], "qp_error")
        self.assertIn("dot_error", runner._begin(item, self.path / "D", None))

    @unittest.skipUnless(find_spec("mujoco_warp") and find_spec("warp"), "Optional MJWarp environment")
    def test_gpu_and_worker_end_to_end_and_resume(self):
        self.box.generate()
        source = self.box.root
        stage = self.path / "stage.json"
        checkpoint(stage, {"original_sha256": {"completed.json": digest(source / "completed.json")}})
        snapshot = self.path / "frozen.csv"
        snapshot.write_text(
            "case,fingers,fixed120_dot,fixed120_hand,hrdex_dot,hrdex_hand\n"
            f"{self.box.case},3,lost,failed,held,held\n"
        )
        output = self.path / "qp"
        args = cli.arguments(
            [
                "frozen",
                "--hybrid",
                "--no-settle",
                "--hrdex-mass",
                "--force-qp",
                "--workers",
                "1",
                "--fingers",
                "3",
                "--input",
                str(source),
                "--output",
                str(output),
            ]
        )
        with (
            patch.object(qp_study, "STAGE1", stage),
            patch.object(qp_study, "SNAPSHOT", snapshot),
            patch.object(qp_study.mass, "load_masses", return_value=self.masses),
        ):
            args.plan = True
            cli.run(args)
            self.assertFalse(output.exists())
            args.plan = False
            cli.run(args)
            with (output / "comparison.csv").open(encoding="utf-8-sig") as f:
                (pair,) = csv.DictReader(f)
            for arm in ("C", "D"):
                self.assertEqual(pair[arm + "_hand_status"], "evaluated")
                self.assertGreater(int(pair[arm + "_tip_commands"]), 0)
            args.resume = True
            with (
                patch.object(cli, "batched", side_effect=AssertionError("already complete")),
                redirect_stdout(io.StringIO()),
            ):
                cli.run(args)
            cp = output / "D" / "pairs" / self.box.case / "3f.json"
            before = digest(cp)
            dest = self.path / "preload"
            preload = cli.arguments(
                [
                    "frozen",
                    "--hybrid",
                    "--no-settle",
                    "--hrdex-mass",
                    "--force-qp",
                    "--preload",
                    "--qp-baseline",
                    str(output),
                    "--workers",
                    "1",
                    "--fingers",
                    "3",
                    "--input",
                    str(source),
                    "--output",
                    str(dest),
                ]
            )
            cli.run(preload)
            self.assertFalse((dest / "D").exists())
            self.assertEqual(digest(cp), before)
            with (dest / "comparison.csv").open(encoding="utf-8-sig") as f:
                (summary,) = csv.DictReader(f)
            self.assertEqual(summary["E_preload_n"], "1.0")
            self.assertEqual(summary["E_hand_status"], "evaluated")
            self.assertEqual(summary["E_planner_mass_kg"], summary["D_planner_mass_kg"])
            self.check_damping(source, dest)
            preload.resume = True
            with patch.object(cli, "batched", side_effect=AssertionError("already complete")):
                cli.run(preload)
                preload.preload_n = 0.8
                with self.assertRaisesRegex(ValueError, "QP configuration"):
                    cli.run(preload)
            checkpoint(cp, dict(read(cp), planner_mass_kg=0.12))
            with self.assertRaisesRegex(ValueError, "Invalid QP checkpoint"):
                cli.run(args)

    def check_damping(self, source, dest):
        results = self.path / "damping"
        args = cli.arguments([
            "frozen", "--hybrid", "--no-settle", "--hrdex-mass", "--force-qp", "--damping",
            "--preload-baseline", str(dest), "--workers", "1", "--fingers", "3",
            "--input", str(source), "--output", str(results),
        ])
        old = dest / "E" / "pairs" / self.box.case / "3f.json"
        before = digest(old)
        cli.run(args)
        self.assertEqual(before, digest(old))
        self.assertFalse((results / "E").exists())
        with (results / "comparison.csv").open(encoding="utf-8-sig") as stream:
            (summary,) = csv.DictReader(stream)
        for arm, mode in qp.DAMPING_ARMS.items():
            self.assertEqual(summary[arm + "_normal_damping"], mode)
            self.assertEqual(summary[arm + "_normal_loads_n"], summary["E_normal_loads_n"])
            self.assertEqual(summary[arm + "_lift_started"], summary["E_lift_started"])
            self.assertEqual(summary[arm + "_hand_status"], "evaluated")
            self.assertTrue(summary[arm + "_height_status"])
        args.resume = True
        with patch.object(cli, "batched", side_effect=AssertionError("already complete")):
            cli.run(args)
            args.arms = ["G"]
            with self.assertRaisesRegex(ValueError, "QP configuration"):
                cli.run(args)
