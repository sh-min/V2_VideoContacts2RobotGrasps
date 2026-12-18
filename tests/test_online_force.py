"""Synthetic CPU and CUDA tests. No recorded grasp is simulated."""

import csv
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from experiments.online_force import friction, full_friction, study
from experiments.online_force.planner import PlanningError, redistribute
from experiments.online_force.report import early_comparison, metrics
from video_grasps.files import digest
from video_grasps.gpu_lift.synthetic import cube


class OnlineTests(unittest.TestCase):
    def test_preserve_total_even_at_bounds_and_lost_contact(self):
        rng = np.random.default_rng(7)
        for n in range(2, 6):
            p = rng.uniform(-0.04, 0.04, (n, 3))
            normal = -p / np.linalg.norm(p, axis=1, keepdims=True)
            for initial in (np.full(n, 0.15), np.full(n, 2.5), np.linspace(0.15, 2.5, n)):
                previous = initial.copy()
                for _ in range(8):
                    loads = rng.uniform(0.1, 2.5, n)
                    loads[0] = 0
                    target = loads[:, None] * normal
                    new, world, _, _ = redistribute(
                        p, normal, np.zeros(3), target, loads, initial, previous, 1.5, conserve=True
                    )
                    self.assertAlmostEqual(initial.sum(), new.sum(), places=7)
                    self.assertLessEqual(np.abs(new - previous).max(), 0.1000001)
                    self.assertLessEqual(new.max(), 2.5000001)
                    self.assertGreaterEqual(new.min(), 0.1499999)
                    np.testing.assert_array_equal(world[0], np.zeros(3))
                    previous = new

    def test_budget_policy_isolated(self):
        points = np.array([[-0.02, 0, 0], [0.02, 0, 0]])
        # Both normals have a downward component. With a light load the
        # capped objective can reduce tangential demand by easing pressure.
        initial = np.array([2.2, 2.1])
        normals = np.array([[np.cos(0.15), 0, -np.sin(0.15)], [-np.cos(0.15), 0, -np.sin(0.15)]])
        measured = normals * initial[:, None]
        args = (points, normals, np.zeros(3), measured, initial, initial, initial, 0.3)
        capped = redistribute(*args)[0]
        conserved = redistribute(*args, conserve=True)[0]
        self.assertLess(capped.sum(), initial.sum() - 1.0e-4)
        self.assertAlmostEqual(conserved.sum(), initial.sum(), places=7)
        self.assertGreater(conserved[1], initial[1])
        self.assertNotEqual(study.arguments(["--conserve"]).output, study.arguments([]).output)

    def test_unchanged_budget_friction_and_slew(self):
        rng = np.random.default_rng(14)
        for n in range(2, 6):
            p = rng.uniform(-0.07, 0.07, (n, 3))
            normals = -p / np.linalg.norm(p, axis=1, keepdims=True)
            initial = np.linspace(0.15, 2.5, n)
            previous = initial
            for _ in range(12):
                loads = rng.uniform(0.1, 2.5, n)
                measured = loads[:, None] * normals + rng.normal(size=(n, 3)) * 0.2
                new, world, err, _ = redistribute(
                    p, normals, np.zeros(3), measured, loads, initial, previous, 1.3
                )
                self.assertLessEqual(new.sum(), initial.sum() + 1e-7)
                self.assertGreaterEqual(new.min(), 0.15 - 1e-7)
                self.assertLessEqual(new.max(), 2.5 + 1e-7)
                self.assertLessEqual(np.max(abs(new - previous)), 0.1 + 1e-7)
                np.testing.assert_allclose((normals * world).sum(axis=1), new, atol=1e-7)
                self.assertTrue(
                    np.all(np.linalg.norm(world - normals * new[:, None], axis=1) <= 0.62 * new + 1e-7)
                )
                np.testing.assert_allclose(err[:3], world.sum(axis=0) - [0, 0, 1.3], atol=1e-7)
                np.testing.assert_allclose(err[3:], np.cross(p, world).sum(axis=0), atol=1e-7)
                previous = new

    def test_load_feedback_and_lost_contact(self):
        p = np.array([[-0.02, 0, 0], [0.02, 0, 0], [0, -0.02, 0]])
        n = -p / 0.02

        def solve(t, load):
            measured = np.array([[1, 0, t], [-1, 0, 0.15], [0, 1, 0.1]])
            return redistribute(
                p, n, np.zeros(3), measured, np.array([load, 1, 1]), np.ones(3), np.ones(3), 1.2
            )

        base = solve(0.05, 1)
        stressed = solve(0.8, 1)
        self.assertGreater(stressed[3][0], 1)
        self.assertFalse(np.allclose(stressed[0], base[0]))
        np.testing.assert_array_equal(solve(0.0, 0.0)[1][0], np.zeros(3))
        with self.assertRaises(PlanningError):
            solve(np.nan, 1)

    def test_height_and_assigned_contact_are_separate(self):
        frames = 1301
        phases = np.repeat(["settle", "squeeze", "lift", "hold"], [151, 225, 500, 425])
        z = {
            "lift": [True],
            "bottom": np.zeros((1, frames)),
            "time_s": 0.002 * np.arange(frames),
            "phases": phases,
            "normal": np.ones((1, frames, 2)),
            "matched": np.ones((1, frames, 2)),
            "forces": np.zeros((1, frames, 2, 3)),
            "conditions": np.zeros((1, frames, 3)),
        }
        z["bottom"][0, 875:] = 0.097
        z["forces"][0, :, :, 2] = 0.5
        z["conditions"][0, :, 1] = 1.0
        z["matched"][0, 990:, 0] = 0
        m = metrics(z, 0, 1.0)
        self.assertTrue(m["physical"])
        self.assertFalse(m["strict_8"])
        self.assertEqual(m["loss_ms"], 1230)
        z["bottom"][0, 1100:] = 0
        z["conditions"][0, 1100:, 0] = 1.0
        m = metrics(z, 0, 1.0)
        self.assertTrue(m["drop"])
        self.assertFalse(m["physical"])

    @unittest.skipUnless(find_spec("mujoco_warp") and find_spec("warp"), "CUDA environment")
    def test_paired_gpu_episode_and_resume(self):
        self.run_gpu_case(False)

    @unittest.skipUnless(find_spec("mujoco_warp") and find_spec("warp"), "CUDA environment")
    def test_three_way_gpu_episode_and_resume(self):
        self.run_gpu_case(True)

    @unittest.skipUnless(find_spec("mujoco_warp") and find_spec("warp"), "CUDA environment")
    def test_tracking_gpu_episode_and_resume(self):
        self.run_gpu_case(False, abcd=True)

    @unittest.skipUnless(find_spec("mujoco_warp") and find_spec("warp"), "CUDA environment")
    def test_xy_gpu_episode_and_resume(self):
        self.run_gpu_case(False, xy=True)

    @unittest.skipUnless(find_spec("mujoco_warp") and find_spec("warp"), "CUDA environment")
    def test_only_dot_object_pairs_change(self):
        from experiments.online_force.paired import set_contact_friction
        from video_grasps.gpu_lift import dot
        from video_grasps.stage05_lift.normal_lift import Settings

        with TemporaryDirectory() as tmp:
            scene, _, kinds = dot.prepare(cube(Path(tmp) / "box"), Settings())
            m = scene.model
            geom, pairs = m.geom_friction.copy(), m.pair_friction.copy()
            for mu in friction.LEVELS:
                mask = set_contact_friction(scene, kinds, mu)
                self.assertEqual(int(mask.sum()), 2)
                self.assertFalse(mask[kinds[m.pair_geom1] == -1].any())
                self.assertFalse(mask[kinds[m.pair_geom2] == -1].any())
                np.testing.assert_array_equal(m.pair_friction[mask, :2], mu)
                np.testing.assert_array_equal(m.pair_friction[:, 2:], pairs[:, 2:])
                np.testing.assert_array_equal(m.pair_friction[~mask], pairs[~mask])
                np.testing.assert_array_equal(m.geom_friction, geom)

    @unittest.skipUnless(find_spec("mujoco_warp") and find_spec("warp"), "CUDA environment")
    def test_friction_levels_on_gpu_and_resume(self):
        import warp as wp

        wp.config.quiet = True
        if not wp.is_cuda_available():
            self.skipTest("CUDA not available")
        with TemporaryDirectory() as tmp:
            case = cube(Path(tmp) / "box")
            case.loads = np.array([[1.0, 1.0]])
            case.report = {"weight_n": 0.12 * 9.81}
            job = {
                "case": "box/0",
                "fingers": 2,
                "folder": "unused",
                "old_loss_ms": 1200,
                "old_return_ms": 1500,
            }
            jobs = friction.expand([job])
            self.assertEqual(len({study.trial_key(j) for j in jobs}), 7)
            self.assertEqual(jobs[0]["mu"], 0.8)
            spec = {"method": study.FRICTION_METHOD, "jobs": jobs[:2], "planning_mu": 0.62}
            root = Path(tmp) / "run"
            opts = ["--friction", "--output", str(root)]
            with (
                patch.object(study, "plan", return_value=spec),
                patch.object(study, "load_prepared", return_value=case),
            ):
                study.run(study.arguments(opts))
                with patch.object(study, "run_pair", side_effect=AssertionError("unexpected rerun")):
                    study.run(study.arguments(opts + ["--resume"]))
                    study.run(study.arguments(opts + ["--status"]))
            _, done = study.restore(root, True)
            self.assertEqual(len(done), 2)
            for mu in (0.4, 0.8):
                row = done["box/0", 2, mu]
                self.assertEqual(row["A_strict_8"], mu == 0.8)
                with np.load(root / row["work"] / "batch.npz") as z:
                    np.testing.assert_array_equal(z["arms"], list("ABCDEF"))
                    np.testing.assert_allclose(z["dot_object_pair_friction"][:, :2], mu)
                    np.testing.assert_array_equal(z["initial_loads_n"], [1.0, 1.0])
            report = (root / "comparison.md").read_text()
            self.assertIn("| 0.4 | 1/1 | 0/1 |", report)
            self.assertIn("| 0.8 | 1/1 | 1/1 |", report)
            self.assertIn("| box/0 | 2 | 2/2 | 0.8 |", report)

    def test_all_friction_reports_whole_population(self):
        self.assertNotEqual(
            study.arguments(["--friction-all"]).output, study.arguments(["--friction"]).output
        )
        pop = [
            {"case": f"box/{i}", "fingers": 2, "placed": p, "G_dot": g}
            for i, (p, g) in enumerate(
                [(True, True), (True, False), (True, None), (False, False), (None, None)]
            )
        ]
        jobs = full_friction.expand(pop[:3])
        self.assertEqual(len(jobs), 12)
        self.assertEqual([j["mu"] for j in jobs[:4]], [0.8, 1.0, 1.2, 1.4])
        cfg = {"jobs": jobs, "population": pop, "planning_mu": 0.62}
        record = {
            "status": "ok",
            "A_started": True,
            "C_started": True,
            "A_strict_8": False,
            "C_strict_8": True,
        }
        results = {
            ("box/0", 2, 0.8): record,
            ("box/1", 2, 0.8): record,
            ("box/2", 2, 0.8): record,
            ("box/0", 2, 1.0): {"status": "error", "error": "synthetic"},
        }
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            full_friction.summarize(root, cfg, results, write=True)
            report = (root / "comparison.md").read_text()
            self.assertIn("3/3 (100.0%) | 3/5 (60.0%)", report)
            self.assertIn("| 기존 G | C 0.8 | 2/3 | 1 | 1 | 0 | +1 |", report)
            self.assertIn("| 기존 G | A 0.8 | 2/3 | 0 | 0 | 1 | -1 |", report)
            self.assertIn("| C 0.8 | C 1.0 | 0/3 | — |", report)
            with (root / "comparison.csv").open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 20)
            self.assertEqual(sum(r["status"] == "pending" for r in rows), 8)
            for r in rows:
                if r["status"] == "unplaced":
                    self.assertEqual(r["C_success"], "False")
                elif r["status"] != "ok":
                    self.assertEqual(r["C_success"], "")

    @unittest.skipUnless(find_spec("mujoco_warp") and find_spec("warp"), "CUDA environment")
    def test_full_ac_gpu_interruption_and_resume(self):
        import warp as wp

        wp.config.quiet = True
        if not wp.is_cuda_available():
            self.skipTest("CUDA not available")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = cube(root / "box")
            case.loads = np.array([[1.0, 1.0]])
            case.report = {"weight_n": 0.12 * 9.81}
            selection = root / "box/selection.json"
            selection.write_text("{}")
            job = {
                "case": "box/0",
                "fingers": 2,
                "folder": str(selection.parent),
                "selection_sha": digest(selection),
            }
            cfg = {
                "method": study.FULL_METHOD,
                "planning_mu": 0.62,
                "jobs": full_friction.expand([job]),
                "population": [dict(job, placed=True, G_dot=False)],
            }
            dest = root / "out"
            opts = ["--friction-all", "--output", str(dest)]
            original = study.run_pair

            def stop_after_first(j, folder, **options):
                if j["mu"] != 0.8:
                    raise KeyboardInterrupt
                return original(j, folder, **options)

            with (
                patch.object(study, "plan", return_value=cfg),
                patch.object(study, "load_prepared", return_value=case),
            ):
                with (
                    patch.object(study, "run_pair", side_effect=stop_after_first),
                    self.assertRaises(KeyboardInterrupt),
                ):
                    study.run(study.arguments(opts))
                self.assertEqual(len(study.restore(dest, True)[1]), 1)
                study.run(study.arguments(opts + ["--status"]))
                with patch.object(study, "run_pair", wraps=original) as resumed:
                    study.run(study.arguments(opts + ["--resume"]))
                    self.assertEqual(resumed.call_count, 3)
            _, done = study.restore(dest, True)
            self.assertEqual(len(done), 4)
            for (_, _, mu), r in done.items():
                with np.load(dest / r["work"] / "batch.npz") as z:
                    np.testing.assert_array_equal(z["arms"], ["A", "C"])
                    self.assertEqual(float(z["dot_object_mu"]), mu)
                    np.testing.assert_array_equal(z["goals"][0], z["goals"][1])
                    self.assertNotIn("A_qp_normal_n", z.files)
                    np.testing.assert_allclose(z["C_qp_normal_n"].sum(axis=1), 2.0, atol=1e-7)
                    self.assertTrue(r["A_strict_8"] and r["C_strict_8"])

    def test_early_comparison_excludes_either_early_loss(self):
        ready = {
            "A_started": True,
            "E_started": True,
            "A_loss_ms": None,
            "E_loss_ms": 202,
            "A_xy_200ms_mm": 2.0,
            "E_xy_200ms_mm": 4.0,
            "A_rotation_200ms_deg": 3.0,
            "E_rotation_200ms_deg": 1.0,
        }
        rows = [
            ready,
            {**ready, "E_loss_ms": 200, "A_xy_200ms_mm": 90.0},
            {**ready, "A_loss_ms": 80, "E_rotation_200ms_deg": 120.0},
            {**ready, "E_started": False},
        ]
        line = early_comparison(rows, [("A", "E", "XY")])[-1]
        self.assertIn("1/4 | 2.00 → 4.00 | 3.00 → 1.00", line)

    @unittest.skipUnless(find_spec("mujoco_warp") and find_spec("warp"), "CUDA environment")
    def test_follow_only_previous_xy_and_rotation(self):
        import warp as wp

        from experiments.online_force.paired import follow_goals

        wp.config.quiet = True
        with wp.ScopedDevice("cpu"):
            # The object starts rotated about Z. Before action 4 it moves
            # horizontally, drops 40 mm, and tips another 90° about Y.
            init = np.tile([[[0.12, 0.2, 0.3]]], (4, 1, 1))
            p = np.zeros((4, 5, 3))
            p[:, 2] = [0.1, 0.2, 0.3]
            p[:, 3] = [0.11, 0.25, 0.26]
            p[:, 4] = [-5, -5, -5]
            r = np.tile(np.eye(3), (4, 5, 1, 1))
            r[:, 2] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
            r[:, 3] = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]) @ r[:, 2]
            timeline = np.zeros((5, 3))
            timeline[4, 1] = 0.09
            centers = wp.zeros((4, 1), dtype=wp.vec3)
            goals = wp.zeros((4, 5, 1), dtype=wp.vec3)
            wp.launch(
                follow_goals,
                dim=(4, 1),
                inputs=[
                    wp.array([4], dtype=int),
                    wp.array([1, 1, 0, 1], dtype=int),
                    2,
                    wp.array([0, 1, 1, 2], dtype=int),
                    wp.array(init, dtype=wp.vec3),
                    wp.array(timeline, dtype=wp.vec3),
                    wp.array(p, dtype=wp.vec3),
                    wp.array(r, dtype=wp.mat33),
                    centers,
                    goals,
                ],
            )
            np.testing.assert_allclose(
                centers.numpy()[:, 0],
                [[0.12, 0.2, 0.3], [0.11, 0.25, 0.28], [0.12, 0.2, 0.3], [0.13, 0.25, 0.3]],
                atol=1.0e-6,
            )
            np.testing.assert_allclose(
                goals.numpy()[:, 4, 0],
                [[0.12, 0.2, 0.39], [0.11, 0.25, 0.37], [0.12, 0.2, 0.3], [0.13, 0.25, 0.39]],
                atol=1.0e-6,
            )

    def run_gpu_case(self, conserve, *, abcd=False, xy=False):
        import warp as wp

        wp.config.quiet = True
        if not wp.is_cuda_available():
            self.skipTest("CUDA not available")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = cube(root / "box")
            case.loads = np.array([[2.3, 1.9]]) if conserve or abcd or xy else case.loads[1:]
            case.report = {"weight_n": 0.12 * 9.81}
            dest = root / "run"
            spec = {
                "method": study.ABCD_METHOD if abcd else study.CONSERVED_METHOD if conserve else study.METHOD,
                "jobs": [
                    {
                        "case": "box/0",
                        "fingers": 2,
                        "folder": "unused",
                        "old_loss_ms": 1200,
                        "old_return_ms": 1500,
                    }
                ],
            }
            opts = ["--output", str(dest)]
            if conserve:
                opts.append("--conserve")
            if abcd:
                opts.append("--abcd")
            if xy:
                opts.append("--xy")
                spec["method"] = study.XY_METHOD
            with (
                patch.object(study, "plan", return_value=spec),
                patch.object(study, "load_prepared", return_value=case),
            ):
                study.run(study.arguments(opts))
                with patch.object(study, "run_pair", side_effect=AssertionError("unexpected rerun")):
                    study.run(study.arguments(opts + ["--resume"]))
            _, done = study.restore(dest, True)
            row = done["box/0", 2]
            self.assertEqual(row["qp_count"], 185)
            with np.load(dest / row["work"] / "batch.npz", allow_pickle=False) as z:
                for k in ("forces", "motor_world_n", "probe_centers", "rotation", "contact_centers"):
                    for i in range(1, len(z["arms"])):
                        np.testing.assert_array_equal(z[k][0, :376], z[k][i, :376])
                if abcd or xy:
                    np.testing.assert_array_equal(z["arms"], list("ABCDEF" if xy else "ABCD"))
                    for tag in "CDF" if xy else "CD":
                        np.testing.assert_array_equal(z[tag + "_qp_first_tick"], np.arange(376, 1301, 5))
                        np.testing.assert_allclose(
                            z[tag + "_qp_normal_n"].sum(axis=1), 4.2, atol=1e-7, rtol=0
                        )
                    np.testing.assert_array_equal(z["C_qp_normal_n"][0], z["D_qp_normal_n"][0])
                    self.assertNotIn("A_qp_normal_n", z.files)
                    self.assertNotIn("B_qp_normal_n", z.files)
                    np.testing.assert_array_equal(z["goals"][0], z["goals"][2])
                    np.testing.assert_array_equal(z["motor_world_n"][0, 376], z["motor_world_n"][1, 376])
                    np.testing.assert_array_equal(z["motor_world_n"][2, 376], z["motor_world_n"][3, 376])
                    for w in (1, 3):
                        self.assertGreater(
                            np.max(abs(z["goals"][w, :, :, :2] - z["goals"][0, :, :, :2])), 1.0e-5
                        )
                    report = (dest / "comparison.md").read_text()
                    if xy:
                        self.assertNotIn("E_qp_normal_n", z.files)
                        np.testing.assert_array_equal(z["C_qp_normal_n"][0], z["F_qp_normal_n"][0])
                        for w, baseline in [(4, 0), (5, 2)]:
                            np.testing.assert_array_equal(
                                z["motor_world_n"][w, 376], z["motor_world_n"][baseline, 376]
                            )
                            np.testing.assert_array_equal(
                                z["goals"][w, :, :, 2], z["goals"][baseline, :, :, 2]
                            )
                            shift = z["position"][w, 375:-1, :2] - z["position"][w, 375, :2]
                            target = z["goals"][w, 0, :, :2] + shift[:, None]
                            np.testing.assert_allclose(z["goals"][w, 376:, :, :2], target, atol=1e-6)
                        for text in ("A → E", "C → F", "E → B", "F → D", "E → F", "200 ms"):
                            self.assertIn(text, report)
                        self.assertIn("E_rotation_200ms_deg", row)
                        self.assertIn("F_xy_200ms_mm", row)
                    else:
                        self.assertIn("A → B", report)
                        self.assertIn("C → D", report)
                    for text in ("A → C", "B → D", "수평 이동"):
                        self.assertIn(text, report)
                    return
                self.assertEqual(len(z["arms"]), 3 if conserve else 2)
                self.assertTrue(row["fixed_strict_8"])
                self.assertTrue(row["online_strict_8"])
                np.testing.assert_array_equal(z["qp_first_tick"], np.arange(376, 1301, 5))
                self.assertLessEqual(np.linalg.norm(z["motor_world_n"], axis=-1).max(), 5.00001)
                np.testing.assert_allclose(z["contact_inward"][1, 375, :, 0], [1, -1], atol=1e-4)
                self.assertTrue(np.all(z["qp_normal_n"].sum(1) <= case.loads.sum() + 1e-6))
                if conserve:
                    self.assertTrue(row["conserved_strict_8"])
                    self.assertLessEqual(row["conserved_max_total_deviation_n"], 1.0e-6)
                    np.testing.assert_array_equal(z["conserved_qp_first_tick"], z["qp_first_tick"])
                    np.testing.assert_allclose(
                        z["conserved_qp_normal_n"].sum(1), case.loads.sum(), rtol=0, atol=1.0e-7
                    )
                    self.assertGreater(row["conserved_max_target_change_n"], 0.1)
                    self.assertIn("총합 보존 QP", (dest / "comparison.md").read_text())
            self.assertTrue((dest / "comparison.md").exists())


if __name__ == "__main__":
    unittest.main()
