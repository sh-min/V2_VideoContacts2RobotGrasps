"""Check N's contact geometry, optimization, replay and pair selection on synthetic data."""

import csv
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import test_gpu_mesh_sites as fixtures
from test_contact_tracking_replay import synthetic_j
from test_contact_tracking_study import _j_archive

from experiments.contact_allocation import plan, solver, study
from experiments.contact_allocation.controller import pad_frames
from experiments.contact_ik.plan import ROOT, entry, key, read
from experiments.contact_tracking import study as k_study
from experiments.dot_pivot import study as m_study
from experiments.lift_support import study as l_study
from video_grasps.compare.inputs import HANDS
from video_grasps.compare.prepare import MODELS
from video_grasps.files import digest


class TestAllocation(unittest.TestCase):
    def test_normal_sign_multiple_contacts_and_no_table(self):
        def contact(g1, g2, direction, mu):
            return SimpleNamespace(
                geom1=g1,
                geom2=g2,
                dim=3,
                frame=np.array([*direction, 0, 0, 0, 0, 0, 0]),
                friction=np.array([mu, mu]),
            )

        data = SimpleNamespace(
            contact=[
                contact(5, 7, [1, 0, 0], 0.7),
                contact(7, 5, [0, -1, 0], 0.6),
                contact(6, 8, [1, 0, 0], 0.2),
                contact(7, 9, [0, 0, -1], 0.8),
            ]
        )

        def force(model, data, j, local):
            local[0] = [3, 4, 10, 2][j]

        with patch("experiments.contact_allocation.controller.mj.mj_contactForce", side_effect=force):
            valid, normals, mu = pad_frames(
                None, data, {7}, {5: 0, 6: 1, 9: 2}, np.array([True, False, True])
            )
        np.testing.assert_array_equal(valid, [True, False, True])
        np.testing.assert_allclose(normals, [[0.6, 0.8, 0], [0, 0, 0], [0, 0, 1]])
        np.testing.assert_allclose(mu, [0.6, 0, 0.8])

    def test_missing_third_pad_force_and_moment_are_shared(self):
        # Two pads must provide a missing third pad's upward contribution as well.
        arms = np.array([[-0.05, 0, 0], [0.05, 0, 0]])
        prior = np.array([[1.0, 0, 0.25], [-1.0, 0, 0.25]])
        normals = np.array([[1.0, 0, 0], [-1.0, 0, 0]])
        for moment in (0.0, 0.01, -0.01):
            goal = np.array([0.0, 0, 1.0, 0, moment, 0])
            forces, _ = solver.allocate(
                arms,
                normals,
                np.array([0.8, 0.8]),
                goal,
                prior,
                prior,
                np.eye(6),
                np.zeros(6),
                np.tile([-10.0, 10.0], (6, 1)),
                0.05,
            )
            self.assertGreater(forces[:, 2].sum(), 0.95)
            achieved = np.cross(arms, forces).sum(axis=0)
            np.testing.assert_allclose(achieved, goal[3:], atol=0.001)
            np.testing.assert_allclose(
                solver.wrench_matrix(arms) @ forces.ravel(), np.r_[forces.sum(axis=0), achieved], atol=1e-12
            )

    def test_unilateral_friction_and_available_motor_effort(self):
        def solve(goal, base=0, mu=0.45):
            return solver.allocate(
                np.zeros((1, 3)),
                np.array([[0.0, 0.0, 1.0]]),
                np.array([mu]),
                np.r_[goal, np.zeros(3)],
                np.zeros((1, 3)),
                np.zeros((1, 3)),
                np.array([[0.0, 0.0, 0.1]]),
                np.array([base]),
                np.array([[-0.4, 0.4]]),
                0.04,
            )[0][0]

        np.testing.assert_allclose(solve([0, 0, -1]), 0.0, atol=1e-8)
        self.assertAlmostEqual(solve([0, 0, 6], 0.38)[2], 0.2, places=7)
        self.assertAlmostEqual(solve([0, 0, 6])[2], 2.5, places=7)
        f = solve([10, 2, 5])
        self.assertLessEqual(np.linalg.norm(f), 2.5 + 1e-9)
        self.assertLessEqual(np.linalg.norm(f[:2]), 0.45 * f[2] + 1e-8)
        empty, iterations = solver.allocate(
            np.empty((0, 3)), None, None, None, None, None, None, None, None, None
        )
        self.assertEqual((empty.shape, iterations), ((0, 3), 0))

    def test_common_group_uses_strict_threshold_on_every_arm(self):
        rows = []
        for n in range(2, 6):
            row = {"case": "cube/0", "fingers": n, **{a: {"peak_cm": 0.09, "success": False} for a in "JKLM"}}
            if n != 2:
                row["JKLM"[n - 3]]["peak_cm"] = 0.1
            rows.append(row)
        args = study.arguments(["--scope", "common", "--plan"])
        cfg = {"jobs": rows, "failed": 4}
        with patch.object(plan, "verify_archive", return_value={key(r): r for r in rows}):
            self.assertEqual(plan.select(args, cfg), rows[:1])
            args.scope = "failures"
            self.assertEqual(plan.select(args, cfg), rows)

    @unittest.skipUnless((ROOT / "runs/attention_full/models/wrench_0.pt").is_file(), "Needs frozen KP")
    @unittest.skipUnless((MODELS / HANDS[3]).is_dir(), "Needs native hand")
    @patch.dict(os.environ, CGR_MODEL_DIR=str(MODELS))
    def test_synthetic_pipeline_and_resume(self):
        box = fixtures.TestMeshSites()
        box.setUp()
        self.addCleanup(box.doCleanups)
        source, row = synthetic_j(box, 3)
        _j_archive(source, [row])
        k_root, l_root, m_root, root = [box.work / n for n in "KLMN"]

        def run(module, src, dst, *extra):
            module.run(
                module.arguments(["--input", str(src), "--output", str(dst), "--workers", "1", *extra])
            )

        run(k_study, source, k_root)
        run(l_study, source, l_root, "--comparison", str(k_root))
        run(m_study, l_root, m_root)
        frozen = {p: digest(p) for d in (source, k_root, l_root, m_root) for p in d.rglob("*") if p.is_file()}
        run(study, m_root, root, "--plan")
        self.assertFalse(root.exists())
        run(study, m_root, root)
        result = read(entry(root, row))
        self.assertEqual(result["status"], "evaluated")
        self.assertIn("planned_force_error_n", result["N"])
        self.assertIn("pad_up_ratio", result["M"])
        m = read(entry(m_root, row))
        native = root / result["work"] / "native.npz"
        with np.load(native) as z, np.load(m_root / m["work"] / "native.npz") as old:
            for name in ("phase", "time_s", "dot_sample", "finger_names"):
                np.testing.assert_array_equal(z[name], old[name])
            t = np.flatnonzero(z["phase"] == "squeeze")[0]
            np.testing.assert_array_equal(z["qpos"][: t + 1], old["qpos"][: t + 1])
            active = z["N_active"]
            allocated = z["N_allocated_world_n"]
            np.testing.assert_array_equal(allocated[~active], 0.0)
            np.testing.assert_array_equal(z["N_seek_world_n"][active], 0.0)
            self.assertLessEqual(np.linalg.norm(allocated, axis=-1).max(), 2.5 + 1e-8)
            np.testing.assert_allclose(
                (z["N_base_effort"] + z["N_contact_effort"])[:-1], z["motor_command"][1:], rtol=0, atol=1e-8
            )
        with (root / "comparison.csv").open(encoding="utf-8-sig") as stream:
            self.assertEqual(next(csv.DictReader(stream))["N_success"], str(result["N"]["success"]))
        before = digest(native)
        with patch.object(study, "ProcessPoolExecutor", side_effect=AssertionError("rerun")):
            run(study, m_root, root, "--resume")
            run(study, m_root, root, "--resume", "--plan")
            run(study, m_root, root, "--status")
        self.assertEqual(before, digest(native))
        self.assertTrue(all(digest(p) == sha for p, sha in frozen.items()))
        native.write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "Changed N files"):
            run(study, m_root, root, "--resume", "--plan")
