"""Synthetic bodies only. Exercise the CUDA handoff and the archived G adapter."""

import contextlib
import io
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mujoco as mj
import numpy as np
import test_surface_lift_prepare as fixtures
from scipy.spatial.transform import Rotation

from experiments.settle_first import ARMS, placement, report
from experiments.settle_first import __main__ as cli
from experiments.surface_lift import prepare
from video_grasps.gpu_lift.synthetic import cube


class ReportTests(unittest.TestCase):
    def test_blocked_placement_kept_and_no_false_success(self):
        batch = {
            "arms": np.array(["A"]),
            "phases": np.array(["settle"] * 151 + ["squeeze"] * 225),
            "time_s": np.arange(376) * 0.002,
            "weight_n": np.array(1.0),
            "lift": np.zeros(1),
            "matched": np.zeros((1, 376, 2)),
            "normal": np.zeros((1, 376, 2)),
        }
        info = {
            "table_clear": False,
            "hand": {"passed": False, "failed": ["table"], "table_mm": 5.0, "max_pad_mm": 0.2},
        }
        job = {"fingers": 2, "missing": [0]}
        row = report.evaluate(job, batch, info)
        for tag in ARMS[1:]:
            self.assertEqual(row[tag + "_status"], "table_blocked")
            self.assertFalse(row[tag + "_strict_8"])
            self.assertFalse(row[tag + "_started"])
        self.assertEqual(row["status"], "ok")

    @unittest.skipUnless(fixtures.HAS_ASSETS, "Synthetic native scene")
    def test_rigid_pose_transfer_preserves_body_local_sites(self):
        case = fixture(self)
        pose = case.pose.copy()
        pose[:3, :3] = Rotation.from_euler("z", 55, degrees=True).as_matrix() @ pose[:3, :3]
        pose[:3, 3] += [0.015, 0.026, 0.010]
        moved = placement.moved_case(case, pose)
        check = placement.hand_check(case, moved, mj.MjModel.from_xml_path(str(case.xml)))
        self.assertTrue(check["passed"], check)
        with np.load(case.folder / "pose.npz") as old:
            np.testing.assert_allclose(
                np.linalg.solve(pose, check["wrist"]), np.linalg.solve(case.pose, old["wrist"]), atol=1e-8
            )
            np.testing.assert_allclose(check["controls"], old["controls"], atol=1e-8)
            np.testing.assert_array_equal(case.pose, old["reference_pose"])
        np.testing.assert_allclose(placement.local_centers(case), placement.local_centers(moved))


def fixture(test):
    source, scene, name, n = fixtures.box(test)
    (item,) = prepare.iter_surface(source, scene, source.parent / "batch_test", [name], pending={(name, n)})
    test.assertEqual(item[3], "ready")
    return prepare.load_prepared(item[2].folder, name, n)


@unittest.skipUnless(find_spec("mujoco_warp") and find_spec("warp"), "Requires Warp")
class GPUChecks(unittest.TestCase):
    def setUp(self):
        import warp as wp

        wp.config.quiet = True
        if not wp.is_cuda_available():
            self.skipTest("Needs CUDA")
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(wp.ScopedDevice("cuda:0"))

    def test_falling_cube_has_no_dot_before_insertion(self):
        from experiments.settle_first import gpu, isolated

        with TemporaryDirectory() as tmp:
            c = cube(Path(tmp) / "cube")
            c.pose[2, 3] += 0.027
            model = mj.MjModel.from_xml_path(str(c.xml))
            h, w = isolated.run(c, model)
            self.assertEqual(h.shape, (151, 14))
            self.assertLess(h[20, 9], -0.3)
            self.assertGreater(h[-1, 13], 1.0)
            a = gpu.rollout(c, np.full((1, 2), 0.15))
            c.pose = isolated.poses(h[-1:])[0]
            pq = gpu.rollout(c, np.array([[0.15, 0.15], [2.1, 2.1]]), (h, w))
            batch = gpu.merge(a, pq)
            self.assertEqual(batch["arms"].tolist(), list(ARMS))
            self.assertFalse(batch["dot_present"][1:, :150].any())
            self.assertFalse(batch["normal"][1:, :150].any())
            self.assertTrue(batch["dot_present"][1:, 150:].all())
            np.testing.assert_allclose(batch["position"][1, :151], h[:, :3], atol=1e-7)
            np.testing.assert_allclose(batch["conditions"][1, :150, 0], h[:150, 13])
            np.testing.assert_allclose(batch["insert_qvel"][2, :6], h[-1, 7:13])
            np.testing.assert_allclose(batch["bottom"][:, 0], 0.027, atol=1e-6)
            self.assertEqual(batch["lift"].tolist(), [0, 1, 1])
            self.assertTrue((batch["normal"][0, 375] == 0).all())
            self.assertTrue((batch["matched"][1:, 375] >= 0.05).all())
            self.assertAlmostEqual(float(batch["time_s"][375]), 0.75)

    @unittest.skipUnless(fixtures.HAS_ASSETS, "Synthetic native scene")
    def test_complete_cli_and_resume_with_synthetic_g(self):
        c = fixture(self)
        job = {"case": c.name, "fingers": c.n, "missing": [1], "old_started": False, "old_success": False}
        cfg = {"method": cli.METHOD, "arms": list(ARMS), "jobs": [job], "all": False}
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            args = ["--output", str(root)]
            with (
                patch.object(cli, "prepared", return_value=c) as loader,
                patch.object(cli, "plan", return_value=cfg),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                cli.main([*args, "--plan"])
                self.assertFalse(root.exists())
                cli.main(args)
                cli.main([*args, "--resume"])
                cli.main([*args, "--status"])
                loader.assert_called_once()
            _, done = cli.restore(root, True)
            row = done[(c.name, c.n)]
            self.assertTrue(row["hand_ok"])
            self.assertTrue(row["table_clear"])
            self.assertTrue((root / row["work"] / "placement.json").is_file())
            self.assertIn("A → Q", (root / "comparison.md").read_text())
            path = root / row["work"] / "batch.npz"
            cache = cli.resume_prefixes(root, [job, {**job, "fingers": 3}], done)
            cached, _ = cache[(c.name, c.fingerprint, c.pose.tobytes())]
            with np.load(path) as b:
                np.testing.assert_array_equal(cached, b["free_state"])
                np.testing.assert_array_equal(b["initial_loads_n"][:2], np.repeat(c.loads, 2, axis=0))
                np.testing.assert_array_equal(b["point_object"], c.targets["point_object"])
                np.testing.assert_allclose(
                    b["initial_loads_n"][2],
                    placement.command(
                        placement.moved_case(c, b["settled_pose"]), mj.MjModel.from_xml_path(str(c.xml))
                    )[0],
                )
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Modified trajectory"):
                cli.restore(root, True)
