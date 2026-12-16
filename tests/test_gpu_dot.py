"""CPU/GPU agreement and world isolation on small synthetic meshes."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from video_grasps.gpu_lift.pilot import run_cpu
from video_grasps.gpu_lift.runner import best
from video_grasps.gpu_lift.synthetic import cube


class SelectionTest(unittest.TestCase):
    def test_original_load_order_and_failed_diagnostic(self):
        loads = np.array([[2.0, 2.0], [1.0, 1.0]])
        failed = {
            "success": False,
            "lift_command_started": True,
            "best_hold_s": 0.1,
            "peak_matched_rise_m": 0.079,
        }
        self.assertEqual(best([failed, failed], loads), 1)
        self.assertEqual(best([failed, dict(failed, lift_command_started=False)], loads), 0)
        success = dict(failed, success=True)
        self.assertEqual(best([success, success], loads), 0)


@unittest.skipUnless(find_spec("mujoco_warp") and find_spec("warp"), "Optional CUDA installation")
class GpuCubeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import warp as wp

        if not wp.is_cuda_available():
            raise unittest.SkipTest("CUDA not available")

    def test_batched_poses_and_loads(self):
        from video_grasps.gpu_lift.dot import run_many

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = [cube(root / "a"), cube(root / "b")]
            # Reverse the loads, translate the object, and swap the probe order.
            b = cases[1]
            b.loads = b.loads[::-1].copy()
            b.pose[0, 3] = 0.08
            np.save(b.demo.pose_path, b.pose)
            for key in ("point_object", "normal_object"):
                b.targets[key] = b.targets[key][::-1].copy()
            outputs = [root / "first", root / "second"]
            results = run_many(cases, outputs)
            for j, (case, dest, result) in enumerate(zip(cases, outputs, results, strict=True)):
                self.assertEqual(result["batch_worlds"], 4)
                self.assertEqual(result["steps_per_world"], 1300)
                with np.load(dest / "batch.npz") as z:
                    np.testing.assert_allclose(z["position"][:, 0, 0], case.pose[0, 3], atol=1e-6)
                    np.testing.assert_allclose(z["goals"][0, 0], z["centers"], atol=1e-6)
                    self.assertEqual(z["forces"].shape, (2, 1301, 2, 3))
                    self.assertTrue(np.isfinite(z["torque"]).all())
                    for i, trial in enumerate(result["trials"]):
                        cpu = run_cpu(case, i, root / f"cpu-{j}-{i}")
                        self.assertEqual(trial["success"], i != j)
                        self.assertEqual(trial["result"], cpu["result"])
                        self.assertEqual(trial["lift_command_started"], cpu["lift_command_started"])
                        self.assertAlmostEqual(trial["final_hold_s"], cpu["final_hold_s"], places=5)
            with self.assertRaisesRegex(ValueError, "CUDA"):
                run_many(cases, outputs, "cpu")
