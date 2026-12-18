"""Small deterministic force histories and a synthetic mesh. No dataset rollouts."""

import contextlib
import io
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from experiments.dot_seating import ARMS, MU
from experiments.dot_seating import __main__ as cli
from experiments.dot_seating.cohort import METHOD, select
from experiments.dot_seating.report import evaluate
from video_grasps.gpu_lift.synthetic import cube


def history():
    return {
        "arms": np.array(ARMS),
        "phases": np.array(["settle"] * 151 + ["squeeze"] * 225 + ["lift"]),
        "time_s": np.arange(377) * 0.002,
        "weight_n": np.array(1.0),
        "lift": np.zeros(4, dtype=int),
        "dot_object_mu": np.array(MU),
        "normal": np.zeros((4, 377, 3)),
        "matched": np.zeros((4, 377, 3)),
        "conditions": np.zeros((4, 377, 3)),
    }


class SeatingTests(unittest.TestCase):
    def test_select_uses_raw_force_at_gate_and_only_squeeze_for_history(self):
        b = history()
        b["normal"][0, 150, 0] = 1
        b["normal"][0, 151, 1] = 1
        b["normal"][0, 375, 2] = 1e-7
        b["normal"][0, 376, :] = 1
        job = {"fingers": 3}
        self.assertEqual(select(job, b), {"missing": [0, 1], "never": [0]})
        b["normal"][0, 375, :] = 0.01
        self.assertIsNone(select(job, b))

    def test_raw_contact_is_distinct_from_load_and_site_match(self):
        b = history()
        b["normal"][:, 375] = [[0, 0.5, 0.1], [0.001, 0.5, 0.1], [0.1, 0.5, 0], [0.1, 0.5, 0.1]]
        b["matched"][:, 375] = b["normal"][:, 375]
        b["matched"][3, 375, 0] = 0
        row = evaluate({"fingers": 3, "missing": [0]}, b)
        self.assertTrue(row["A_same_missing"])
        self.assertTrue(row["align_zero_free"])
        self.assertFalse(row["align_normal_ok"])
        self.assertEqual(row["gap_new_zero"], 1)
        self.assertEqual(row["gap_recovered_at_site"], 1)
        self.assertTrue(row["both_normal_ok"])
        self.assertFalse(row["both_matched_ok"])
        self.assertEqual(row["both_recovered_at_site"], 0)


@unittest.skipUnless(find_spec("mujoco_warp") and find_spec("warp"), "CUDA environment")
class CudaTests(unittest.TestCase):
    def setUp(self):
        import warp as wp

        wp.config.quiet = True
        if not wp.is_cuda_available():
            self.skipTest("CUDA unavailable")

    def test_same_reset_and_bounded_causal_squeeze(self):
        import warp as wp

        from experiments.dot_seating.gpu import rollout

        with TemporaryDirectory() as temp, wp.ScopedDevice("cuda:0"):
            case = cube(Path(temp) / "cube")
            case.loads = case.loads[1:]
            batch = rollout(case)
            self.assertTrue(batch["lift"].all())
            self.assertTrue((batch["matched"][:, 375] > 0.05).all())
            forces = batch["gap_correction_n"]
            high = batch["normal"][:, :-1] >= 0.05
            self.assertFalse(forces[:, 1:][high].any())
            step = np.linalg.norm(np.diff(batch["goals"][:, :376], axis=1), axis=-1)
            self.assertLessEqual(float(step.max()), 0.0003001)
            self.assertFalse(forces[:2].any())
            self.assertFalse(forces[:, 376:].any())
            self.assertLessEqual(float(np.linalg.norm(forces, axis=-1).max()), 1.20001)

    def test_cube_moves_below_initial_sites_and_cli_resumes(self):
        with TemporaryDirectory() as temp:
            root = Path(temp) / "run"
            case = cube(Path(temp) / "cube")
            case.pose[2, 3] += 0.027
            case.loads = np.full((1, 2), 0.15)
            case.report = {"weight_n": 0.12 * 9.81}
            job = {"case": "cube/0", "fingers": 2, "missing": [0, 1], "never": [0, 1]}
            cfg = {"method": METHOD, "arms": list(ARMS), "jobs": [job]}
            opts = ["--output", str(root)]
            with (
                patch.object(cli, "plan", return_value=cfg),
                patch.object(cli, "prepared", return_value=case) as loader,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                cli.main([*opts, "--plan"])
                self.assertFalse(root.exists())
                cli.main(opts)
                cli.main([*opts, "--status"])
                cli.main([*opts, "--resume"])
                loader.assert_called_once()
            _, done = cli.restore(root, True)
            row = done[("cube/0", 2)]
            self.assertEqual(row["A_zero_tips"], 2)
            self.assertFalse(row["A_started"])
            for tag in ("align", "both"):
                self.assertTrue(row[tag + "_matched_20ms"])
                self.assertTrue(row[tag + "_started"])
                self.assertEqual(row[tag + "_recovered_at_site"], 2)
            self.assertTrue((root / "comparison.md").exists())
            self.assertTrue((root / "comparison.csv").exists())
            trace = root / row["work"] / "batch.npz"
            with np.load(trace) as z:
                self.assertGreater(float(np.abs(z["gap_correction_n"][2:]).max()), 0)
                self.assertLessEqual(float(np.linalg.norm(z["motor_world_n"], axis=-1).max()), 5.00001)
            trace.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Modified trajectory"):
                cli.restore(root, True)
