"""Synthetic distance checks and archive accounting. No HRDexDB trial is run."""

import contextlib
import csv
import io
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mujoco as mj
import numpy as np

from experiments.lift_distance import ARMS, METHOD, SETTINGS, report, schedules
from experiments.lift_distance import __main__ as cli
from video_grasps.gpu_lift.synthetic import cube


class Scoring(unittest.TestCase):
    def test_air_and_contact_are_distinct_and_ignore_padding(self):
        b = {
            "weight_n": 1.0,
            "time_s": np.arange(1801) * 0.002,
            "lift": [1],
            "phases": np.array(
                [["settle"] * 151 + ["squeeze"] * 225 + ["lift"] * 500 + ["hold"] * 425 + ["padding"] * 500]
            ),
            "bottom": np.zeros((1, 1801)),
            "conditions": np.zeros((1, 1801, 3)),
            "matched": np.zeros((1, 1801, 2)),
        }
        ix = report.samples(b, 0, SETTINGS[0])
        np.testing.assert_array_equal(ix, np.r_[375, 1100:1301])
        b["bottom"][0, 1100:1301] = 0.09
        b["conditions"][0, 1100:1301, 1] = 1
        b["matched"][0, 1100:1301] = 1
        top = np.r_[0.12, np.full(201, 0.21)]

        def score():
            return report.score(b, 0, ix, top, top)

        self.assertTrue(score()["strict_8"])
        self.assertTrue(score()["top8_air_strict"])
        b["matched"][0, 1100, 0] = 0
        self.assertFalse(score()["strict_8"])
        self.assertFalse(score()["top8_air_strict"])
        self.assertTrue(score()["top8_air"])
        b["conditions"][0, 1300, 0] = 0.001
        self.assertFalse(score()["top8_air"])
        b["conditions"][0, 1300, 0] = 0
        b["bottom"][0, 1250] = 0
        self.assertFalse(score()["top8_air"])
        b["lift"][0] = 0
        self.assertFalse(score()["started"])

    def test_pending_is_not_a_failure(self):
        job = {"case": "item/0", "fingers": 3, "work": "reference", "baseline": {"strict_8": True}}
        cfg = {"jobs": [job], "fixed": [{"case": "item/1", "fingers": 3, "status": "no_launch"}]}
        pending, fixed = report.make_rows(cfg, {})
        self.assertNotIn("Q15_strict_8", pending)
        self.assertFalse(fixed["Q15_strict_8"])
        with contextlib.redirect_stdout(io.StringIO()) as log:
            report.summarize(None, cfg, {})
        self.assertIn("Partial results", log.getvalue())


@unittest.skipUnless(find_spec("mujoco_warp") and find_spec("warp"), "Requires Warp")
class DistanceGPU(unittest.TestCase):
    def test_speed_and_windows(self):
        timeline, phases, gate = schedules(0.002)
        self.assertEqual(gate, 375)
        for w, s in enumerate(SETTINGS):
            np.testing.assert_array_equal(timeline[w, :376], timeline[0, :376])
            self.assertAlmostEqual(timeline[w, :, 2].max(), 0.15)
            self.assertEqual((phases[w] == "hold").sum(), 425)
            self.assertAlmostEqual(timeline[w, phases[w] == "hold", 1].max(), s.commanded_lift_m)
            self.assertEqual((phases[w] == "padding").sum(), 500 - w * 250)

    def test_cli_synthetic_cube_resume_and_integrity(self):
        import warp as wp

        from experiments.settle_first import isolated
        from experiments.settle_first.gpu import rollout

        wp.config.quiet = True
        if not wp.is_cuda_available():
            self.skipTest("Needs CUDA")
        with TemporaryDirectory() as tmp, wp.ScopedDevice("cuda:0"):
            case = cube(Path(tmp) / "cube")
            history, warm = isolated.run(case, mj.MjModel.from_xml_path(str(case.xml)))
            case.pose = isolated.poses(history[-1:])[0]
            loads = np.full(2, 2.1)
            state = (history, warm)
            ref = rollout(case, np.stack([loads] * 2), state)
            job = {"case": "cube/0", "fingers": 2, "work": "old", "baseline": {"strict_8": True}}
            cfg = {
                "arms": list(ARMS),
                "method": METHOD,
                "jobs": [job],
                "fixed": [{"case": "cube/1", "fingers": 2, "status": "table_blocked"}],
            }
            out = Path(tmp) / "output"
            args = ["--output", str(out)]
            with (
                patch.object(cli, "plan", return_value=cfg),
                patch.object(cli, "inputs", return_value=(case, loads, state, ref)) as loader,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                cli.main([*args, "--plan"])
                self.assertFalse(out.exists())
                cli.main(args)
                cli.main([*args, "--resume"])
                cli.main([*args, "--status"])
                loader.assert_called_once()
            _, done = cli.restore(out, True)
            result = done[("cube/0", 2)]
            for tag, setting in zip(ARMS, SETTINGS):
                self.assertTrue(result[tag + "_strict_8"])
                self.assertAlmostEqual(
                    result[tag + "_final_min_cm"], setting.commanded_lift_m * 100, delta=0.6
                )
                self.assertAlmostEqual(
                    result[tag + "_min_top_rise_cm"], setting.commanded_lift_m * 100, delta=0.6
                )
            self.assertIn("1/2 (50.0%)", (out / "comparison.md").read_text())
            with (out / "comparison.csv").open(encoding="utf-8-sig") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 2)
            path = out / result["work"] / "batch.npz"
            with np.load(path, allow_pickle=False) as b:
                np.testing.assert_array_equal(b["eval_indices"][:, -1], [1300, 1550, 1800])
                np.testing.assert_array_equal(b["initial_loads_n"], np.stack([loads] * 3))
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Modified trajectory"):
                cli.restore(out, True)
