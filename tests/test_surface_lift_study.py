"""The downstream runner never replaces a G pose or lifts a rejected placement."""

import csv
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import test_surface_lift_prepare as fixtures

from experiments.surface_lift import plan, study
from video_grasps.compare.full import checkpoint, read
from video_grasps.files import digest


class TestStages(unittest.TestCase):
    def test_stage_selection(self):
        jobs = [
            {"case": f"food/{i}", "fingers": 2, "placed": flag}
            for i, flag in enumerate([None, False, True, True, True, True, True, True])
        ]
        keys = [plan.key(j) for j in jobs]
        dots = {
            keys[3]: {"dot_gpu": False},
            keys[4]: {"dot_error": "bad input"},
            **{k: {"dot_gpu": True} for k in keys[5:]},
        }
        hands = {keys[5]: {"hand_cpu": False, "hand_status": "no_clear_start"}, keys[6]: {"hand_error": "x"}}
        self.assertEqual(study._todo(jobs, dots, hands), ([keys[2], keys[4]], keys[6:]))

    def test_missing_placement_is_an_error_only_with_log(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            j = {"case": "spray_bottle/5", "fingers": 2}
            with self.assertRaisesRegex(ValueError, "Missing G"):
                plan.placement(root, j, "config", 0.1)
            log = root / "errors/spray_bottle/5/2f.log"
            log.parent.mkdir(parents=True)
            log.write_text("workspace error")
            record = plan.placement(root, j, "config", 0.1)
            self.assertEqual(record["status"], "upstream_error")
            self.assertIsNone(record["placed"])

    def test_unpaired_replay_is_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = {"case": "box/0", "fingers": 2, "placed": True}
            spec = {"jobs": [job]}
            checkpoint(root / "config.json", spec)
            sha = digest(root / "config.json")
            study.store(root, "dot", dict(job, dot_gpu=True), sha)
            study.store(root, "hand", dict(job, hand_cpu=True), sha)
            self.assertEqual(len(study.restore(root, spec, verify=True)[1]), 1)
            study.store(root, "dot", dict(job, dot_gpu=True, traces="another"), sha)
            with self.assertRaisesRegex(ValueError, "Unpaired hand"):
                study.restore(root, spec, verify=True)

    def test_no_output_for_status(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "absent"
            study.run(study.arguments(["--output", str(root), "--status"]))
            self.assertFalse(root.exists())

    @unittest.skipUnless(fixtures.HAS_ASSETS, "Needs frozen KP and native hand")
    def test_plan_does_not_run_and_detects_changed_placement(self):
        source, g, name, n = fixtures.box(self)
        out = source.parent / "lift"
        args = study.arguments(["--input", str(g), "--output", str(out), "--plan"])
        with (
            patch.object(plan, "baseline", return_value={(name, n): (False, None)}),
            patch.object(study, "hardware", return_value={}),
            patch.object(study, "execute", side_effect=AssertionError("unexpected rollout")),
        ):
            study.run(args)
            self.assertFalse(out.exists())
            (g / "G/pairs" / name / f"{n}f/pose.npz").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Changed DOT checkpoint"):
                study.run(args)

    @unittest.skipUnless(fixtures.HAS_ASSETS and find_spec("mujoco_warp"), "Needs CUDA and frozen KP")
    def test_cuda_and_native_hand_on_a_synthetic_box(self):
        import warp as wp

        if not wp.is_cuda_available():
            self.skipTest("Needs a CUDA device")
        source, g, name, n = fixtures.box(self)
        out = source.parent / "end_to_end"
        flags = ["--output", str(out), "--workers", "1"]
        with patch.object(plan, "baseline", return_value={(name, n): (False, None)}):
            study.run(study.arguments(flags + ["--input", str(g)]))
            spec = read(out / "config.json")
            dot, hand = study.restore(out, spec, verify=True)
            key = name, n
            self.assertTrue(dot[key]["dot_gpu"])
            self.assertEqual(dot[key]["normal_damping"], "lift")
            self.assertEqual(hand[key]["hand_status"], "evaluated")
            self.assertEqual(hand[key]["hand_reference"], "dot_success")
            # Recreate interruption between stages in the temporary synthetic run.
            (out / "completed.json").rename(out / "original_manifest.json")
            plan.entry(out / "hand", hand[key]).rename(out / "original_hand.json")
            with patch.object(study, "_dots", side_effect=AssertionError("Unnecessary DOT rerun")):
                study.run(study.arguments(flags + ["--resume"]))
            resumed_dot, resumed_hand = study.restore(out, spec, verify=True)
            self.assertEqual(resumed_dot, dot)
            self.assertNotEqual(resumed_hand[key]["work"], hand[key]["work"])
            self.assertEqual(resumed_hand[key]["hand_cpu"], hand[key]["hand_cpu"])
            with (out / "comparison.csv").open(encoding="utf-8-sig") as f:
                (row,) = csv.DictReader(f)
                self.assertEqual(row["G_both"], str(hand[key]["hand_cpu"]))
            with patch.object(study, "execute", side_effect=AssertionError("Unnecessary rerun")):
                study.run(study.arguments(flags + ["--resume"]))
                study.run(study.arguments(flags + ["--status"]))
            prepared, _ = study.trial_paths(out, dot[key])
            (prepared / "pose.npz").write_bytes(b"changed pose")
            with self.assertRaisesRegex(ValueError, "Changed dot artifact"):
                study.run(study.arguments(flags + ["--resume", "--plan"]))
