"""A planned hand lift has no input from any measured DOT trajectory."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import test_surface_lift_prepare as fixtures

from experiments.direct_hand import replay, study
from experiments.direct_hand.report import records
from video_grasps.compare.full import read


class DirectTests(unittest.TestCase):
    def test_planned_frame_and_ramp(self):
        pose = np.eye(4)
        pose[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        case = SimpleNamespace(
            pose=pose,
            n=2,
            loads=np.array([[1, 1]]),
            targets={
                "normal_object": np.array([[-1, 0, 0], [1, 0, 0]]),
                "point_object": np.array([[-0.03, 0, 0], [0.03, 0, 0]]),
            },
            report={"force_qp": {"predicted_forces_world_n": [[0, 1, 0.4], [0, -1, 0.4]]}},
        )
        rec, moment = replay.planned_targets(case, np.zeros(3))
        self.assertEqual(len(rec.time), 1601)
        np.testing.assert_allclose(rec.force_object[-1], [[1, 0, 0.4], [-1, 0, 0.4]])
        np.testing.assert_allclose(moment, 0, atol=1e-12)
        np.testing.assert_allclose(rec.force_object[rec.phases == "approach"], 0)
        self.assertAlmostEqual(rec.wrist_rise[-1], 0.10)
        case.loads[0, 0] = 2
        with self.assertRaisesRegex(ValueError, "finger order"):
            replay.planned_targets(case, np.zeros(3))

    def test_groups_separate_unknown_failures_and_prior_outcomes(self):
        jobs = [
            {"case": f"box/{i}", "fingers": 2, "placed": v, "balanced": False, "mass_kg": 0.1, "status": "g"}
            for i, v in enumerate([True, True, True, False, None])
        ]
        previous = {
            f"box/{i}/2f": {"prior_dot": label} for i, label in enumerate(["failed", "success", "error"])
        }
        done = {(f"box/{i}", 2): {"hand_status": "evaluated", "hand_cpu": True} for i in range(3)}
        rows = list(records({"jobs": jobs, "previous": previous}, done))
        self.assertEqual([r["stage"] for r in rows], ["evaluated"] * 3 + ["unplaced", "upstream_error"])

    @unittest.skipUnless(fixtures.HAS_ASSETS, "Requires configured hand models and frozen KP")
    def test_hand_after_failed_dot_and_no_dot_trace(self):
        source, g, name, n = fixtures.box(self)
        out = source.parent / "direct"
        flags = ["--input", str(g), "--output", str(out), "--workers", "1"]
        labels = {f"{name}/{n}f": {"prior_dot": "failed", "prior_hand": None}}
        with (
            patch.object(study.source_plan, "baseline", return_value={(name, n): (False, None)}),
            patch.object(study, "comparison", return_value=labels),
        ):
            study.run(study.arguments(flags + ["--plan"]))
            self.assertFalse(out.exists())
            study.run(study.arguments(flags))
            spec = read(out / "config.json")
            row = study.restore(out, spec, True)[name, n]
            self.assertEqual(row["hand_status"], "evaluated")
            self.assertEqual(row["hand_reference"], "planned_qp_3d")
            self.assertIn("기존 DOT 실패", (out / "comparison.md").read_text())
            path = out / row["work"]
            self.assertFalse((path / "dot").exists())
            with np.load(path / "native.npz") as z:
                self.assertEqual(len(z["qpos"]), 1601)
                self.assertEqual(str(z["reference"]), replay.REFERENCE)
                self.assertGreater(float(z["target_world_n"][-1, :, 2].sum()), 0)
                self.assertIn("hand_force_world_n", z)
            with patch.object(study, "execute", side_effect=AssertionError("unnecessary rerun")):
                study.run(study.arguments(flags + ["--resume"]))
            (path / "pose.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed hand result"):
                study.run(study.arguments(flags + ["--resume", "--plan"]))
