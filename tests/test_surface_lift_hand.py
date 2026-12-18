"""Transfer a measured synthetic box trace to G's exact verified hand pose."""

import json
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import test_surface_lift_prepare as fixtures

from experiments.surface_lift import hand, prepare
from video_grasps.compare.full import checkpoint, read
from video_grasps.files import digest, save_npz
from video_grasps.gpu_lift.pilot import run_cpu


def _record(case, root):
    """Record with CPU MuJoCo and serialize in the one-world GPU trace layout."""
    demo = SimpleNamespace(
        folder=case.folder, pose_path=case.folder.parent / "reference_pose.npy", vertices=case.vertices
    )
    trial = run_cpu(replace(case, demo=demo), 0, root / "cpu", normal_damping="lift")
    if not trial["success"]:
        raise ValueError("Expected a synthetic DOT lift")
    gpu = root / "gpu"
    with np.load(root / "cpu/episode.npz") as trace:
        save_npz(
            gpu / "batch.npz",
            {
                "pose": case.pose,
                "loads": case.loads,
                "centers": case.demo.world(case.targets["aligned_centers_object_m"]),
                "time_s": trace["time_s"],
                "phases": trace["phase"],
                "position": trace["object_position_world_m"][None],
                "rotation": trace["object_rotation_world"][None],
                "goals": trace["probe_goal_world_m"][None],
                "forces": trace["contact_force_on_object_world_n"][None],
                "torque": trace["contact_moment_on_object_world_nm"][None],
                "lift": [True],
            },
        )
    checkpoint(
        gpu / "summary.json",
        {
            "targets_sha256": digest(case.folder / "targets.npz"),
            "physical_object_sha256": case.fingerprint,
            "weight_n": case.report["weight_n"],
            "object_mass_kg": case.report["object_mass_kg"],
            "timestep_s": 0.002,
            "normal_damping": "lift",
            "trials": [dict(trial, command_n=case.loads[0].tolist())],
        },
    )
    return gpu


@unittest.skipUnless(fixtures.HAS_ASSETS, "Needs frozen KP weights and native hand assets")
class TestSurfaceLiftHand(unittest.TestCase):
    def setUp(self):
        source, placement, name, n = fixtures.box(self)
        self.root = source.parent
        self.source = placement / "G/pairs" / name / f"{n}f"
        (item,) = prepare.iter_surface(
            source, placement, self.root / "batch_test", [name], pending={(name, n)}
        )
        self.assertEqual(item[3], "ready")
        self.case = prepare.load_prepared(item[2].folder, name, n)
        self.gpu = _record(self.case, self.root)
        self.work = self.root / "replay"
        self.work.mkdir()

    def replay(self):
        return hand.replay(self.case, self.source, self.gpu, self.work)

    def test_measured_forces_and_frozen_closed_pose(self):
        before = {p: digest(p) for p in self.root.rglob("*") if p.is_file()}
        with (
            patch("video_grasps.compare.fit.solve", side_effect=AssertionError("Refit closed pose")),
            patch("experiments.contact_ik.solver.solve", side_effect=AssertionError("Refit closed pose")),
        ):
            result = self.replay()
        self.assertEqual(result["hand_status"], "evaluated")
        self.assertEqual(result["hand_reference"], "dot_success")
        self.assertIs(type(result["hand_cpu"]), bool)
        self.assertEqual(result["missing_at_lift"], result["pre_count"] < self.case.n)
        json.dumps(result, allow_nan=False)
        folder = self.work / "reference" / self.case.name / "2f"
        with np.load(self.source / "pose.npz") as other, np.load(folder / "fit.npz") as fit:
            for key in ("wrist", "controls"):
                np.testing.assert_array_equal(fit[key], other[key])
            self.assertLess(fit["opened"][0], fit["controls"][0])
        with np.load(self.root / "cpu/episode.npz") as dot, np.load(folder / "dot/episode.npz") as hand_input:
            for key in (
                "point_object",
                "normal_object",
                "contact_force_on_object_world_n",
                "contact_moment_on_object_world_nm",
            ):
                np.testing.assert_array_equal(hand_input[key], dot[key])
        with np.load(self.work / result["hand_trace"]) as native:
            self.assertEqual(len(native["time_s"]), 1601)
        self.assertEqual(before, {p: digest(p) for p in before})
        with self.assertRaisesRegex(ValueError, "empty"):
            self.replay()

    def test_obstructed_approach_records_non_success_without_hand_motion(self):
        with patch.object(hand, "_approach", return_value=None), patch.object(hand, "run_hand") as sim:
            result = self.replay()
        sim.assert_not_called()
        self.assertEqual(result["hand_status"], "no_clear_start")
        self.assertIs(result["hand_cpu"], False)
        self.assertIsNone(result["pre_count"])
        self.assertIsNone(result["hand_peak_cm"])

    def test_reject_failed_lift_and_changed_pose(self):
        summary = read(self.gpu / "summary.json")
        summary["trials"][0]["success"] = False
        checkpoint(self.gpu / "summary.json", summary)
        with self.assertRaisesRegex(ValueError, "successful"):
            self.replay()
        (self.case.folder / "pose.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "pose.npz"):
            self.replay()
        self.assertFalse(list(self.work.iterdir()))
