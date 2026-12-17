"""Synthetic checks for the hand-only K replay. No human recordings are used."""

import os
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import test_contact_ik_replay as j_cases
import test_gpu_mesh_sites as fixtures
from scipy.spatial.transform import Rotation

from experiments.contact_ik import replay as j_replay
from experiments.contact_ik.metrics import measure
from experiments.contact_tracking import replay
from experiments.contact_tracking.controller import TrackingController
from video_grasps.compare.full import checkpoint, read
from video_grasps.compare.inputs import HANDS
from video_grasps.compare.prepare import MODELS, ROOT
from video_grasps.files import digest


def synthetic_j(box, n=2):
    """Generate J on a two-piece cube, moving the fitted hand aside to force a hand failure."""
    original, base = j_cases.synthetic_source(box, n)
    source = box.work / "J"
    work = source / "batch_test" / base["case"] / f"{n}f"
    work.mkdir(parents=True)

    def offset(model, demo, binding, targets, initial):
        wrist, start = initial.wrist.copy(), initial.start_wrist.copy()
        wrist[0, 3] += 0.1
        start[0, 3] += 0.1
        return replace(initial, wrist=wrist, start_wrist=start)

    with patch("experiments.contact_ik.solver.solve", side_effect=offset):
        metrics, fit, native = j_replay.replay(original, base, work)
    measured = measure(fit, native, base["weight_n"])
    row = {
        "case": base["case"],
        "fingers": n,
        "object_mass_kg": base["object_mass_kg"],
        "status": "evaluated",
        "work": str(work.relative_to(source)),
        "files": {str(p.relative_to(source)): digest(p) for p in (fit, native)},
        "J": dict(
            measured, tip_clipped=metrics["tip_clipped"], saturation_frames=metrics["saturation_frames"]
        ),
    }
    pair = source / "pairs" / row["case"] / f"{n}f.json"
    pair.parent.mkdir(parents=True)
    checkpoint(pair, row)
    return source, row


class TestTrackingReplay(unittest.TestCase):
    def test_rejects_mismatched_work(self):
        for work in ("batch_0/cube/1/2f", "../cube/0/2f", "batch_1/cube/0/5f"):
            with self.subTest(work=work), self.assertRaisesRegex(ValueError, "Mismatched J"):
                replay.input_paths(ROOT, {"case": "cube/0", "fingers": 2, "work": work})

    @unittest.skipUnless((ROOT / "runs/attention_full/models/wrench_0.pt").is_file(), "Needs frozen KP")
    @unittest.skipUnless((MODELS / HANDS[2]).is_dir(), "Needs native gripper model")
    @patch.dict(os.environ, CGR_MODEL_DIR=str(MODELS))
    def test_hand_only_replay(self):
        box = fixtures.TestMeshSites()
        box.setUp()
        self.addCleanup(box.doCleanups)
        source, row = synthetic_j(box)
        self.assertFalse(row["J"]["success"])
        self.assertTrue(row["J"]["missing_pre"])
        paths = replay.input_paths(source, row)
        self.assertIn("linkage", paths)
        hashes = {k: digest(p) for k, p in paths.items()}
        # K must remain executable even if the I tree has been moved.
        (box.work / "I").rename(box.work / "hidden")
        work = box.work / "K"
        work.mkdir()
        created = []

        def track(*args, **kwargs):
            created.append(TrackingController(*args, **kwargs))
            return created[-1]

        with (
            patch("experiments.contact_ik.solver.solve", side_effect=AssertionError("Unexpected refit")),
            patch("experiments.contact_tracking.controller.TrackingController", side_effect=track),
        ):
            report, native = replay.replay(source, row, work)
        self.assertEqual(len(created), 1)
        self.assertEqual(created[0].control_dt, 0.002)
        self.assertEqual(created[0].posture.alpha, 0.25)
        self.assertEqual(native, work / "native.npz")
        self.assertEqual(report, read(work / "metrics.json"))
        self.assertEqual({k: digest(p) for k, p in paths.items()}, hashes)
        self.assertEqual(report["reference"], "dot_success")
        measured = measure(paths["fit"], native, read(paths["summary"])["weight_n"])
        self.assertEqual(report["physical_success"], measured["success"])
        with np.load(paths["native"]) as old, np.load(native) as new, np.load(paths["targets"]) as targets:
            for field in ("time_s", "phase", "dot_sample", "finger_names", "reference"):
                np.testing.assert_array_equal(old[field], new[field])
            self.assertNotIn("requested_tip_n", new)
            for key, tail in {
                "K_target_world_m": (2, 3),
                "K_tip_error_world_m": (2, 3),
                "K_pos_force_world_n": (2, 3),
                "K_pos_weight": (2,),
                "K_wrist_delta_m": (3,),
                "K_wrist_rotvec": (3,),
            }.items():
                self.assertEqual(new[key].shape, (1601, *tail))
                self.assertTrue(np.isfinite(new[key]).all())
            self.assertGreater(np.max(np.abs(new["K_pos_force_world_n"])), 0)
            # Compare forces and moments in the live object frame of each replay.
            j_rot, k_rot = [
                Rotation.from_quat(z["qpos"][:, [-3, -2, -1, -4]]).as_matrix() for z in (old, new)
            ]
            for field in ("target_world_n", "target_moment_world_nm"):
                a, b = (np.einsum("t...i,tij->t...j", z[field], r) for z, r in ((old, j_rot), (new, k_rot)))
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
            anchors = targets["point_object"] @ k_rot.transpose(0, 2, 1) + new["qpos"][:, None, -7:-4]
            np.testing.assert_allclose(new["K_target_world_m"], anchors, atol=1e-10)
            self.assertEqual(
                report["started_on_support"], bool((new["table_n"][new["phase"] == "settle"] >= 0.1).any())
            )

        with self.assertRaisesRegex(ValueError, "empty"):
            replay.replay(source, row, work)
        # Zero both feedback ramps to isolate replay plumbing and recover J exactly.
        neutral = box.work / "neutral"
        neutral.mkdir()
        with patch("experiments.contact_tracking.controller._ramp", return_value=0.0):
            off, trace = replay.replay(source, row, neutral)
        self.assertEqual({k: off[k] for k in row["J"]}, row["J"])
        with np.load(paths["native"]) as old, np.load(trace) as new:
            for field in old.files:
                np.testing.assert_array_equal(old[field], new[field])

        with np.load(paths["episode"]) as dot:
            changed = dict(dot)
        changed["contact_force_on_object_world_n"][0, 0, 2] += 1.0
        np.savez_compressed(paths["episode"], **changed)
        with self.assertRaisesRegex(ValueError, "Changed J"):
            replay._verify(source, row, paths)
        # Updating the episode checksum alone cannot silently change J's original forces.
        metadata = read(paths["metrics"])
        metadata["dot_sha256"] = digest(paths["episode"])
        checkpoint(paths["metrics"], metadata)
        with self.assertRaisesRegex(ValueError, "force or moment"):
            replay._verify(source, row, paths)
