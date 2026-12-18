"""Read-only checks for the failure-only roster and settled-state identity."""

import hashlib
import json
import unittest
from argparse import Namespace
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from experiments.physical_shortlist import cohort
from video_grasps.compare.full import checkpoint
from video_grasps.files import digest, save_npz


class TestFailureSelection(unittest.TestCase):
    def test_filter_uses_launch_and_peak_instead_of_final_height(self):
        rejected = {"placed": False}
        stopped = {"started": False, "reach_8": False, "strict_8": False}
        below = {"started": True, "reach_8": False, "strict_8": False}
        lost = {"started": True, "reach_8": True, "strict_8": False}
        win = {"started": True, "reach_8": True, "strict_8": True}
        rows = [rejected, stopped, below, lost, win]
        self.assertEqual([r for r in rows if cohort._eligible(r, "under8")], [below])
        self.assertEqual([r for r in rows if cohort._eligible(r, "failed")], rows[:-1])

    def test_reject_changed_pilot_report(self):
        with TemporaryDirectory() as tmp, patch.object(cohort, "PILOT", Path(tmp)):
            pilot = Path(tmp)
            checkpoint(pilot / "config.json", {})
            comparison = pilot / "comparison.csv"
            comparison.write_text("arm,case,fingers\nD,box/0,2\n")
            checkpoint(
                pilot / "completed.json",
                {"config": digest(pilot / "config.json"), "comparison": digest(comparison)},
            )
            comparison.write_text("arm,case,fingers\nD,box/1,2\n")
            with self.assertRaisesRegex(ValueError, "Changed pilot"):
                cohort._pilot()

    def test_prefix_validation_for_a_failed_placement_without_a_lift(self):
        with TemporaryDirectory() as tmp, patch.object(cohort, "PILOT", Path(tmp) / "pilot"):
            source = Path(tmp) / "source"
            job = {"case": "box/2", "fingers": 4}
            original = source / "I/pairs/box/2/4f.json"
            reference = source / "I/batch_x/_prepared/box/2/reference_pose.npy"
            reference.parent.mkdir(parents=True)
            original.parent.mkdir(parents=True)
            pose = np.eye(4)
            np.save(reference, pose)
            fingerprint = "box"
            checkpoint(
                original,
                {
                    "physical_sha256": fingerprint,
                    "pose_sha256": digest(reference),
                    "traces": "batch_x/traces/box/2/4f",
                },
            )
            token = hashlib.sha256(fingerprint.encode() + pose.tobytes()).hexdigest()
            path = cohort.PILOT / "settled/box/2" / token / "state.npz"
            history = np.zeros((151, 14))
            history[:, 3] = 1
            save_npz(path, {"free_state": history, "free_warmstart": np.zeros(6), "original_pose": pose})
            checkpoint(path.parent / "result.json", {"files": {"state.npz": digest(path)}})
            report = {
                "status": "no_verified_pose",
                "collision": {"physical_object_sha256": fingerprint},
                "settled_pose": pose.tolist(),
            }
            frozen = cohort._prefix(source, job, report)
            self.assertEqual(frozen["prefix"], str(path))
            self.assertEqual(frozen["prefix_sha256"], digest(path))
            report["settled_pose"][0][3] = 0.001
            with self.assertRaisesRegex(ValueError, "Settled pose"):
                cohort._prefix(source, job, report)
            path.write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "Changed artifacts"):
                cohort._prefix(source, job, report)


@unittest.skipUnless((cohort.PILOT / "completed.json").exists(), "Requires the completed ABCD pilot archive")
class TestPilotArchive(unittest.TestCase):
    def test_frozen_d_cohorts_and_candidate_counts(self):
        for group, counts in (("under8", [79, 44, 23, 16]), ("failed", [109, 67, 49, 42])):
            spec = cohort.plan(Namespace(cohort=group, cases=None, fingers=None))
            self.assertEqual(Counter(j["fingers"] for j in spec["jobs"]), dict(enumerate(counts, 2)))
            self.assertEqual(spec["cohort_available"], sum(counts))
            self.assertEqual(spec, json.loads(json.dumps(spec, allow_nan=False)))
            self.assertEqual({cohort.key(j) for j in spec["jobs"]}, set(spec["baseline"]))
            self.assertFalse(any(r["strict_8"] for r in spec["baseline"].values()))
            if group == "under8":
                keys = ["min_offset_mm", "kp_offset_mm", "ik_offset_mm", "verified_offset_mm", "offset_mm"]
                numbers = [
                    sum(r[k] is not None and r[k] < 20 for r in spec["baseline"].values()) for k in keys
                ]
                self.assertEqual(numbers, [100, 32, 23, 20, 13])
