"""Synthetic integration checks. No HRDexDB recording is processed here."""

import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import test_reachable_dots as synthetic

from experiments.approach_dots import cohort, generate, report, study
from experiments.approach_dots.__main__ import _schedule, arguments
from experiments.dot_reachability.models import CALIBRATION


def make_job(name, n=2):
    return {"case": name, "fingers": n, "record": "fixture"}


class TestPlanning(unittest.TestCase):
    def test_unique_matched_pairs_and_untouched_full_roster(self):
        jobs = [
            make_job("cup/0"),
            make_job("cup/1"),
            make_job("cup/2"),
            make_job("cup/1", 3),
            make_job("jar/0"),
            make_job("jar/2", 5),
        ]

        def archived(i):
            return {
                "Q15_started": str(i != 5),
                "Q15_strict_8": str(i in (2, 3, 4)),
                "Q15_reach_8": str(i >= 2) if i != 5 else "",
            }

        archive = {cohort.key(j): archived(i) for i, j in enumerate(jobs)}
        settle = {k: {"hand_ok": "False"} for k in archive}
        labels = cohort.labels(jobs, archive, settle)
        self.assertEqual(cohort.select(jobs, labels, "pilot", None, None), jobs[:3])
        self.assertEqual(cohort.select(jobs, labels, "all", None, None), jobs)
        self.assertFalse(labels["cup/2/2f"]["archived_hand_strict_8"])
        self.assertNotEqual(cohort.output(arguments([])), cohort.output(arguments(["--fingers", "3"])))
        self.assertNotEqual(cohort.output(arguments([])), cohort.output(arguments(["--cohort", "pilot"])))

        spec = {"arms": ["A", "D"], "jobs": jobs, "baseline": labels, "total_available": len(jobs)}
        failed = {"status": "no_workspace_set", "has_pose": False, "placed": False}
        success = {
            "status": "placed",
            "has_pose": True,
            "placed": True,
            "started": True,
            "strict_3": True,
            "strict_5": True,
            "strict_8": True,
            "top8_air": True,
        }
        results = {("A", "cup/0/2f"): failed, ("D", "cup/0/2f"): success, ("D", "cup/1/2f"): None}
        with TemporaryDirectory() as tmp:
            text = report.report(Path(tmp), spec, results, save=True)
            self.assertIn("| D | 전체 | 1/6 | 1 |", text)
            self.assertIn("| 1 / 0 (1) |", text)
            rows = report.rows_for(spec, results)
            self.assertEqual(len(rows), 12)
            self.assertEqual(sum(r["state"] == "pending" for r in rows), 9)
            self.assertFalse(rows[0]["strict_8"])
            self.assertNotIn("strict_8", rows[1])


@unittest.skipUnless(
    (synthetic.MODELS / "ranked.json").is_file() and (CALIBRATION / "native_linkage_table.npz").is_file(),
    "Native hand and KP assets",
)
class TestPipeline(unittest.TestCase):
    def setUp(self):
        fixture = synthetic.TestGeneration()
        self.addCleanup(fixture.doCleanups)
        self.scene, _, self.config = fixture.case()
        self.job = make_job(self.scene.item["case"])
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_closed_poses_with_blocked_paths_never_publish_or_lift(self):
        blocked = {
            "passed": False,
            "failed": ["table"],
            "rejected": 1,
            "tested": 1,
            "reasons": {"up": "table"},
        }
        with (
            patch.object(generate, "plan_path", return_value=(blocked, None)) as paths,
            patch.object(study.lift, "run") as rollout,
        ):
            row = study.evaluate(self.root, self.job, "A", "sha", self.scene, None, self.config, "cpu")
        self.assertGreater(row["verified_sets"], 0)
        self.assertEqual(row["status"], "no_approach_path")
        self.assertEqual(row["reasons"], "table")
        self.assertGreaterEqual(paths.call_count, row["verified_sets"])
        self.assertFalse(rollout.called)
        self.assertEqual(row, study.cached(self.root, self.job, "A", "sha"))
        folder = study.base.folder(self.root / "A", self.job)
        self.assertEqual({p.name for p in folder.iterdir()}, {"result.json", "selection.json"})
        with self.assertRaises(ValueError):
            study.cached(self.root, self.job, "A", "different")

    @unittest.skipUnless(find_spec("warp"), "Requires Warp")
    def test_gpu_resume_after_lift_error_keeps_settled_pose_trajectory_and_targets(self):
        import warp as wp

        if not wp.is_cuda_available():
            self.skipTest("CUDA unavailable")
        with wp.ScopedDevice("cuda:0"):
            scene, state = study._settle(self.root, self.scene, {})
            self.assertFalse(np.array_equal(scene.demo.pose, self.scene.demo.pose))

            def run():
                return study.evaluate(self.root, self.job, "D", "sha", scene, state, self.config, "cuda:0")

            with (
                patch.object(study.lift, "run", side_effect=RuntimeError("simulator stopped")),
                self.assertRaisesRegex(RuntimeError, "simulator stopped"),
            ):
                run()
            folder = study.base.folder(self.root / "D", self.job)
            spec = {"jobs": [self.job], "arms": ["D"]}
            results, queue = _schedule(self.root, spec, "sha")
            self.assertFalse(results)
            self.assertTrue(queue)
            with (
                np.load(folder / "approach.npz") as path,
                np.load(folder / "after.npz") as dots,
                np.load(folder / "pose.npz") as pose,
            ):
                np.testing.assert_array_equal(path["point_object"], dots["point_object"])
                np.testing.assert_array_equal(path["reference_pose"], scene.demo.pose)
                np.testing.assert_allclose(path["controls"][-1], pose["controls"])
                np.testing.assert_allclose(path["wrist"][-1], pose["wrist"])
            scene, state = study._settle(self.root, self.scene, {})
            with patch.object(study, "generate", side_effect=AssertionError("Unexpected regeneration")):
                row = run()
            self.assertTrue(row["strict_8"])
            self.assertTrue(row["placed"])
            self.assertGreater(row["lift_scored"], 0)
            self.assertGreater(row["shifted_wrists"], 0)
            results, queue = _schedule(self.root, spec, "sha")
            self.assertFalse(queue)
            self.assertEqual(results["D", cohort.key(self.job)], row)
            with np.load(folder / "lift/batch.npz") as b:
                np.testing.assert_array_equal(b["settled_pose"], scene.demo.pose)
                np.testing.assert_array_equal(b["free_state"], state["free_state"])
            record = json.loads((folder / "selection.json").read_text())
            self.assertTrue(record["approaches"][-1]["passed"])
            (folder / "approach.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed artifacts"):
                study.cached(self.root, self.job, "D", "sha")
