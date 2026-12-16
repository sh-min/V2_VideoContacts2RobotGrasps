"""Synthetic Stage 1 data, with the full benchmark's validation and resting pose."""

import os
import unittest
from unittest.mock import patch

import numpy as np
import test_dot_stage1 as fixtures

from video_grasps.compare.full import checkpoint, read
from video_grasps.compare.inputs import HANDS
from video_grasps.compare.prepare import MODELS
from video_grasps.compare.transfer import reference
from video_grasps.files import digest
from video_grasps.gpu_lift import frozen, frozen_hand, pilot


@unittest.skipUnless(all((MODELS / x).is_dir() for x in HANDS.values()), "Needs native models")
class FrozenTests(unittest.TestCase):
    def setUp(self):
        models = patch.dict(os.environ, CGR_MODEL_DIR=str(MODELS))
        models.start()
        self.addCleanup(models.stop)
        box = fixtures.StageOneTests()
        box.setUp()
        self.addCleanup(box.doCleanups)
        box.generate([2, 3, 4, 5])
        self.root, self.name, self.folder = box.root, box.case, box.folder
        self.out = box.root.parent / "comparison"

    def test_prepared_pairs_preserve_same_sites_and_use_all_load_candidates(self):
        hands = [3, 2, 4, 5]
        pairs = frozen.frozen_plan(self.root, [self.name], hands)
        self.assertEqual(pairs, [(self.name, n) for n in hands])
        hashes = [digest(self.folder / f"{n}f/targets.npz") for n in hands]
        with (
            patch.dict(frozen.settling.DEFAULTS, duration_s=1.2, max_faces=0),
            patch("video_grasps.compare.physics.fit_targets", side_effect=AssertionError("no IK")),
            patch.object(frozen.generate, "select", side_effect=AssertionError("no reselection")),
        ):
            results = list(frozen.iter_frozen(self.root, self.out, [self.name], hands))
        self.assertEqual([(k, n) for k, n, _, _ in results], pairs)
        for (_, n, case, status), target_sha in zip(results, hashes):
            self.assertEqual(status, "ready")
            self.assertEqual(case.offsets.shape, (n,))
            self.assertEqual(case.loads.shape[1], n)
            self.assertGreaterEqual(len(case.loads), 3)
            self.assertIsNone(case.selected)
            self.assertEqual(case.report["stage1_sha256"], target_sha)
            original = self.folder / f"{n}f/targets.npz"
            self.assertEqual(digest(original), target_sha)
            with np.load(original) as targets:
                for key in ("point_object", "normal_object", "triangle_id", "barycentric"):
                    np.testing.assert_array_equal(case.targets[key], targets[key])
        first = results[0][2]
        report = pilot.run_cpu(first, 0, self.out / "cpu")
        np.testing.assert_allclose(report["initial_probe_outward_offsets_m"], first.offsets)
        self.assertEqual(report["physical_object_sha256"], first.fingerprint)
        # A hand comparison uses one saved force trace even on failed DOT trials.
        replay = frozen_hand.prepare_replay(
            first,
            self.out / "references",
            backend="cpu",
            selected=0,
            trial_dir=self.out / "cpu",
            report=report,
        )
        self.assertNotIn("trajectory_sha256", first.targets)
        self.assertEqual(replay.selected, 0)
        mode, rec, _, _ = reference(replay.folder, replay.targets, replay.report, replay.loads[0])
        self.assertEqual(mode, "failed_dot_diagnostic")
        self.assertEqual(rec.force_object.shape, (1601, 3, 3))
        with self.assertRaisesRegex(ValueError, "CPU reference differs"):
            frozen_hand.prepare_replay(
                first,
                self.out / "other",
                backend="cpu",
                selected=2,
                trial_dir=self.out / "cpu",
                report=report,
            )

    def test_no_settle_uses_recorded_pose_for_all_hands_without_stepping(self):
        ref = self.folder / "reference_pose.npy"
        with (
            patch.object(frozen.lift, "prepare", side_effect=AssertionError("no registration")),
            patch.object(frozen.settling, "register", side_effect=AssertionError("no settling")),
            patch("mujoco.mj_step", side_effect=AssertionError("no pre-simulation")),
            patch.object(frozen.generate, "select", side_effect=AssertionError("no reselection")),
        ):
            rows = list(frozen.iter_frozen(self.root, self.out, no_settle=True))
        self.assertEqual([r[1] for r in rows], [2, 3, 4, 5])
        for name, n, case, status in rows:
            self.assertEqual(status, "ready")
            self.assertEqual(case.demo.pose_path, ref)
            np.testing.assert_array_equal(case.pose, np.load(ref))
            with np.load(self.folder / f"{n}f/targets.npz") as sites:
                for key in ("point_object", "normal_object", "finger_names", "aligned_centers_object_m"):
                    np.testing.assert_array_equal(case.targets[key], sites[key])
        prepared = self.out / "_prepared" / self.name
        support = read(prepared / "support.json")
        self.assertIs(support["settling_checked"], False)
        self.assertEqual(support["pose_sha256"], digest(ref))
        self.assertFalse((prepared / "settled_pose.npy").exists())

    def test_no_settle_still_checks_collisions_and_source_hashes(self):
        with patch.object(frozen, "separate", return_value=False):
            rows = list(frozen.iter_frozen(self.root, self.out, hands=[3], no_settle=True))
        self.assertEqual(rows, [(self.name, 3, None, "initial_collision")])
        (self.folder / "reference_pose.npy").write_bytes(b"incorrect")
        with self.assertRaisesRegex(ValueError, "Changed Stage 1 input"):
            list(frozen.iter_frozen(self.root, self.out / "new", hands=[3], no_settle=True))

    def test_resume_prepares_only_unfinished_hands(self):
        with (
            patch.object(frozen.lift, "verify", wraps=frozen.lift.verify) as verify,
            patch.object(frozen.settling, "register", return_value=(None, {"initialized": False})),
        ):
            rows = list(frozen.iter_frozen(self.root, self.out, pending={(self.name, 3)}))
        self.assertEqual(rows, [(self.name, 3, None, "unsettled")])
        verify.assert_called_once()
        self.assertEqual(verify.call_args.args[0], self.folder / "3f")

    def test_unsettled_and_manifest_errors(self):
        with patch.object(frozen.settling, "register", return_value=(None, {"initialized": False})):
            rows = list(frozen.iter_frozen(self.root, self.out, [self.name], [3]))
        self.assertEqual(rows, [(self.name, 3, None, "unsettled")])
        with self.assertRaises(ValueError):
            frozen.frozen_plan(self.root, ["other/0"], [3])
        with self.assertRaises(ValueError):
            list(frozen.iter_frozen(self.root, self.root / "output"))
        path = self.root / "completed.json"
        manifest = read(path)
        manifest["results"].pop(f"{self.name}/3f")
        checkpoint(path, manifest)
        with self.assertRaisesRegex(ValueError, "manifest"):
            frozen.frozen_plan(self.root, [self.name], [3])
