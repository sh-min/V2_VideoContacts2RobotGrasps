"""Synthetic generation, checkpoint isolation and delayed physical validation."""

import csv
import io
import shutil
import subprocess
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import test_compare_surface as fixtures
from scipy.spatial.transform import Rotation

from video_grasps.compare.full import checkpoint, read
from video_grasps.compare.inputs import load_hand
from video_grasps.compare.prepare import ALLEGRO, MODELS, ROOT
from video_grasps.dot_stage1 import generate, lift
from video_grasps.dot_stage1.__main__ import (
    PRE_SPAWN_FIX,
    arguments,
    evaluate,
    plan,
    resume_config,
)
from video_grasps.dot_stage1.report import publish
from video_grasps.dot_stage1.worker import group
from video_grasps.files import digest
from video_grasps.initialization import settling


@unittest.skipUnless((MODELS / ALLEGRO).is_dir(), 'Needs native models')
class StageOneTests(unittest.TestCase):
    def setUp(self):
        test = fixtures.SurfaceTests()
        test.setUp()
        self.addCleanup(test.doCleanups)
        demo = test.box(0.06)
        self.initial = demo.pose_path
        self.root = test.root / 'gen'
        self.case = test.it['case']
        self.folder = self.root / 'dots' / self.case
        self.job = {'item': test.it, 'hands': [3], 'previous': []}
        self.cfg = dict(
            test.config,
            methods={'dots': 'position'},
            radius_m=0.01,
            passes=2,
            jobs=[self.job],
            failed_only=True,
        )

    def generate(self, hands=(3,)):
        self.job['hands'] = list(hands)
        self.root.mkdir(exist_ok=True)
        checkpoint(self.root / 'config.json', self.cfg)
        with (
            patch.object(fixtures.recovery, 'rank', return_value={'winner': 0}),
            patch.object(settling, 'register', side_effect=AssertionError('stage 1 must never settle')),
            patch('mujoco.mj_step', side_effect=AssertionError('no dynamic simulation')),
            patch('video_grasps.compare.physics.fit_targets', side_effect=AssertionError('no IK')),
        ):
            pairs = group(self.root, self.cfg, self.job)
        with redirect_stdout(io.StringIO()):
            publish(self.root, self.cfg, pairs)
        return pairs

    def stage_two(self):
        out = self.root.parent / 'evaluation'
        out.mkdir()
        cfg = plan(arguments(['--lift-from', str(self.root)]))
        cfg['settling'] = dict(cfg['settling'], duration_s=1.2, max_faces=0)
        return out, cfg

    def test_all_hands_use_recorded_orientation_and_never_step(self):
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler('x', 12, degrees=True).as_matrix()
        pose[:3, 3] = [0.01, 0.02, 0.2]
        np.save(self.initial, pose)
        pairs = self.generate([2, 3, 4, 5])
        ref = np.load(self.folder / 'reference_pose.npy')
        np.testing.assert_array_equal(ref[:2], pose[:2])
        np.testing.assert_array_equal(ref[:3, :3], pose[:3, :3])
        self.assertLess(ref[2, 3], 0.05)
        self.assertFalse((self.folder / 'settled_pose.npy').exists())
        for pair in pairs:
            n = pair['fingers']
            folder = self.folder / f'{n}f'
            self.assertEqual(pair['stage'], 'targets_ready')
            self.assertTrue(pair['selection']['placed'])
            self.assertLessEqual(pair['max_move_mm'], 10.00001)
            with np.load(folder / 'targets.npz', allow_pickle=False) as t:
                self.assertEqual(t['point_object'].shape, (n, 3))
                self.assertEqual(t['source_frame_ids_per_finger'].tolist(), [10] * n)
                self.assertTrue((t['aligned_centers_object_m'] @ ref[2, :3] + ref[2, 3] >= 0.004 - 1e-5).all())
        self.assertIn('4/4 (100.0%)', (self.root / 'report.md').read_text())
        with patch.object(generate, 'prepare', side_effect=AssertionError):
            self.assertEqual(group(self.root, self.cfg, self.job), pairs)
        pose[2, 3] += 0.01
        np.save(self.initial, pose)
        with self.assertRaisesRegex(ValueError, 'Changed initial object pose'):
            group(self.root, self.cfg, self.job)

    def test_no_alternate_selector_when_shortlist_fails(self):
        with (
            patch.object(generate, 'shortlist', return_value=(None, None, {'status': 'overlap'})),
            patch.object(fixtures.recovery, 'select', side_effect=AssertionError),
        ):
            (row,) = self.generate()
        self.assertTrue(row['candidates'])
        self.assertFalse(row['selection']['placed'])
        self.assertEqual(row['selection']['placement'], 'overlap')
        self.assertFalse((self.folder / '3f/targets.npz').exists())

    @unittest.skipUnless((ROOT / 'runs/attention_full/models/wrench_0.pt').exists(), 'Needs frozen KP')
    def test_worker_from_raw_synthetic_inputs_with_frozen_kp(self):
        self.root.mkdir()
        self.cfg.update(
            reference=str(ROOT / 'runs/attention_full'),
            unranked_objects=['box'],
            object_folds={'box': 0},
            weight=1.0,
        )
        checkpoint(self.root / 'config.json', self.cfg)
        with redirect_stdout(io.StringIO()):
            evaluate(self.root, self.cfg, 1)
        self.assertTrue((self.folder / '3f/targets.npz').is_file())
        self.assertIn('ranking', read(self.folder / '3f/selection.json'))
        self.assertFalse((self.folder / 'support.json').exists())

    @unittest.skipUnless((ROOT / 'runs/attention_full/models/wrench_0.pt').exists(), 'Needs frozen KP')
    def test_package_entrypoint_can_spawn_and_resume(self):
        # Only use the manifest's names and fold assignments. All inputs are synthetic boxes.
        records = read(ROOT / 'runs/attention_full/config.json')['recordings'][:2]
        batch = Path(self.cfg['batch'])
        for it in records:
            attempt = batch / it['source']
            shutil.copytree(self.initial.parent, attempt / attempt.parent.name)
        command = [
            'bash',
            'run_compare.sh',
            'dot_stage1',
            '--batch',
            str(batch),
            '--output',
            str(self.root),
            '--workers',
            '2',
            '--cases',
            *(it['case'] for it in records),
            '--fingers',
            '3',
        ]
        for extra in ([], ['--resume']):
            proc = subprocess.run(
                command + extra, cwd=ROOT, text=True, capture_output=True, timeout=90, check=False
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertEqual(len(read(self.root / 'completed.json')['results']), 2)
            for it in records:
                self.assertTrue((self.root / 'dots' / it['case'] / '3f/targets.npz').is_file())

    def test_resume_only_upgrades_an_empty_pre_fix_run(self):
        self.root.mkdir()
        entry = 'dot_stage1/__main__.py'
        cfg = dict(self.cfg, code={entry: 'new', 'dot_stage1/worker.py': 'worker'})
        previous = dict(cfg, code={entry: PRE_SPAWN_FIX})
        path = self.root / 'config.json'
        backup = self.root / 'config.before_spawn_fix.json'
        checkpoint(path, previous)
        (self.root / '.lock').touch()
        with redirect_stdout(io.StringIO()):
            resume_config(self.root, cfg, check_only=True)
            self.assertEqual(read(path), previous)
            self.assertFalse(backup.exists())
            with self.assertRaises(SystemExit):
                resume_config(self.root, dict(cfg, failed_only=False), check_only=False)
            self.folder.mkdir(parents=True)
            with self.assertRaises(SystemExit):
                resume_config(self.root, cfg, check_only=False)
            self.assertEqual(read(path), previous)
            self.assertFalse(backup.exists())
            shutil.rmtree(self.root / 'dots')
            resume_config(self.root, cfg, check_only=False)
            self.assertEqual(read(path), cfg)
            self.assertEqual(read(backup), previous)
            resume_config(self.root, cfg, check_only=False)

    def test_missing_observations_do_not_become_placement_success(self):
        evidence = fixtures.recovery.observations

        def missing(demo, method):
            weights, info = evidence(demo, method)
            demo.clouds[0] = (np.empty((0, 3)), np.empty(0, dtype=int))
            return weights, info

        with patch.object(fixtures.recovery, 'observations', side_effect=missing):
            (row,) = self.generate()
        self.assertFalse(row['candidates'])
        self.assertEqual(row['selection']['placement'], 'missing_evidence')
        self.assertEqual(row['missing_roles'], [0])

    def test_unsettled_lift_preserves_generation(self):
        (old,) = self.generate()
        out, cfg = self.stage_two()
        cfg['settling']['support_n'] = 1.0e6
        checkpoint(out / 'config.json', cfg)
        with patch.object(lift, 'evaluate_sites', side_effect=AssertionError):
            pairs = group(out, cfg, self.job)
        self.assertEqual(pairs[0]['status'], 'unsettled')
        with redirect_stdout(io.StringIO()):
            publish(out, cfg, pairs)
        with (out / 'summary.csv').open(encoding='utf-8-sig') as f:
            row = next(csv.DictReader(f))
        self.assertEqual(
            [row[k] for k in ('placed', 'initialized', 'dot_attempted')], ['True', 'False', 'False']
        )
        self.assertEqual(digest(self.folder / '3f/targets.npz'), old['targets_sha256'])

    def test_lift_does_not_reselect_and_verifies_saved_artifacts(self):
        (old,) = self.generate()
        out, cfg = self.stage_two()
        with (
            patch.object(generate, 'select', side_effect=AssertionError),
            patch.object(lift, 'evaluate_sites') as evaluate,
        ):
            group(out, cfg, self.job)
        t = evaluate.call_args.args[9]
        path = self.folder / '3f/targets.npz'
        with np.load(path, allow_pickle=False) as saved:
            for k in (
                'point_object',
                'normal_object',
                'triangle_id',
                'barycentric',
                'source_frame_ids_per_finger',
            ):
                np.testing.assert_array_equal(t[k], saved[k])
        self.assertEqual(digest(path), old['targets_sha256'])
        path.write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'Changed Stage 1 targets'):
            group(out, cfg, self.job)

    def test_physical_lift_reads_stage1_gripper_targets(self):
        self.generate([2])
        out, cfg = self.stage_two()
        (out / 'lift').mkdir()
        load_hand(2).hand.prepare_linkage(out / 'lift')
        (pair,) = group(out, cfg, self.job)
        self.assertIn(pair['stage'], ['dot', 'complete'])
        self.assertEqual(
            read(out / 'lift' / self.case / '2f/dot/summary.json')['initial_pose_sha256'],
            digest(out / 'lift' / self.case / 'settled_pose.npy'),
        )
