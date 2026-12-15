"""Tests for object-space contact inputs and free-body settling on synthetic objects."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import test_compare_surface as fixtures
import trimesh
from scipy.spatial.transform import Rotation
from test_compare_experiments import split_box, template
from test_compare_recovery_batch import recorded

from video_grasps.compare import decomposition, recovery_batch
from video_grasps.compare.full import read
from video_grasps.compare.prepare import ALLEGRO, MODELS
from video_grasps.files import digest
from video_grasps.initialization import pipeline, report, settling
from video_grasps.initialization.candidates import MaterialDemo


class InitializationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.settings = dict(settling.DEFAULTS, duration_s=1.2)

    def fixture(self):
        test = fixtures.SurfaceTests()
        test.setUp()
        self.addCleanup(test.doCleanups)
        demo = test.box(0.06)
        item = test.it
        source = {
            'recording': str(demo.folder),
            'episode': 0,
            'initial': str(demo.pose_path),
            'initial_sha256': digest(demo.pose_path),
            'anchors': {},
            'files': {k: v for k, v in demo.hashes.items() if k.endswith('.npz')},
        }
        cfg = dict(
            test.config,
            sources={item['case']: source},
            settling=self.settings,
            failed_only=False,
            coacd_options={'seed': 0, 'threshold': 0.05, 'max_convex_hull': 4},
            methods={'abc_hull': {'collider': 'hull'}, 'abc_coacd': {'collider': 'coacd'}},
        )
        return demo, item, cfg

    def test_a_precedes_table_and_is_pose_independent(self):
        old, item, cfg = self.fixture()
        source = cfg['sources'][item['case']]
        demo = MaterialDemo(source, 128, 'hull')
        self.assertFalse(hasattr(demo, 'pose'))
        self.assertTrue(demo.available.all())
        data = demo.archive()
        np.testing.assert_allclose(
            np.einsum('ij,ijk->ik', data['bary'], demo.vertices[demo.faces[data['tri']]]),
            data['point'],
            atol=1.0e-12,
        )
        demo.register(old.pose, old.pose_path)
        for role in range(5):
            args = (role, data['point'], data['normal'], demo.variant_weights)
            expected = old.site_costs(*args)
            got = demo.site_costs(*args)
            np.testing.assert_allclose(expected[0], got[0], atol=1.0e-12)
            np.testing.assert_array_equal(expected[1], got[1])
        old.pose_path.unlink()
        repeat = MaterialDemo(source, 128, 'hull')
        for k, v in data.items():
            np.testing.assert_array_equal(v, repeat.archive()[k])

    def test_support_face_search_and_nearest_final_pose(self):
        v = trimesh.creation.box(extents=(0.08, 0.05, 0.06)).vertices
        original = np.eye(4)
        original[:3, :3] = Rotation.from_euler('y', 8, degrees=True).as_matrix()
        starts = list(settling.seeds(v, np.zeros(3), original, self.settings))
        self.assertEqual([k for k, _ in starts], ['height', 'support_face'])
        self.assertAlmostEqual(settling.angle(starts[1][1], original), 8.0)
        self.assertEqual(
            len(list(settling.seeds(v, np.zeros(3), original, dict(self.settings, max_faces=0)))), 1
        )
        for _, p in starts:
            self.assertAlmostEqual(settling.bottom(v, p), 0.0)
        settings = dict(self.settings, max_tilt_deg=90, max_faces=2)
        self.assertEqual(len(list(settling.seeds(v, np.zeros(3), original, settings))), 3)
        xml = self.root / 'scene.xml'
        model = settling.object_scene(xml, template(xml))
        rotated = starts[1][1]
        mock = [(rotated, {'status': 'accepted'}), (starts[0][1], {'status': 'accepted'})]
        with (
            patch.object(settling, 'seeds', return_value=starts),
            patch.object(settling, 'attempt', side_effect=mock),
        ):
            chosen, info = settling.register(model, original, v, settings)
        self.assertEqual(info['selected'], 1)
        np.testing.assert_array_equal(chosen, starts[0][1])

        mock = [(None, {'status': 'unsettled'}), (rotated, {'status': 'accepted'})]
        with (
            patch.object(settling, 'seeds', return_value=starts),
            patch.object(settling, 'attempt', side_effect=mock),
        ):
            chosen, info = settling.register(model, original, v, settings)
        self.assertFalse(info['height_only_ok'])
        self.assertTrue(info['initialized'])
        np.testing.assert_array_equal(chosen, rotated)

    def test_missing_finger_does_not_invalidate_table_registration(self):
        from types import SimpleNamespace

        demo = SimpleNamespace(
            available=[True, False],
            variant_info={},
            support={
                'initialized': True,
                'selected': 0,
                'attempts': [{'kind': 'height'}],
                'height_only_ok': True,
            },
            support_hash='hash',
        )
        pair = {'fingers': 2}
        with (
            patch.object(pipeline, 'get_hand', return_value=fixtures.binding(2)),
            patch.object(pipeline, 'scene', side_effect=AssertionError),
        ):
            pipeline.run_hand(self.root, demo, pair, {}, self.root, config={})
        self.assertTrue(pair['initialized'])
        self.assertFalse(pair['generated'])
        self.assertEqual(pair['missing_roles'], [1])
        self.assertEqual(pair['status'], 'missing_evidence')

    @unittest.skipUnless((MODELS / ALLEGRO).exists(), 'Needs Wonik model')
    def test_worker_and_full_denominator_with_failed_pose(self):
        from video_grasps.initialization.__main__ import evaluate

        _, item, cfg = self.fixture()
        base = Path(cfg['baseline'])
        base.mkdir()
        table = base / 'native_linkage_table.npz'
        np.savez(table, controls=[0.0], qpos=[[0.0]])
        cfg.update(
            mode='full',
            methods={'abc_hull': {'collider': 'hull'}},
            linkage_sha256=digest(table),
            settling=dict(self.settings, support_n=1.0e6, max_faces=0),
        )
        old = recovery_batch.baseline_row(self.root, item, 3, recorded(item, 3, 'input_blocked'), 'full')
        evaluate(self.root, cfg, {'abc_hull': {(item['case'], 3): old}}, [('abc_hull', item, [3])], 1)
        with (self.root / 'by_hand.csv').open(encoding='utf-8-sig') as f:
            row = next(r for r in csv.DictReader(f) if r['method'] == 'abc_hull' and r['fingers'] == 'all')
        self.assertEqual(
            [row[k] for k in ('planned', 'generated', 'initialized', 'placed', 'hand_success')],
            ['1', '1', '0', '0', '0'],
        )

    def test_compound_height_and_table_support_all_parts(self):
        xml = self.root / 'scene.xml'
        pieces = split_box()
        pieces[1] = (pieces[1][0] - [0.0, 0.0, 0.002], pieces[1][1])
        compound = decomposition.compound_scene(xml, template(xml), pieces)
        model = settling.object_scene(xml, compound)
        vertices = settling.collision_vertices(model)
        original = np.eye(4)
        original[2, 3] = 0.03
        self.assertAlmostEqual(settling.bottom(vertices, original), -0.002, places=7)
        first = next(settling.seeds(vertices, np.zeros(3), original, self.settings))[1]
        self.assertAlmostEqual(first[2, 3], 0.032, places=7)
        import mujoco as mj

        from video_grasps.stage06_robot_hand.dot_recording import set_free

        data = mj.MjData(model)
        first[2, 3] -= 0.0001
        set_free(model, data, 'object_free', first)
        mj.mj_forward(model, data)
        table = model.geom('support_surface').id
        main, extra = model.geom('object_collision').id, model.geom('object_collision_1').id
        self.assertEqual(settling._load(model, data, (main,), table), 0.0)
        self.assertGreater(settling._load(model, data, (main, extra), table), 0.0)

    @unittest.skipUnless((MODELS / ALLEGRO).exists(), 'Needs Wonik model')
    def test_coacd_uses_frozen_hull_sites_when_available(self):
        _, item, cfg = self.fixture()
        case = item['case']
        with patch.object(fixtures.recovery, 'rank', return_value={'winner': 0}):
            pipeline.run_group(self.root, cfg, 'abc_hull', item, [3])
            base = self.root / 'abc_hull'
            cfg['baseline'] = str(base)
            selection = Path(case) / '3f/selection.json'
            cfg['sources'][case]['anchors']['3f'] = digest(base / selection)
            (trial,) = pipeline.run_group(self.root, cfg, 'abc_coacd', item, [3])
        self.assertTrue(trial['selection']['placed'])
        self.assertEqual(read(self.root / 'abc_coacd' / selection)['anchor'], 'D_surface')

    @unittest.skipUnless((MODELS / ALLEGRO).exists(), 'Needs Wonik model')
    def test_both_colliders_share_pose_per_recording_and_resume(self):
        _demo, item, cfg = self.fixture()
        controls = {}
        results = {}
        for label in cfg['methods']:
            with patch.object(fixtures.recovery, 'rank', return_value={'winner': 0}):
                trials = pipeline.run_group(self.root, cfg, label, item, [3, 4, 5])
            folder = self.root / label / item['case']
            self.assertTrue((folder / 'candidates.npz').is_file())
            support = read(folder / 'support.json')
            self.assertTrue(support['initialized'], support)
            if label == 'abc_coacd':
                self.assertEqual(read(folder / '3f/selection.json')['anchor'], 'video')
            self.assertTrue(all(t['stage'] == 'targets_ready' for t in trials), trials)
            self.assertEqual(len({t['support_sha256'] for t in trials}), 1)
            with patch.object(pipeline, 'prepare', side_effect=AssertionError):
                self.assertEqual(pipeline.run_group(self.root, cfg, label, item, [3, 4, 5]), trials)
            controls[label], results[label] = {}, {}
            for t in trials:
                n = t['fingers']
                key = item['case'], n
                old = recovery_batch.baseline_row(
                    self.root, item, n, recorded(item, n, 'input_blocked'), 'targets'
                )
                controls[label][key] = old
                results[label][key] = report.result(self.root, label, t, old, 'targets')
        report.publish(self.root, cfg, controls, results)
        with (self.root / 'registration.csv').open(encoding='utf-8-sig') as f:
            self.assertEqual(len(list(csv.DictReader(f))), 2)
        text = (self.root / 'report.md').read_text()
        self.assertIn('3/3 (100.0%)', text)
        self.assertNotIn('DOT 인양', text)

    @unittest.skipUnless((MODELS / ALLEGRO).exists(), 'Needs Wonik model')
    def test_unsettled_preserves_candidate_count_and_no_lift(self):
        _, item, cfg = self.fixture()
        cfg.update(mode='full', settling=dict(self.settings, support_n=1.0e6, max_faces=0))
        with patch.object(pipeline, 'evaluate_sites', side_effect=AssertionError):
            (trial,) = pipeline.run_group(self.root, cfg, 'abc_hull', item, [3])
        self.assertTrue(trial['generated'])
        self.assertFalse(trial['initialized'])
        self.assertEqual(trial['status'], 'unsettled')
        s = read(self.root / 'abc_hull' / item['case'] / 'support.json')
        self.assertGreater(s['attempts'][0]['violations']['low_support'], 0)
        self.assertEqual(s['attempts'][0]['longest_stable_s'], 0.0)
        old = recovery_batch.baseline_row(self.root, item, 3, recorded(item, 3, 'input_blocked'), 'full')
        row = report.result(self.root, 'abc_hull', trial, old, 'full')
        self.assertFalse(row['dot_attempted'])
        self.assertFalse(row['hand_evaluated'])
        self.assertFalse(row['placed'])

    @unittest.skipUnless(
        (MODELS / ALLEGRO).exists() and (MODELS / 'robotiq_2f85').exists(), 'Requires native models'
    )
    def test_gripper_after_registration(self):
        from video_grasps.compare.inputs import load_hand

        _, item, cfg = self.fixture()
        cfg['mode'] = 'full'
        dest = self.root / 'abc_hull'
        dest.mkdir()
        load_hand(2).hand.prepare_linkage(dest)
        with patch.object(fixtures.recovery, 'rank', return_value={'winner': 0}):
            (trial,) = pipeline.run_group(self.root, cfg, 'abc_hull', item, [2])
        folder = dest / item['case'] / '2f'
        self.assertTrue(trial['initialized'])
        self.assertTrue(trial['selection']['placed'])
        self.assertIn(trial['stage'], ['dot', 'complete'])
        self.assertEqual(
            read(folder / 'dot/summary.json')['initial_pose_sha256'],
            digest(folder.parent / 'settled_pose.npy'),
        )
        old = recovery_batch.baseline_row(self.root, item, 2, recorded(item, 2, 'input_blocked'), 'full')
        row = report.result(self.root, 'abc_hull', trial, old, 'full')
        self.assertTrue(row['dot_attempted'])
        self.assertEqual(row['hand_evaluated'], row['dot_ok'])
