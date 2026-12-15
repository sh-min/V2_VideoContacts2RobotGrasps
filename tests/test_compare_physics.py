"""Static synthetic data only. No HRDexDB runs, IK or simulator stepping."""
import csv
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from video_grasps.compare import physics
from video_grasps.compare.dot_selection import archive_index, select_b, select_c, v2_pool
from video_grasps.compare.inputs import Demo, HANDS
from video_grasps.compare.placement import DotPlacement
from video_grasps.files import save_npz
from video_grasps.stage05_lift import DotLiftObserver

XML = """<mujoco><worldbody>
    <body name="object"><freejoint name="object_free"/>
      <geom name="object_collision" type="box" size=".03 .03 .03" mass=".12"/>
    </body>
    <geom name="support_surface" type="plane" size="1 1 .1"/>
</worldbody></mujoco>"""


def toy():
    demo = Demo.__new__(Demo)
    demo.episode = 0
    demo.frame_ids = np.array([8, 10, 15])
    demo.vertices = .03*np.array([[-1.,0,0], [1,0,0], [0,1,0]])
    demo.hull_ids = np.arange(3)
    demo.normals = demo.vertices/.03
    demo.faces = np.array([[0, 1, 2]])
    demo.pose = np.eye(4)
    demo.pose[2, 3] = .03
    demo.origin = demo.center = demo.pose[:3, 3]
    demo.rotation = demo.pose[:3, :3]
    demo.clouds = [(v[None], np.array([f])) for v, f in zip(demo.vertices, demo.frame_ids)]
    demo.hashes = {'geometry.npz': 'mesh', 'haco_reference.npz': 'haco'}
    demo.contact_source = 'haco'
    return demo


def hand(n):
    roles = [0, 1] if n == 2 else [1, 2, 0]
    entry = dict(source=dict(model_sha256='native'), human_fingers=roles)
    return SimpleNamespace(hand=SimpleNamespace(name=HANDS[n], entry=entry), finger_names=list('abc'[:n]))


def archive(root, demo):
    folder = root/'case_0012'
    folder.mkdir()
    row = dict(dataset='hrdex', object='box', episode='0', hand='shadow_dexee', fingers=3,
               folder='/batch/box/0/shadow_dexee/attempt_test', directory=folder.name, status='placed',
               baseline='no_prior')
    with (root/'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
        writer.writerow(dict(row, dataset='phone', episode='phone'))
    report = dict(status='placed', input_folder=row['folder'], support=dict(balanced=False),
                  human_roles=[0, 1, 2], fingers=['F0', 'F1', 'F2'])
    (folder/'report.json').write_text(json.dumps(report))
    save_npz(folder/'targets.npz', dict(point_object=demo.vertices, normal_object=demo.normals,
             hand='shadow_dexee', geometry_sha256='mesh', triangle_id=[0,0,0], barycentric=np.eye(3),
             source_frame_ids_per_finger=demo.frame_ids, finger_names=report['fingers'],
             assigned_human_digits=report['human_roles'], source_kind=['robot_pad']*3))
    return archive_index(root, {'box/0'}, [2, 3])['box/0', 3]


class SelectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.xml = self.root/'scene.xml'
        self.xml.write_text(XML)
        self.demo = toy()
        self.placement = DotPlacement(self.xml, self.demo)

    def test_alignment_and_support_are_checked_at_settled_pose(self):
        points = np.array([[.029,0,0], [.025,0,0], [0.,0,-.03]])
        axes = np.array([[1.,0,0], [1.,0,0], [0.,0,-1]])
        result = self.placement.check(points, axes)
        np.testing.assert_array_equal(result['valid'], [True,False,False])
        self.assertAlmostEqual(result['offset_m'][0], .001, delta=1e-6)
        self.assertLess(result['table_gap_m'][2], 0.)
        np.testing.assert_allclose(self.placement.support.weight_up, [0.,0.,1.1772])

    def test_b_keeps_original_with_one_trial_and_no_fabricated_candidate(self):
        binding = hand(2)
        expected = self.demo.targets(binding)
        pool, anchors, prior = v2_pool(self.demo, binding, self.placement)
        targets, report = select_b(self.demo, binding, self.placement, pool, anchors, options=6, budget=1)
        self.assertEqual(report['tested'], 1)
        self.assertTrue(prior['support']['balanced'])
        for key in expected:
            np.testing.assert_array_equal(expected[key], targets[key])
        self.demo.clouds[0] = (np.empty((0,3)), np.empty(0))
        self.assertEqual(v2_pool(self.demo, binding, self.placement)[2]['status'], 'missing_site')

    def test_c_maps_all_fields_to_wonik_and_rejects_wrong_mesh_or_frames(self):
        entry = archive(self.root, self.demo)
        targets, report = select_c(self.demo, hand(3), self.placement, entry)
        self.assertEqual(report['archive_indices'], [1,2,0])
        self.assertEqual(targets['hand'], HANDS[3])
        self.assertEqual(targets['model_sha256'], 'native')
        for field, array in [('point_object', self.demo.vertices), ('normal_object', self.demo.normals),
                             ('barycentric', np.eye(3)), ('source_frame_ids_per_finger', self.demo.frame_ids)]:
            np.testing.assert_array_equal(targets[field], array[[1,2,0]])
        self.assertNotIn('trajectory_sha256', targets)
        self.demo.hashes['geometry.npz'] = 'changed'
        with self.assertRaises(ValueError):
            select_c(self.demo, hand(3), self.placement, entry)
        self.demo.hashes['geometry.npz'] = 'mesh'
        self.demo.frame_ids = np.array([8, 10, 16])
        with self.assertRaises(ValueError):
            select_c(self.demo, hand(3), self.placement, entry)
        missing = dict(entry, archive_status='missing_site')
        self.assertIsNone(select_c(self.demo, hand(3), self.placement, missing)[0])

    def test_dot_only_skips_ik_and_full_replay(self):
        root = self.root/'B'
        folder = root/'box/0/2f'
        folder.mkdir(parents=True)
        with (patch.object(physics, 'get_hand', return_value=hand(2)),
              patch.object(physics, 'make_scene', return_value=(self.xml, None)),
              patch.object(physics, 'fit_targets') as fit,
              patch.object(physics, 'replay_hand') as replay,
              patch('video_grasps.compare.dots.dot_search', return_value=(
                  dict(success=True, result='held', peak_matched_rise_m=.1), [1.,1.]))):
            pair = dict(case='box/0', fingers=2)
            physics.run_hand(root, self.demo, pair, {}, folder, baseline=self.root, entries={},
                             mode='dot', options=6, budget=5)
            fit.assert_not_called()
            replay.assert_not_called()
        self.assertTrue(pair['dot_success'])
        with np.load(folder/'targets.npz') as data:
            self.assertIn('selection_sha256', data)
            self.assertNotIn('trajectory_sha256', data)
            observer = DotLiftObserver(self.placement._model, self.placement._data, data, self.demo.vertices,
                                       start_mode='at_targets', pad_points_local_m=-.004*data['normal_object'])
            self.assertIn('selection_sha256', observer.source)

    def test_cli_pairing_and_resuming_use_original_shared_controller(self):
        archive(self.root, self.demo)
        base = self.root/'baseline'
        base.mkdir()
        (base/'native_linkage_table.npz').write_bytes(b'fixture')
        item = dict(case='box/0', object='box', episode=0, split='unseen')
        config = dict(recordings=[item], alpha=dict(shared=.25), substeps=8, control_ms=2.,
                      leap_cap=.52, mujoco=physics.mj.__version__)
        (base/'config.json').write_text(json.dumps(config))
        physics.write_csv(base/'summary.csv', [dict(item, method='shared', alpha=.25, stage='dot',
                          fingers=n, hand=name, dot_success=False, physical_success=None, strict_success=None)
                          for n, name in HANDS.items()])
        dest = self.root/'results'
        argv = ['physics', '--baseline', str(base), '--archive', str(self.root/'archive'),
                '--output', str(dest), '--workers', '1', '--fingers', '3']
        (self.root/'archive').mkdir()
        for name in ('comparison.csv', 'case_0012'):
            (self.root/name).rename(self.root/'archive'/name)
        mock_result = dict(dot=True, reference='dot_success', mode='impedance', alpha=.25,
                           physical_success=True, strict_success=False, trace='box/0/3f/native.npz')
        with (redirect_stdout(io.StringIO()), patch('sys.argv', argv),
              patch.object(physics, 'ProcessPoolExecutor', ThreadPoolExecutor),
              patch.object(physics, 'load_paired', return_value=self.demo),
              patch.object(physics, 'get_hand', return_value=hand(3)),
              patch.object(physics, 'make_scene', return_value=(self.xml, None)),
              patch('video_grasps.compare.dots.solve', return_value=SimpleNamespace(error=np.zeros(3))),
              patch('video_grasps.compare.dots.dot_search', return_value=(
                  dict(success=True, result='held', peak_matched_rise_m=.1), [1.]*3)),
              patch('video_grasps.compare.full.diagnose', return_value='success'),
              patch('video_grasps.compare.full.run_pair', return_value=[mock_result]) as replay):
            with patch('sys.argv', argv+['--plan']):
                physics.main()
            self.assertFalse(dest.exists())
            physics.main()
            self.assertEqual(replay.call_count, 2)
            self.assertEqual(replay.call_args.kwargs['alphas'], [.25])
            with patch('sys.argv', argv+['--resume']):
                physics.main()
            self.assertEqual(replay.call_count, 2)
            with patch('sys.argv', argv+['--resume', '--budget', '1']), self.assertRaises(ValueError):
                physics.main()
        with (dest/'summary.csv').open(encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r['method'] for r in rows], ['V2','B','C'])
        self.assertEqual([r['hand_ok'] for r in rows], ['False','True','True'])
        self.assertEqual(rows[-1]['archive_hand'], 'shadow_dexee')

    def test_reporting_uses_actual_c_cohort_and_conditional_denominators(self):
        base = dict(split='unseen', targets_ok=True, placed=True, balanced=False, stage='dot',
                    dot_attempted=True, dot_ok=False, error='')
        b = dict(base, balanced=True, dot_ok=True)
        c = dict(base, placed=False, targets_ok=False, balanced=None, dot_attempted=False, stage='targets')
        groups = {('box/0',2): dict(V2=base, B=b), ('box/0',3): dict(V2=base, B=b, C=c)}
        rows = physics.publish(self.root, groups, ['B','C'], 'dot')
        totals = {(r['scope'], r['method']):r for r in rows if r['fingers']==r['split']=='all'}
        self.assertEqual(totals['v2','B']['planned'], 2)
        self.assertEqual(totals['stage03','B']['planned'], 1)
        self.assertEqual(totals['stage03','B']['balanced_dot_pct'], 100.)
        self.assertIsNone(totals['stage03','C']['dot_pct'])
        self.assertNotIn('hand_success', totals['stage03','C'])
        with (self.root/'paired.csv').open(encoding='utf-8-sig') as f:
            pair = next(r for r in csv.DictReader(f) if r['left']=='B' and r['right']=='C')
        self.assertEqual((pair['common_attempts'], pair['dot_ok_lost']), ('0','1'))
