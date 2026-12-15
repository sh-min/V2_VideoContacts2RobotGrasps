"""Synthetic geometry, support recovery and paired reporting. No dataset trials."""
from contextlib import redirect_stdout
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from test_compare_physics import XML
from test_compare_recovery_batch import item, recorded
from video_grasps.compare import recovery, recovery_batch, support_pose, surface_batch as batch, surface_sites
from video_grasps.compare.inputs import Demo, HANDS, MissingSite
from video_grasps.compare.placement import DotPlacement
from video_grasps.files import digest
from video_grasps.stage04_approach import open_closure


def binding(n):
    entry = dict(human_fingers=list(range(n)), source=dict(model_sha256='mock'))
    return SimpleNamespace(hand=SimpleNamespace(name=HANDS[n], entry=entry, control_bounds=np.zeros((9, 2))),
                           finger_names=list('abcde'[:n]))


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = dict(mode='targets', options=6, budget=24, samples=384, shared_alpha=.25,
                           settling=dict(duration_s=24., window_s=.6, linear_m_s=.005, angular_rad_s=.1,
                                         max_tilt_deg=15.), baseline=str(self.root/'base'), blocked_inputs={})
        self.it = item('box')
        self.it['source'] = 'box/0/hand/attempt'

    def box(self, height):
        self.config['batch'] = str(self.root/'batch')
        source, pose = support_pose.inputs(self.config['batch'], self.it)
        source.mkdir(parents=True)
        self.mesh = trimesh.creation.box(extents=(.06, .06, height))
        matrix = np.eye(4)
        matrix[2, 3] = height/2
        np.save(pose, matrix)
        points = np.array([[[-.03,0,0], [.03,0,0], [0,.03,0], [0,-.03,0], [.01,.01,height/2]]])
        g = source/'geometry.npz'
        np.savez(g, object_vertices=self.mesh.vertices, object_faces=self.mesh.faces, source_frame_ids=[10],
                 contact_points_object=points, finger_labels=np.arange(5), object_pose_cv=np.eye(4)[None],
                 contact_mask=np.ones((1,5), bool), moved_vertices=np.zeros((1,5), bool), raw_mano_cv=points)
        np.savez(source/'haco_reference.npz', contact_mask=np.ones((1,5), bool), source_frame_ids=[10],
                 probabilities=np.ones((1,5)), geometry_sha256=digest(g))
        demo = Demo.from_recording(source, pose, 0)
        demo.variant_weights, demo.variant_info = recovery.observations(demo, 'D')
        self.xml = self.root/'scene.xml'
        self.xml.write_text(XML.replace('.03 .03 .03', f'.03 .03 {height/2}'))
        return demo

    def test_thin_object_retains_feasible_sites_and_rejects_bottom(self):
        demo = self.box(.012)
        with self.assertRaisesRegex(MissingSite, 'above-table'):
            demo.target_candidates(binding(2))
        placement = DotPlacement(self.xml, demo)
        sites = surface_sites.checked_sites(demo, placement, 512)
        self.assertTrue(np.any(sites['reason'] == 'table'))
        valid = sites['reason'] == 'ok'
        self.assertTrue(valid.any())
        self.assertTrue((demo.world(sites['center'][valid])[:, 2] >= placement.radius_m-1.e-5).all())
        repeat = surface_sites.checked_sites(demo, placement, 512)
        np.testing.assert_array_equal(sites['point'], repeat['point'])
        targets = dict(fingers=5, evidence=demo.variant_info)
        with patch.object(recovery, 'rank', return_value=dict(winner=0)):
            _, chosen, report = surface_sites.select(demo, binding(5), placement, sites, self.config, targets)
        self.assertEqual(report['status'], 'placed')
        self.assertGreater(report['face_dots'], 0)
        self.assertEqual(len(chosen['point_object']), 5)
        demo.clouds[0] = (np.empty((0,3)), np.empty(0))
        _, chosen, report = surface_sites.select(demo, binding(5), placement, sites, self.config, targets)
        self.assertIsNone(chosen)
        self.assertEqual(report['status'], 'missing_site')

    def test_five_sites_with_four_upper_corners_and_resume(self):
        demo = self.box(.06)
        self.assertEqual([len(row) for row in demo.target_candidates(binding(5))[0]], [4]*5)
        base = Path(self.config['baseline'])/'box/0'
        base.mkdir(parents=True)
        batch.checkpoint(base/'source.json', dict(self.it, pose=str(demo.pose_path),
                         recording=str(demo.folder), files=demo.hashes))
        model = mujoco.MjModel.from_xml_path(str(self.xml))
        with (patch.object(batch, 'get_hand', side_effect=lambda n, root: binding(n)),
              patch.object(batch, 'make_scene', return_value=(self.xml, model)),
              patch.object(recovery, 'rank', return_value=dict(winner=0)) as rank):
            for _ in range(2):
                pair, = batch.run_group(self.root, self.config, self.it, [5])
                self.assertEqual(pair['stage'], 'targets_ready', pair)
            self.assertEqual(rank.call_count, 1)
        with np.load(self.root/batch.METHOD/'box/0/5f/targets.npz') as z:
            original = demo.vertices[demo.faces[z['triangle_id']]]
            np.testing.assert_allclose(np.einsum('ij,ijk->ik', z['barycentric'], original), z['point_object'])
            self.assertTrue(z['face_sample'].any())
            self.assertEqual(z['source_frame_ids_per_finger'].tolist(), [10]*5)
            i, j = np.triu_indices(5, 1)
            centers = z['aligned_centers_object_m']
            self.assertGreaterEqual(np.linalg.norm(centers[i]-centers[j], axis=1).min(), .008)

    def test_correct_height_and_bound_retry_tilt(self):
        demo = self.box(.06)
        before = demo.pose.copy()
        before[2,3] -= .0014
        np.testing.assert_allclose(support_pose.at_table(demo.vertices, before), demo.pose)
        before[:3,:3] = Rotation.from_euler('y', 8, degrees=True).as_matrix()
        self.assertIsNone(support_pose.nearby_support(demo.vertices, np.zeros(3), before, 5.))
        attempts = []
        model = mujoco.MjModel.from_xml_path(str(self.xml))
        def mock_settle(model, hand, pose, wrist, controls, **kwargs):
            self.assertEqual(kwargs['speed_limits'], (.005, .1))
            if len(attempts) == 1:
                raise RuntimeError('Failed to settle the free object on the table')
            return pose, wrist, {}
        with patch.object(support_pose, 'register_on_support', side_effect=mock_settle):
            out = support_pose.settle(demo, model, binding(3), before, self.config['settling'], attempts)
        np.testing.assert_allclose(out, demo.pose, atol=1.e-12)
        self.assertEqual([a['status'] for a in attempts], ['unsettled', 'accepted'])
        self.assertAlmostEqual(attempts[1]['tilt_deg'], 8.)
        with patch.object(support_pose, 'register_on_support', return_value=(before, None, {})):
            self.assertIsNone(support_pose.settle(demo, model, binding(3), before, self.config['settling'], []))

    def test_repaired_pose_is_isolated_and_checked_on_reuse(self):
        demo = self.box(.06)
        self.config['blocked_inputs']['box/0'] = support_pose.input_hashes(self.config['batch'], self.it)
        folder = self.root/'out'
        (folder/'box/0').mkdir(parents=True)
        def mock_repair(mesh, model, hand, before, settings, attempts):
            attempts.append(dict(kind='height'))
            return demo.pose
        with (patch.object(support_pose, 'make_scene', return_value=(self.xml, None)),
              patch.object(support_pose, 'get_hand', return_value=binding(3)),
              patch.object(support_pose, 'settle', side_effect=mock_repair) as repair):
            for _ in range(2):
                fixed = batch.load_demo(None, folder, self.it, config=self.config)
                self.assertEqual(fixed.pose_kind, 'height')
                self.assertEqual(fixed.pose_path, folder/'box/0/settled_pose.npy')
            self.assertEqual(repair.call_count, 1)
            np.save(fixed.pose_path, np.eye(4))
            with self.assertRaisesRegex(ValueError, 'Changed recovered pose'):
                batch.load_demo(None, folder, self.it, config=self.config)
        np.testing.assert_array_equal(np.load(demo.pose_path), demo.pose)

    def test_both_speed_limits_reset_the_continuous_support_window(self):
        joint = SimpleNamespace(qposadr=[0], dofadr=[0])
        model = SimpleNamespace(opt=SimpleNamespace(timestep=.1), geom_rbound=[.04],
                                body=lambda name: SimpleNamespace(id=0), joint=lambda name: joint)
        hand = SimpleNamespace(joint_names=[], controls_to_qpos=lambda c: [])
        data = SimpleNamespace(qpos=np.array([0.,0.,0.,1.,0.,0.,0.]), qvel=np.zeros(6), ctrl=np.zeros(0),
                               time=0., ncon=1, contact=[SimpleNamespace(geom1=0, geom2=1)])
        speeds = iter([(.006,0.), (0.,0.), (0.,.11), (0.,0.), (0.,0.), (0.,0.)])
        def step(model, data):
            data.time += .1
            data.qvel[0], data.qvel[3] = next(speeds)
        with (patch.object(open_closure, 'mujoco') as mj, patch.object(open_closure, 'set_free'),
              patch.object(open_closure, 'body_pose', return_value=np.eye(4))):
            mj.MjData.return_value = data
            mj.mj_step.side_effect = step
            mj.mj_contactForce.side_effect = lambda m,d,i,w: w.fill(1.)
            _, _, info = open_closure.register_on_support(
                model, hand, np.eye(4), np.eye(4), np.zeros(0), duration=1.,
                support_geoms=(0,1), settled_for_s=.3, speed_limits=(.005,.1))
        self.assertAlmostEqual(info['settle_s'], .6)
        self.assertEqual(info['linear_m_s'], 0.)
        self.assertEqual(info['angular_rad_s'], 0.)

    def test_no_stable_pose_keeps_four_input_failures_in_full_report(self):
        with patch.object(batch, 'load_demo', side_effect=support_pose.Unsettled('timeout')):
            pairs = batch.run_group(self.root, self.config, self.it, list(HANDS))
        old, new = {}, {}
        for pair in pairs:
            n = pair['fingers']
            key = pair['case'], n
            prior = recorded(self.it, n, 'input_blocked')
            old[key] = dict(recovery_batch.baseline_row(self.root, self.it, n, prior, 'full'), method='D')
            new[key] = batch.result(self.root, pair, old[key], 'full')
            self.assertFalse(new[key]['dot_attempted'])
        with redirect_stdout(io.StringIO()):
            batch.publish(self.root, old, new, 'full')
        with (self.root/'by_hand.csv').open(encoding='utf-8-sig') as stream:
            overall = list(csv.DictReader(stream))[1]
        self.assertEqual((overall['planned'], overall['input_blocked'], overall['placed']), ('4','4','0'))
        self.assertIn('0/4 (0.0%)', (self.root/'report.md').read_text())
