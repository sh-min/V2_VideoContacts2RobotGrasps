"""Synthetic masks, frozen toy models and static geometry only."""
from collections import Counter
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from test_compare_attention import native_data
from test_compare_physics import XML, hand, toy
from video_grasps.compare import recovery as pilot
from video_grasps.compare.placement import DotPlacement


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_hard_thresholds_preserve_penetration_and_c_uses_haco_only(self):
        h = np.array([[1,1,1,1,1,0]], bool)
        g = np.array([[1,0,0,0,1,1]], bool)
        moved = np.array([[0,0,0,0,1,0]], bool)
        dist = np.array([[.006, .008, .010, .011, .016, .001]])
        for m, expected in [('A', [1,1,0,0,1,0]), ('B', [1,1,1,0,1,0]), ('C', h[0])]:
            mask, weights = pilot.evidence(m, h, g, h.astype(float), dist, moved)
            np.testing.assert_array_equal(mask[0], expected)
            self.assertIsNone(weights)
        mask, weights = pilot.evidence('D', h, g, h.astype(float), dist, moved)
        self.assertTrue(mask.all())
        self.assertGreater(weights[0, 4], weights[0, 2])
        self.assertGreater(weights[0, 2], weights[0, 3])
        empty = np.zeros_like(h)
        mask, _ = pilot.evidence('D', empty, empty, empty.astype(float), np.full(h.shape, .04), empty)
        self.assertFalse(mask.any())

    def test_soft_confidence_changes_frame_choice_without_changing_mesh(self):
        demo = toy()
        points = demo.vertices.copy()
        demo.clouds[0] = (np.array([points[0], points[0]+[0,.002,0]]), np.array([8,10]))
        self.assertEqual(demo.target_candidates(hand(2))[2][0][0], 8)
        frames = demo.target_candidates(hand(2), weights=[[.31, .99], [1.]])[2]
        self.assertEqual(frames[0][0], 10)
        np.testing.assert_array_equal(points, demo.vertices)
        with self.assertRaises(ValueError):
            demo.target_candidates(hand(2), weights=[[0, .9], [1.]])

    def test_projection_uses_object_coordinates_and_original_frame_ids(self):
        pose = np.repeat(np.eye(4)[None], 3, axis=0)
        pose[:, :3, 3] = [.12, -.31, .22]
        pose[:, :2, :2] = [[0., -1.], [1., 0.]]
        points = np.tile(toy().vertices[None], (3,1,1))
        local = points.copy()
        local[:, 1, 0] += [.011, .007, .009]
        raw = local @ pose[:, :3, :3].transpose(0,2,1) + pose[:, None, :3, 3]
        g = np.ones((3,3), bool)
        g[:, 1] = False
        np.savez(self.root/'geometry.npz', object_pose_cv=pose, raw_mano_cv=raw,
                 contact_points_object=points, finger_labels=np.arange(3), contact_mask=g,
                 moved_vertices=np.zeros_like(g))
        np.savez(self.root/'haco_reference.npz', contact_mask=np.ones_like(g), probabilities=np.ones(g.shape))
        for method, expected in [('A', [10]), ('B', [10,15]), ('C', [8,10,15])]:
            demo = toy()
            demo.folder = self.root
            demo.clouds[1] = (np.empty((0,3)), np.empty(0))
            _, info = pilot.observations(demo, method, dict(cause='haco_only', digit=1), [1,2,0])
            points_used, frames = demo.clouds[1]
            np.testing.assert_array_equal(frames, expected)
            np.testing.assert_allclose(points_used, points[:len(frames), 1])
            self.assertAlmostEqual(info['min_haco_gap_mm'], 7.)

    def test_cause_and_paired_denominators(self):
        h = np.eye(2, dtype=bool)
        self.assertEqual(pilot.failure_kind(h, ~h), 'vertex_mismatch')
        self.assertEqual(pilot.failure_kind(h[:,:1], h[:,1:]), 'frame_mismatch')
        self.assertEqual(Counter(n for _, n, _, _ in pilot.PILOT), {2:3,3:3,4:3,5:3})
        self.assertEqual(len({c for c, *_ in pilot.PILOT}), 12)
        rows = []
        for case, n, digit, cause in pilot.PILOT:
            for m in pilot.METHODS:
                pair = dict(case=case, fingers=n, hand='mock', stage='targets',
                            selection=dict(placement='missing_site', placed=False),
                            evidence=dict(active_frames=[0]*5))
                sample = dict(digit=digit, cause=cause)
                rows.append(pilot.result_row(self.root, m, sample, pair))
        rows[0].update(recovered=True, placed=True, dot_ok=True)
        with redirect_stdout(io.StringIO()):
            pilot.publish(self.root, rows, 'full')
        report = (self.root/'report.md').read_text()
        self.assertIn('1/12 (8.3%)', report)
        self.assertIn('0/12 (0.0%)', report)
        self.assertIn('1/8 (12.5%)', report)
        self.assertIn('0/4 (0.0%)', report)
        with self.assertRaises(ValueError):
            pilot.publish(self.root, rows[:-1], 'full')

    def test_paired_trial_saves_and_resumes_without_replacing_inputs(self):
        item = dict(case='box/0', object='box', episode=0, split='unseen')
        sample = dict(item=item, digit=1, cause='haco_only', fingers=2)
        cfg = dict(shared_alpha=.25, baseline=str(self.root/'baseline'), mode='targets', options=6, budget=24)
        xml = self.root/'scene.xml'
        xml.write_text(XML)
        demo = toy()

        def fake_loader(baseline, root, record, *, contact_source):
            pilot.checkpoint(root/record['case']/'source.json',
                             dict(active_frames=[1,0], active_vertex_samples=[1,0], contact_source=contact_source))
            return demo

        info = dict(active_frames=[1,1], active_vertex_samples=[1,1], contact_source='haco_8mm')
        with (patch.object(pilot, 'load_paired', side_effect=fake_loader) as loader,
              patch.object(pilot, 'observations', return_value=(None, info)),
              patch.object(pilot, 'get_hand', return_value=hand(2)),
              patch.object(pilot, 'make_scene', return_value=(xml, None)),
              patch.object(pilot, 'rank', return_value=dict(winner=0))):
            pair = pilot.run_trial(self.root, 'A', sample, cfg)
            self.assertEqual(pair.get('error'), None)
            self.assertEqual(pair['stage'], 'targets_ready')
            self.assertEqual(pair, pilot.run_trial(self.root, 'A', sample, cfg))
            self.assertEqual(loader.call_count, 1)
        folder = self.root/'A/box/0'
        self.assertEqual(pilot.read(folder/'source.json')['baseline_active_frames'], [1,0])
        with np.load(folder/'2f/targets.npz') as saved:
            self.assertEqual(str(saved['contact_source']), 'haco_8mm')

    def test_frozen_selector_ignores_training_objects_and_handles_empty_pool(self):
        import torch
        models = self.root/'models'
        models.mkdir()
        np.savez(models/'fingerprints_2.npz', **native_data(2), human_fingers=[0,1],
                 schema=pilot.fk.SCHEMA, finger_count=2)
        torch.save(dict(schema=pilot.fk.SCHEMA, models={2:'native'},
                        weights=pilot.fk.model_factory(torch).state_dict()), models/'kinematic.pt')
        torch.save(dict(schema='wrench_log1p_v1', train_objects=['train'], held_out_objects=['box'],
                        weights=pilot.physics_model(torch).state_dict()), models/'wrench_0.pt')
        self.addCleanup(pilot.frozen.cache_clear)
        xml = self.root/'scene.xml'
        xml.write_text(XML)
        demo = toy()
        placement = DotPlacement(xml, demo)
        config = dict(options=6, budget=24, reference=str(self.root),
                      object_folds={'train':0, 'box':0, 'new':0}, weight=1.)
        pair = dict(fingers=2, object='box', evidence=dict(contact_source='haco_8mm'))
        _, targets, report = pilot.select(demo, hand(2), placement, None, config, pair)
        self.assertEqual(report['status'], 'placed')
        self.assertEqual(targets['contact_source'], 'haco_8mm')
        with self.assertRaises(ValueError):
            pilot.select(demo, hand(2), placement, None, config, dict(pair, object='train'))
        with self.assertRaises(ValueError):
            pilot.select(demo, hand(2), placement, None, config, dict(pair, object='new'))
        config['unranked_objects'] = ['new', 'train']
        _, _, cold = pilot.select(demo, hand(2), placement, None, config, dict(pair, object='new'))
        self.assertEqual(cold['status'], 'placed')
        with self.assertRaises(ValueError):
            pilot.select(demo, hand(2), placement, None, config, dict(pair, object='train'))
        demo.clouds[1] = (np.empty((0,3)), np.empty(0))
        with patch.object(pilot, 'rank', side_effect=AssertionError):
            _, targets, report = pilot.select(demo, hand(2), placement, None, config, pair)
        self.assertIsNone(targets)
        self.assertEqual(report['status'], 'missing_site')
