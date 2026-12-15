"""Local synthetic checks. No video prediction, HRDexDB simulation or real model loading."""
from contextlib import redirect_stdout
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from test_compare_physics import XML, hand, toy
from video_grasps.compare import recovery
from video_grasps.compare.full import checkpoint, read
from video_grasps.files import digest
from video_grasps.tactohand import experiment as exp, predict


class TestTactoHand(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_right_gate_and_conditional_probability(self):
        import torch
        gate = torch.tensor([[[8., 0.], [8., -1.], [8., 1.]]])
        contact = torch.zeros(1, 3, 2, 778)
        contact[0, :, 0] = 8.
        contact[0, 1, 1, 700] = 3.
        values = predict.right_contact(dict(contact_gate_10hz=gate, contact_logits_10hz=contact))
        self.assertEqual(values.shape, (3, 778))
        self.assertAlmostEqual(values[0,0], .25)
        self.assertAlmostEqual(values[1,700], float(torch.sigmoid(gate[0,1,1])*torch.sigmoid(contact[0,1,1,700])))

    def test_three_offset_alignment_and_overlap(self):
        def decode(ids):
            self.assertTrue(np.all(np.diff(ids)==3))
            self.assertLessEqual(len(ids), 32)
            return np.tile((ids/400).astype('f')[:,None], (1,778))
        for n in (3, 4, 71, 96, 97, 257, 300):
            actual = predict.interleave(n, decode)
            np.testing.assert_allclose(actual[:, 0], np.arange(n)/400)
        def code(ids):
            return np.full((len(ids),778), ids[0]/400, dtype='f')
        x = predict.interleave(144, code)
        self.assertEqual(x[23*3,0], 0)
        self.assertAlmostEqual(x[24*3,0], 48/400)
        with self.assertRaises(ValueError):
            predict.interleave(10, lambda ids: np.full((len(ids),778), np.nan, 'f'))

    def test_cache_metadata_and_ids_fail_closed(self):
        p = self.folder/'contacts/box/0/tactohand.npz'
        meta = dict(frames=3, case='box/0', geometry_sha256='mesh')
        prob = np.full((3, 778), .65, 'f')
        predict.save_probs(p, meta, prob)
        np.testing.assert_array_equal(predict.read_probs(p, meta), prob)
        with self.assertRaises(ValueError):
            predict.read_probs(p, dict(meta, case='wrong/0'))
        with np.load(p) as f:
            corrupt = dict(f)
        np.savez(p, **dict(corrupt, source_frame_ids=[0,1,3]))
        with self.assertRaises(ValueError):
            predict.read_probs(p, meta)

    def test_hard_projection_and_soft_evidence(self):
        demo = toy()
        p = np.array([[.8,0.,.51],[.52,.9,.1],[0.,0.,0.]], 'f')
        xyz = np.tile(demo.vertices[None], (3,1,1))
        local = xyz.copy()
        local[0,0,2] += .03
        g = dict(source_frame_ids=demo.frame_ids, finger_labels=np.arange(3), contact_points_object=xyz,
                 raw_mano_cv=local, object_pose_cv=np.tile(np.eye(4), (3,1,1)),
                 moved_vertices=np.zeros_like(p, bool), contact_mask=np.linalg.norm(local-xyz,axis=-1)<.006)
        exp.observations('TH_6mm', demo, p, g)
        self.assertEqual(demo.variant_info['active_frames'], [1,1,0,0,0])
        exp.observations('TH_C', demo, p, g)
        np.testing.assert_array_equal(demo.clouds[0][1], [8,10])
        self.assertIsNone(demo.variant_weights)
        exp.observations('TH_D', demo, p, g)
        self.assertEqual(demo.variant_info['active_frames'], [3,3,3,0,0])
        self.assertGreater(demo.variant_weights[0][1], demo.variant_weights[0][0])
        with self.assertRaises(ValueError):
            exp.observations('TH_C', demo, p, dict(g, source_frame_ids=[9,10,15]))

    def test_separate_trial_source_and_resume(self):
        root = self.folder/'run'
        demo = toy()
        demo.frame_ids = np.arange(3)
        demo.folder = self.folder
        demo.hashes = {'geometry.npz':'mesh'}
        demo.contact_source = 'geometry_only'
        points = np.zeros((3,778,3))
        points[:,:3] = demo.vertices
        labels = np.full(778, -1)
        labels[:3] = [0,1,2]
        np.savez(self.folder/'geometry.npz', source_frame_ids=demo.frame_ids, finger_labels=labels,
                 contact_points_object=points, contact_mask=np.ones((3,778),bool))
        meta = dict(frames=3, case='box/0', geometry_sha256='mesh')
        item = dict(case='box/0', object='box', episode=0, split='unseen')
        pred = self.folder/'th.npz'
        predict.save_probs(pred, meta, np.full((3,778), .8, 'f'))
        cfg = dict(shared_alpha=.25, baseline=str(self.folder), mode='targets', options=6, budget=24,
                   predictions={'box/0':digest(pred)})
        xml = self.folder/'scene.xml'
        xml.write_text(XML)
        def load(base, output, record, *, contact_source):
            self.assertEqual(contact_source,'geometry_only')
            checkpoint(output/record['case']/'source.json', dict(contact_source=contact_source))
            return demo
        with (patch.object(exp, 'path_for', return_value=pred),
              patch.object(exp, 'load_paired', side_effect=load) as loader,
              patch.object(recovery, 'get_hand', return_value=hand(2)),
              patch.object(recovery, 'make_scene', return_value=(xml,None)),
              patch.object(recovery, 'rank', return_value=dict(winner=0))):
            for _ in range(2):
                pair, = exp.run_group(root, 'TH_C', cfg, item, [2], meta, digest(pred))
                self.assertNotIn('error', pair)
                self.assertEqual(pair['stage'], 'targets_ready')
            self.assertEqual(loader.call_count,1)
        dst = root/'TH_C/box/0'
        self.assertEqual(read(dst/'source.json')['tactohand_sha256'], digest(pred))
        with np.load(dst/'2f/targets.npz') as f:
            self.assertEqual(str(f['contact_source']), 'TH_C')
            self.assertNotIn('haco_sha256',f)

    def test_blocked_denominator_and_joined_controls(self):
        root = self.folder
        cfg = dict(mode='full',pilot=False,methods=exp.METHODS)
        prior = dict(case='x/0', fingers=2, stage='input', method='KP', targets_ok=False, placed=False,
                     balanced=None, dot_attempted=False, dot_ok=False, hand_evaluated=False, hand_ok=False,
                     strict_ok=False, error='blocked')
        arms = {m:dict(prior,method=m) for m in ['KP',*exp.METHODS]}
        with patch.object(exp,'ROOT',root), redirect_stdout(io.StringIO()):
            exp.publish(root,cfg,{('x/0',2):arms})
        with (root/'summary.csv').open(encoding='utf-8-sig') as f:
            self.assertEqual([r['method'] for r in csv.DictReader(f)],['HACO_6mm',*exp.METHODS])
        self.assertIn('0/1 (0.0%)',(root/'report.md').read_text())

    def test_matched_six_conditions_without_partial_haco(self):
        base = self.folder/'runs/recovery_abcd_all_full'
        base.mkdir(parents=True)
        controls = dict(mode='full', methods=recovery.METHODS)
        cfg = dict(mode='full', pilot=False, methods=exp.METHODS, predictions={'box/0':'hash'})
        for key in ('reference_summary','reference_manifest','shared_alpha','weight','options','budget',
                    'mujoco','torch','linkage_sha256'):
            controls[key] = cfg[key] = 'same'
        checkpoint(base/'config.json', controls)
        ident = dict(case='box/0', object='box', fingers=2, episode=0, split='unseen', hand='example')
        prior = dict(ident, method='KP', stage='targets', placed=False, balanced=None, targets_ok=False,
                     dot_attempted=False, dot_ok=False, hand_evaluated=False, hand_ok=False, strict_ok=False,
                     error='')
        def write_pair(folder, method, evidence):
            file = folder/method/'box/0/2f/result.json'
            file.parent.mkdir(parents=True)
            checkpoint(file, dict(ident, stage='dot', evidence=dict(active_frames=[1]*5, **evidence),
                                  selection=dict(placed=True, balanced=False), dot_success=False))
        for label in exp.METHODS:
            write_pair(self.folder, label, dict(contact_source=label, tactohand_sha256='hash'))
        write_pair(base,'C',dict(contact_source=recovery.METHODS['C']))
        with patch.object(exp,'ROOT',self.folder), redirect_stdout(io.StringIO()):
            self.assertIsNone(exp.controls(cfg, {('box/0',2):{'KP':prior}}))
            write_pair(base,'D',dict(contact_source=recovery.METHODS['D']))
            exp.publish(self.folder, cfg, {('box/0',2):{'KP':prior}})
        with (self.folder/'summary.csv').open(encoding='utf-8-sig') as stream:
            self.assertEqual([r['method'] for r in csv.DictReader(stream)],
                             ['HACO_6mm','HACO_C','HACO_D','TH_6mm','TH_C','TH_D'])
        text = (self.folder/'report.md').read_text()
        self.assertIn('| C | DOT 배치 |',text)
        self.assertIn('| D | 손 인양 |',text)


if __name__ == '__main__':
    unittest.main()
