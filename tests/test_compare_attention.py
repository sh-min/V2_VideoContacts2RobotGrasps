"""Synthetic checks only. No HRDexDB observation, grasp trial or trajectory replay."""
import io
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from video_grasps.compare import attention as runner
from video_grasps.compare import attention_training as training
from video_grasps.compare.dot_selection import select_b, v2_pool
from video_grasps.compare.placement import DotPlacement
from video_grasps.compare.physics import checkpoint, publish, read
from video_grasps.stage03_surface_targets.dot_sets import Support, shortlist
from video_grasps.stage03_surface_targets.fingerprint_attention import contact_tokens
from video_grasps.stage03_surface_targets.learned_dots import physics_model, physics_tokens, score_sets
from test_compare_physics import XML, hand, toy


def native_data(n):
    a = np.arange(n)*2*np.pi/n
    normal = np.stack([np.cos(a), np.sin(a), np.zeros(n)], axis=-1)
    x = np.linspace(.018, .045, 15)[:, None, None] * normal
    tokens = contact_tokens(x, np.broadcast_to(normal, x.shape))
    return dict(atlas_tokens=tokens[:8], train_tokens=tokens[8:13], validation_tokens=tokens[13:],
                model_sha256='native', finger_names=list('abcde'[:n]))


class AttentionTests(unittest.TestCase):
    def test_object_folds_are_reproducible_and_group_repeated_clips(self):
        names = ['c', 'a', 'a', 'b', 'd', 'e', 'f']
        assignment = training.folds(names, 3, 3)
        self.assertEqual(assignment, training.folds(names[::-1], 3, 3))
        self.assertEqual(sorted(assignment.values()), [0,0,1,1,2,2])
        with self.assertRaises(ValueError):
            training.folds(['x','x'], 2, 3)

    def test_fusion_shares_kinematic_prior_and_does_not_use_labels(self):
        kin = np.array([.2, .3])
        prior = np.array([0., .1])
        predictions = np.array([.9,.05])
        scores = score_sets(kin, predictions, prior, 1.)
        self.assertEqual(scores['K'].argmin(), 0)
        self.assertEqual(scores['KP'].argmin(), 1)
        same = score_sets(kin, predictions, prior, 0.)
        np.testing.assert_array_equal(same['K'], same['KP'])
        with self.assertRaises(ValueError):
            score_sets(kin, [np.nan,1], prior, 1.)

    def test_shared_pool_includes_original_and_b_winners(self):
        demo = toy()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'scene.xml'
            path.write_text(XML)
            placement = DotPlacement(path, demo)
            pool, anchor, _ = v2_pool(demo, hand(2), placement)
            ix, cost, _ = shortlist(pool, 2, .004, placement.support, anchors=anchor)
            targets, report = select_b(demo, hand(2), placement, pool, anchor, options=6, budget=24)
            np.testing.assert_array_equal(pool['point'][ix[0]], anchor)
            self.assertEqual(len(cost), report['tested'])
            self.assertTrue((pool['point'][ix] == targets['point_object']).all(axis=(1,2)).any())

    def test_candidate_cache_rejects_a_different_reference_winner(self):
        demo = toy()
        demo.pose_path = Path('pose.npy')
        demo.hashes['pose.npy'] = 'pose'
        item = dict(case='box/0')
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(training,'get_hand', return_value=hand(2)),
              patch.object(training,'load_paired', return_value=demo)):
            root = Path(tmp)
            src = root/'B/box/0/2f'
            src.mkdir(parents=True)
            xml = src/'scene.xml'
            xml.write_text(XML)
            placement = DotPlacement(xml,demo)
            pool, anchor, base = v2_pool(demo, hand(2), placement)
            target, report = select_b(demo,hand(2),placement,pool,anchor,options=6,budget=24)
            report.update(baseline=base, sites={k:target[k].tolist() for k in ('point_object','normal_object')})
            checkpoint(src/'selection.json',report)
            training.make_bank(root,root,root,item,[2],6,24)
            path = training.bank_path(root,'box/0',2)
            with np.load(path) as data:
                np.testing.assert_array_equal(data['points'][0],anchor)
                self.assertEqual(len(data['residual']),report['tested'])
            path.unlink()
            report['sites']['normal_object'][0][0] += .01
            checkpoint(src/'selection.json',report)
            with self.assertRaises(ValueError):
                training.make_bank(root,root,root,item,[2],6,24)

    def test_summary_reports_same_pool_separately(self):
        rows = {}
        for i, present in enumerate((True,False)):
            base = dict(split='unseen', placed=present, targets_ok=present, balanced=False, stage='targets')
            rows[str(i),2] = dict(V2=base, B=base, K=base, KP=base)
        rows['1',2]['C'] = base
        with tempfile.TemporaryDirectory() as tmp:
            summary = publish(Path(tmp), rows, ['B','C','K','KP'], 'targets', cohorts=runner.cohorts)
        sizes = {r['scope']:r['planned'] for r in summary
                 if r['split']==r['fingers']=='all' and r['method']=='K'}
        self.assertEqual(sizes, {'v2':2, 'same_candidates':1, 'stage03':1})

    def test_full_report_includes_conditional_and_overall_success(self):
        base = dict(split='unseen', placed=True, targets_ok=True, stage='complete', error='',
                    dot_attempted=True, dot_ok=True, hand_evaluated=True, hand_ok=False,
                    balanced=False, strict_ok=False, winner=0)
        better = dict(base, winner=1, balanced=True, hand_ok=True)
        rows = {('x/0', 2):dict(V2=base, B=base, K=base, KP=better, C=base)}
        config = dict(mode='full', weight=1., shared_alpha=.25, object_folds={'x':0})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            totals = publish(root, rows, ['B','C','K','KP'], 'full', cohorts=runner.cohorts)
            runner.write_report(root,config,rows,totals)
            text = (root/'report.md').read_text()
        self.assertIn('1/1 (100.0%)',text)
        self.assertIn('로봇손 인양은 KP에서 새로 성공한 사례가 1건',text)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'requires torch')
    def test_physical_branch_all_finger_counts_and_input_sensitivity(self):
        import torch
        torch.set_num_threads(1)
        model = physics_model(torch).eval()
        support = Support(np.zeros(3),np.array([0.,0.,1.1772]),.05,.8,.05,5.)
        for n in range(2,6):
            p = np.zeros((1,n,3))
            normals = np.broadcast_to([1,0,0],p.shape)
            x = physics_tokens(p,normals,support)
            self.assertFalse(np.array_equal(x, physics_tokens(p+.001,normals,support)))
            obs = torch.from_numpy(x)
            out = model(obs)
            torch.testing.assert_close(out,model(obs.flip(1)))
            self.assertTrue(torch.isfinite(out).all())
            out.sum().backward()
            self.assertIsNotNone(model.cross.in_proj_weight.grad)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'requires torch')
    def test_tiny_synthetic_cross_fit_scores_resume_and_input_validation(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            demo = toy()
            demo.pose_path = Path('pose.npy')
            demo.hashes['pose.npy'] = 'pose'
            xml = root/'scene.xml'
            xml.write_text(XML)
            placement = DotPlacement(xml, demo)
            q = dict(object_folds={'a':0,'b':1}, seed=1, fk_epochs=1, physics_epochs=1, weight=1.)
            checkpoint(root/'config.json', q)
            pool, anchor, _ = v2_pool(demo, hand(2), placement)
            ix, prior, _ = shortlist(pool, 2, .004, placement.support, anchors=anchor)
            points, normals = pool['point'][ix], pool['normal'][ix]
            labels = [placement.support.solve(p, a)['residual'] for p, a in zip(points, normals)]
            keys = [('a/0',2), ('b/0',2)]
            for case, n in keys:
                training.atomic_npz(training.bank_path(root, case, n), dict(points=points, normals=normals,
                    prior=prior, frame=pool['frame'][ix], hull=pool['hull'][ix], residual=labels,
                    physical=physics_tokens(points, normals, placement.support), model_sha256='native',
                    finger_names=['a','b'], geometry_sha256='mesh', pose_sha256='pose'))
            def fake(n, root):
                binding = hand(2)
                binding.finger_names = list('abcde'[:n])
                return binding
            with (patch.object(training, 'get_hand', fake),
                  patch.object(training, 'fingerprint_data', lambda binding, seed: native_data(len(binding.finger_names)))):
                training.train_and_rank(root, q, keys)
            for case, n in keys:
                for arm in ('K','KP'):
                    _, report = runner.select_learned(root/arm, demo, hand(n), placement, case)
                    weights = torch.load(root/'models'/f"wrench_{report['fold']}.pt", weights_only=True)
                    self.assertNotIn(case[0], weights['train_objects'])
                    self.assertIn(case[0], weights['held_out_objects'])
            with patch.object(training, 'train_kinematics', side_effect=AssertionError):
                training.train_and_rank(root, q, keys)
            rows = {}
            jobs = []
            for case, n in keys:
                item = dict(case=case, object=case[0], episode=0, split='unseen')
                jobs.append((item, [n]))
                row = dict(item, fingers=n, placed=True, targets_ok=True, balanced=True, stage='targets_ready')
                rows[case,n] = dict(V2=dict(row),B=dict(row))
                path = root/'B'/case/'2f'
                path.mkdir(parents=True)
                checkpoint(path/'selection.json',dict(baseline=dict(status='placed')))
            q.update(mode='targets', shared_alpha=.25, reference=str(root), baseline=str(root))
            with (patch.object(runner, 'ProcessPoolExecutor', lambda **kw: ThreadPoolExecutor(max_workers=1)),
                  patch.object(runner, 'load_paired', return_value=demo),
                  patch.object(runner, 'get_hand', side_effect=fake),
                  patch.object(runner, 'make_scene', return_value=(xml, None)),
                  redirect_stdout(io.StringIO())):
                runner.compare(root, q, rows, jobs, 1)
            self.assertEqual(read(root/'KP/a/0/2f/result.json')['stage'], 'targets_ready')
            self.assertTrue((root/'report.md').exists())
            (root/'scores/a/0/2f.npz').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                training.train_and_rank(root, q, keys)
