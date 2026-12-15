"""Synthetic paired inputs for the contact-source ablation, without MuJoCo trials."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from video_grasps.compare.ablation import BASE, describe, paired_counts, publish, summarize
from video_grasps.compare.inputs import contact_evidence, vertex_proximity


class ContactSourceTests(unittest.TestCase):
    def test_geometry_without_haco_keeps_only_geometry_mask(self):
        g = dict(contact_mask=np.array([[True, False, True]]),
                 source_frame_ids=np.array([37]), contact_points_object=np.ones((1, 3, 3)))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            mask, points = contact_evidence(g, None, 'geometry_only', folder, 'abc')
            np.testing.assert_array_equal(mask, [[True, False, True]])
            np.testing.assert_array_equal(points, g['contact_points_object'])
            np.savez(folder/'haco_reference.npz', geometry_sha256='abc',
                     source_frame_ids=[37], contact_mask=[[True, True, False]])
            mask, _ = contact_evidence(g, None, 'haco', folder, 'abc')
            np.testing.assert_array_equal(mask, [[True, False, False]])
            with self.assertRaises(ValueError):
                contact_evidence(g, None, 'haco', folder, 'different')

    def test_raw_mano_is_inverse_transformed_per_frame_without_convex_or_haco_mask(self):
        pose = np.repeat(np.eye(4)[None], 2, axis=0)
        pose[1, :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        pose[1, :3, 3] = [1., 2., 3.]
        vertices = np.array([[.02, 0., 0.], [0., .04, 0.]])
        mano = np.array([[[.025, 0., 0.], [0., .047, 0.]],
                         [[.96, 2., 3.], [1., 2.028, 3.]]])
        mask, points = contact_evidence(dict(raw_mano_cv=mano, object_pose_cv=pose),
                                        vertices, 'hrdex_proximity', None, None)
        np.testing.assert_array_equal(mask, [[True, False], [True, False]])
        np.testing.assert_array_equal(points[mask], vertices)
        self.assertTrue(np.isnan(points[~mask]).all())
        with self.assertRaises(ValueError):
            vertex_proximity(mano, pose[:1], vertices)

    def test_coverage_and_common_dot_denominators(self):
        common = dict(case='x/0', object='x', episode=0, split='unseen', fingers=3, hand='test')
        lost = dict(common, stage='targets', error='Missing contact evidence for digit 4')
        failed_dot = dict(common, stage='dot', dot_success=False)
        win = dict(common, stage='complete', dot_success=True, physical_success=True)
        fail = dict(win, physical_success=False)
        baseline = [describe(r, BASE, False) for r in [lost, win, win, failed_dot]]
        variant = [describe(r, 'geometry_only', False) for r in [win, fail, lost, failed_dot]]
        comp = paired_counts(list(zip(baseline, variant)), False)
        self.assertEqual((comp['targets_ok_gained'], comp['targets_ok_lost']), (1, 1))
        self.assertEqual(comp['missing_recovered'], 1)
        self.assertEqual(comp['common_evaluated'], 1)
        self.assertEqual((comp['baseline_transfer_pct'], comp['variant_transfer_pct']), (100., 0.))
        stats = summarize(variant, False)
        self.assertEqual((stats['targets_pct'], stats['dot_attempts'], stats['dot_success']), (75., 3, 2))
        self.assertEqual((stats['transfer_pct'], stats['overall_pct']), (50., 25.))
        self.assertIsNone(summarize([baseline[0]], False)['dot_pct'])

    def test_targets_only_preserves_upstream_failures_and_has_no_lift_claim(self):
        r = dict(case='x/0', object='x', episode=0, split='unseen', fingers=5, hand='test')
        base = {('x/0', 5): describe(dict(r, stage='input'), BASE, True)}
        variants = {name: {('x/0', 5): describe(dict(r, stage='input'), name, True)}
                    for name in ['geometry_only', 'hrdex_proximity']}
        with tempfile.TemporaryDirectory() as tmp:
            totals = publish(Path(tmp), base, variants, True)
        self.assertEqual(len(totals), 12)
        self.assertTrue(all(t['input_blocked'] == 1 and 'dot_pct' not in t for t in totals))
        self.assertTrue(describe(dict(r, stage='fit'), BASE, True)['targets_ok'])
