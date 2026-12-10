"""First proximity is based on triangle distance, digit material and frame order."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from grasp_retargeting.native_hands import NativeHand, model_dir, source_entries

from video_grasps.stage01_retarget.first_touch import TriangleProximity, _first_observations, _material_regions, compare_arrivals


class FirstProximityTests(unittest.TestCase):
    def test_triangle_interior_is_near_without_any_near_vertex(self):
        vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        query = TriangleProximity(vertices, np.array([[0, 0, 0], [0, 1, 2]]))
        points = np.array([[.22, .25, .0015], [.84, .82, .001]])
        self.assertGreater(np.min(np.linalg.norm(vertices-points[0], axis=1)), .30)
        hit = query.witness(points, .002)
        self.assertEqual(hit['object_triangle'], 1)
        self.assertAlmostEqual(hit['gap_mm'], 1.5)
        self.assertIsNone(query.witness(points, .001))
        self.assertIsNone(query.witness(points[1:], .002))

    def test_first_arrival_is_per_finger_and_records_same_frame_ties(self):
        ids = np.array([10, 11, 12, 13, 14, 18])
        valid = np.array([True, True, False, True, True, True])
        events = {0: {'F0': ['pad']}, 1: {'F1': ['pad', 'nonpad']},
                  3: {'F2': ['nonpad']}, 5: {'F3': ['pad']}}
        def frame(i, pending):
            return {name: [dict(region=label) for label in events.get(i, {}).get(name, [])] for name in pending}
        result = _first_observations(ids, valid, ['F0', 'F1', 'F2', 'F3', 'F4'], frame)
        self.assertEqual([(result[f]['region'], result[f]['source_frame_id'], result[f]['onset_censored'])
                          for f in ('F0', 'F1', 'F2', 'F3')],
                         [('pad', 10, True), ('mixed', 11, False), ('nonpad', 13, True), ('pad', 18, True)])
        self.assertIsNone(result['F4'])

    def test_each_native_finger_includes_pad_shell_and_proximal_links(self):
        model = source_entries()['shadow_dexee']['source']['model_file']
        if not (Path(model_dir()) / model).is_file():
            self.skipTest('Pinned DexEE model is required')
        hand = NativeHand('shadow_dexee')
        regions = _material_regions(hand, .020)
        for name, parts in regions.items():
            self.assertEqual({p.geom_name for p in parts if p.region == 'pad'}, {f'{name}/distal_sensor_geom'})
            outer = {p.geom_name for p in parts if p.region == 'nonpad'}
            self.assertTrue({f'{name}/distal_geom', f'{name}/middle_geom', f'{name}/proximal_geom'} <= outer)
            self.assertTrue(all(hand.model.geom_group[p.geom_id] == 0 for p in parts))

    def test_full_comparison_on_two_artificial_native_poses(self):
        name = 'shadow_dexee'
        if not (Path(model_dir()) / source_entries()[name]['source']['model_file']).is_file():
            self.skipTest('Pinned DexEE model is required')
        hand = NativeHand(name)
        q = hand.controls_to_qpos(hand.entry['neutral_ctrl'])
        hand.set_qpos(q)
        sensor = next(p for p in _material_regions(hand, .020)['F0'] if p.region == 'pad')
        pose = hand.geom_pose(sensor.geom_id)
        pad_sample = pose[:3, :3] @ sensor.points[0] + pose[:3, 3]
        ids = np.array([10, 11])
        with TemporaryDirectory() as tmp:
            baseline, candidate = (Path(tmp) / label for label in ('baseline', 'candidate'))
            baseline.mkdir()
            candidate.mkdir()
            np.savez(baseline / 'geometry.npz', source_frame_ids=ids, object_pose_cv=np.stack([np.eye(4)] * 2),
                     object_vertices=[[-.001, -.001, 0], [.001, -.001, 0], [0, .001, 0]],
                     object_faces=[[0, 1, 2]])
            shutil.copyfile(baseline / 'geometry.npz', candidate / 'geometry.npz')
            for run in (baseline, candidate):
                roots = np.stack([np.eye(4)] * 2)
                roots[:, 0, 3] = 5.
                if run == candidate:
                    roots[1, :3, 3] = -pad_sample
                np.savez(run / 'trajectory.npz', embodiment=name, source_frame_ids=ids, valid=[True, True],
                         qpos=np.stack([q, q]), root_pose_cv=roots, joint_names=hand.joint_names,
                         source_revision=hand.entry['source']['revision'])
                (run / 'native_model.json').write_text(json.dumps(hand.entry))
            report = compare_arrivals(baseline, candidate, pad_neighborhood_m=.020, max_gap_m=.002)
            self.assertIsNone(report['baseline']['first_observed']['F0'])
            observation = report['candidate']['first_observed']['F0']
            self.assertEqual(observation['source_frame_id'], 11)
            self.assertFalse(observation['onset_censored'])
            self.assertIn('pad', [part['region'] for part in observation['parts']])
