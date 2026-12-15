import tempfile
import unittest
from pathlib import Path

import numpy as np

from video_grasps.compare.dots import load_candidates
from video_grasps.compare.inputs import Demo, HANDS, load_hand
from video_grasps.compare.prepare import ALLEGRO, DATA, MODELS
from video_grasps.compare.transfer import reference
from video_grasps.files import digest, save_npz


class ComparisonTests(unittest.TestCase):
    def test_load_search_is_bounded(self):
        for count in HANDS:
            angles = 2*np.pi*np.arange(count)/count
            normals = np.column_stack((np.cos(angles),np.sin(angles),np.zeros(count)))
            commands = list(load_candidates(.04*normals, normals, np.zeros(3), count-1))
            self.assertTrue(1 <= len(commands) <= 5)
            for row in commands:
                self.assertEqual(row.shape, (count,))
                self.assertTrue(np.all((row>=.075) & (row<=2.5)))

    def test_unseated_dots_never_become_measured_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/'dot').mkdir()
            for name in ('targets.npz','scene.xml','fit.npz'):
                (folder/name).write_text('unit test')
            targets = dict(finger_names=['a','b'], model_sha256='model', geometry_sha256='geometry',
                           trajectory_sha256=digest(folder/'fit.npz'), point_object=[[-.03,0,0],[.03,0,0]],
                           normal_object=np.array([[-1,0,0],[1,0,0]]))
            time = np.arange(1301)*.002
            save_npz(folder/'dot/episode.npz', dict(targets, time_s=time,
                     phase=np.where(time<=.30, 'settle', 'squeeze'),
                     object_rotation_world=np.tile(np.eye(3),(len(time),1,1))))
            report = dict(timestep_s=.002, lift_command_started=False,
                          targets_sha256=digest(folder/'targets.npz'), scene_sha256=digest(folder/'scene.xml'))
            mode, record, index, moment = reference(folder, targets, report, np.ones(2))
            self.assertEqual(mode, 'command_only_diagnostic')
            self.assertTrue(np.isnan(moment).all())
            self.assertEqual(np.count_nonzero(record.phases=='approach'), 300)
            self.assertEqual(index[-1], 1300)
            self.assertAlmostEqual(record.wrist_rise[-1],.1)
            self.assertTrue(np.all(np.diff(index)>=0))
            targets['model_sha256'] = 'changed'
            with self.assertRaises(ValueError):
                reference(folder, targets, report, np.ones(2))

    @unittest.skipUnless((MODELS/ALLEGRO/'hand.xml').is_file() and (DATA/'apple/source.json').exists(),
                         'Requires the prepared HRDexDB comparison inputs')
    def test_wonik_has_three_distinct_pads_and_real_mesh_targets(self):
        binding = load_hand(3)
        self.assertEqual(binding.hand.name, ALLEGRO)
        self.assertEqual(binding.hand.model.nu, 9)
        self.assertEqual(len(set(binding.geom_ids)),3)
        demo = Demo('apple')
        targets = demo.targets(binding)
        mesh_points = demo.vertices[demo.faces[targets['triangle_id']]]
        self.assertTrue(np.allclose(np.einsum('nij,ni->nj', mesh_points, targets['barycentric']),
                                    targets['point_object']))
        np.testing.assert_allclose(np.linalg.norm(targets['normal_object'], axis=1), 1.)
