import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from video_grasps.stage03_surface_targets.robot_contacts import summarize_contacts
from video_grasps.stage05_lift.normal_search import search_normal_loads
from video_grasps.stage06_robot_hand.dot_recording import DotForceRecording


class DotTransferTests(unittest.TestCase):
    def test_no_success_no_transfer(self):
        self.assertIsNone(search_normal_loads(4, lambda values: False))

    def test_repeatable_bounded_search(self):
        tested = []

        def feasible(values):
            tested.append(tuple(values))
            return np.all(values >= [.18, .32, .5, 1.1])

        result = search_normal_loads(4, feasible)
        self.assertIn(tuple(result), tested)
        self.assertEqual(len(tested), len(set(tested)))
        self.assertTrue(np.all(np.array(tested) >= .075))
        self.assertTrue(np.all(np.array(tested) <= 2.5))
        self.assertTrue(feasible(result))
        self.assertTrue(np.all(result < [.23, .37, .55, 1.15]))

    def test_missing_finger_is_not_imputed(self):
        clip = dict(binding=SimpleNamespace(finger_names=("a", "b")))
        obs = dict(points_object_m=np.zeros((2, 2, 3)), outward_normals_object=np.ones((2, 2, 3)),
                   patch_gap_m=np.zeros((2, 2)), facing_cosine=np.ones((2, 2)),
                   candidate_mask=np.array([[True, False], [True, False]]))
        proposals, tokens, weights = summarize_contacts(clip, obs)
        self.assertFalse(proposals[1])
        self.assertTrue(np.isnan(tokens[1]).all())
        np.testing.assert_allclose(weights.sum(axis=0), [1., 0.])

    def test_force_frame_and_clock(self):
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        goals = np.zeros((5, 4, 3))
        goals[3:, :, 2] = .1
        with tempfile.TemporaryDirectory() as folder:
            np.savez(Path(folder) / "episode.npz", time_s=.002*np.arange(5), start_mode="from_approach",
                     phase=["settle", "approach", "squeeze", "lift", "hold"],
                     probe_goal_world_m=goals, object_rotation_world=np.tile(rotation, (5, 1, 1)),
                     contact_force_on_object_world_n=np.tile([0., 1., 0.], (5, 4, 1)))
            recording = DotForceRecording.load(folder, .002, 4)
            np.testing.assert_allclose(recording.force_object[3, 2], [1., 0., 0.])
            self.assertEqual(recording.wrist_rise[-1], .1)
            with self.assertRaises(ValueError):
                DotForceRecording.load(folder, .004, 4)
            with self.assertRaises(ValueError):
                DotForceRecording.load(folder, .002, 3)
            with self.assertRaises(ValueError):
                recording.index(.003)
