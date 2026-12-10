"""Validate source-frame scaling and separation of camera, wrist and finger motion."""

import json
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from video_grasps.stage01_retarget.motion_audit import trajectory_motion


def poses(degrees):
    result = np.tile(np.eye(4), (len(degrees), 1, 1))
    result[:, :3, :3] = Rotation.from_euler('z', degrees, degrees=True).as_matrix()
    return result


class TrajectoryMotionTests(unittest.TestCase):
    def test_frame_gaps_and_camera_motion(self):
        ids = [7, 9, 10]
        camera = poses([0, 43, -51])
        wrist_world = poses([0, 20, 35])
        wrist_world[:, 0, 3] = [0., 1.5, -.3]
        # Per-source-frame joint maxima are 15 and 10 degrees.
        joints = np.deg2rad([[0, 0], [10, 30], [20, 25]])
        tips = np.zeros((3, 2, 3))
        tips[..., 0] = [[0, 0], [.008, .006], [.010, .011]]
        result = trajectory_motion(camera, camera @ wrist_world, joints, tips, ids, 30)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result['transition_count'], 2)
        wrist = result['world_wrist_rotation_deg_per_source_frame']
        self.assertAlmostEqual(wrist['max'], 15)
        self.assertEqual(wrist['worst'], {'from_frame': 9, 'to_frame': 10})
        joint = result['max_joint_change_deg_per_source_frame']
        self.assertAlmostEqual(joint['p95'], np.percentile([15., 10.], 95))
        self.assertEqual(joint['worst'], {'from_frame': 7, 'to_frame': 9, 'joint_index': 1})
        finger = result['local_tip_travel_mm_per_source_frame']
        self.assertAlmostEqual(finger['p95'], np.percentile([4., 3., 2., 5.], 95))
        self.assertEqual(finger['worst'], {'from_frame': 9, 'to_frame': 10, 'finger_index': 1})

    def test_single_frame_returns_no_motion_statistics(self):
        result = trajectory_motion(np.eye(4), poses([0]), [[0]], [[[0, 0, .04]]], [19], 24)
        self.assertEqual(result['transition_count'], 0)
        for key in ('world_wrist_rotation_deg_per_source_frame', 'max_joint_change_deg_per_source_frame',
                    'local_tip_travel_mm_per_source_frame'):
            self.assertEqual(result[key], dict(median=None, p95=None, max=None, worst=None))
        json.dumps(result, allow_nan=False)

    def test_duplicate_ids_and_bad_finger_track(self):
        camera = np.eye(4)
        root = poses([0, 10])
        joints = np.zeros((2, 1))
        tips = np.zeros((2, 1, 3))
        with self.assertRaisesRegex(ValueError, 'source_frame_ids'):
            trajectory_motion(camera, root, joints, tips, [3, 3], 30)
        with self.assertRaisesRegex(ValueError, 'tip_positions_native_m'):
            trajectory_motion(camera, root, joints, tips[:1], [3, 4], 30)
