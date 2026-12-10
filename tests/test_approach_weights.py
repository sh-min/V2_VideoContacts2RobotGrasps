"""Posture weight follows the observed human digit independently of robot IK."""
import unittest

import numpy as np

from video_grasps.stage01_retarget.approach_weights import approach_weights


class ApproachWeightsTests(unittest.TestCase):
    def geometry(self):
        # Each human finger has a 60 mm chain; fade spans 30 mm beyond contact.
        n = 5
        joints = np.zeros((n, 21, 3))
        joints[:, 1:13, 0] = np.tile([0., .02, .04, .06], 3)
        poses = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
        poses[:, :3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
        poses[:, :3, 3] = [.2, -.1, .5]
        gaps = np.array([[.050, .021, .006], [.036, .021, .006], [.021, .021, .006],
                         [.006, .021, .006], [.050, .021, .006]])
        near = np.tile([.2, .1, -.03], (n, 3, 1))
        raw = near.copy()
        raw[:, :, 0] += gaps
        contacts = np.zeros((n, 3), bool)
        contacts[1, 1] = True
        raw = raw @ poses[:, :3, :3].transpose(0, 2, 1) + poses[:, None, :3, 3]
        return dict(joints_cv=joints, object_pose_cv=poses, finger_labels=np.arange(3),
                    raw_mano_cv=raw, contact_points_object=near, contact_mask=contacts), gaps

    def test_fade_tracks_each_source_finger_and_recovers_on_release(self):
        geometry, source_gaps = self.geometry()
        weights, gaps, source = approach_weights(geometry, [0, 1, 2], .006)
        np.testing.assert_allclose(gaps, source_gaps)
        np.testing.assert_allclose(weights[:, 0], [1, 1, .5, 0, 1], atol=1e-12)
        np.testing.assert_allclose(weights[:, 1], [.5, 0, .5, .5, .5], atol=1e-12)
        np.testing.assert_allclose(weights[:, 2], 0., atol=1e-12)
        self.assertEqual(source, 'source_digit_surface_to_convex_object')

    def test_archived_sparse_reference_points_use_landmarks(self):
        geometry, _ = self.geometry()
        geometry['contact_points_object'][0] = np.nan
        geometry['hull_equations'] = np.array([[0., 0., 1., 0.]])
        weights, _, method = approach_weights(geometry, [0, 1, 2], .006)
        self.assertEqual(method, 'human_landmarks_to_object_support_planes')
        self.assertTrue(np.isfinite(weights).all())
