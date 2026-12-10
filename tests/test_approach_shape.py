"""A soft per-joint bend reference respects scale, hinge direction and contact fade."""
import unittest

import numpy as np
from grasp_retargeting.native_hands import NativeHand, model_dir, source_entries

from video_grasps.stage01_retarget.approach_shape import ApproachShape, chain_bends, human_bends


class BendReferenceTests(unittest.TestCase):
    def test_landmark_order_and_invariance_to_pose_and_individual_link_lengths(self):
        degrees = np.array([[0., 16., 24.], [0., 44., 52.], [0., 6., 42.]])
        directions = np.stack((np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees)), np.zeros_like(degrees)),
                              axis=-1)
        lengths = np.array([[.035, .025, .02], [.031, .018, .015], [.045, .024, .021]])
        joints = np.zeros((2, 21, 3))
        for i, scale in enumerate((np.ones(3), np.array([1.8, 1.1, 2.]))):
            links = directions * (lengths * scale)[..., None]
            fingers = np.concatenate([np.zeros((3, 1, 3)), np.cumsum(links, axis=1)], axis=1)
            if i:
                fingers = fingers[..., [1, 2, 0]] + [.08, -.1, .25]
            joints[i, 1:13] = fingers.reshape(12, 3)
        expected = np.deg2rad(np.diff(degrees, axis=1))
        np.testing.assert_allclose(human_bends(joints), np.stack([expected, expected]), atol=1e-12)

    def test_degenerate_landmarks_mask_only_the_missing_turns(self):
        joints = np.zeros((21, 3))
        joints[1:13, 0] = np.tile([0., .02, .04, .06], 3)
        joints[8] = joints[7]  # Invalid terminal index segment.
        joints[2] = np.nan  # Both thumb turns touch this landmark.
        bends = human_bends(joints)
        np.testing.assert_array_equal(np.isnan(bends), [[True, True], [False, True], [False, False]])
        np.testing.assert_allclose(bends[np.isfinite(bends)], 0.)

    def test_native_turn_direction_is_distinguished_from_its_magnitude(self):
        chain = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [2., 1., 0.]])
        np.testing.assert_allclose(np.rad2deg(chain_bends(chain)), [90., 90.])
        axes = np.tile([0., 0., 1.], (2, 1))
        np.testing.assert_allclose(np.rad2deg(chain_bends(chain, axes)), [90., -90.])

    def test_pinned_tip_offset_direction_and_weighted_deadband(self):
        name = 'shadow_dexee'
        if not (model_dir() / source_entries()[name]['source']['model_file']).is_file():
            self.skipTest('Pinned DexEE model is required')
        hand = NativeHand(name)
        shape = ApproachShape(hand)
        rest = hand.model.qpos0.copy()
        hand.set_qpos(rest)
        at_rest = shape.robot_bends()
        np.testing.assert_allclose(np.rad2deg(at_rest), np.tile([0., -8.88065915], (3, 1)), atol=1e-5)
        self.assertEqual(shape.loss(np.zeros((3, 2)), np.ones(3)), 0.)
        q = rest.copy()
        j2 = hand.model.jnt_qposadr[hand.model.joint('F2/J2').id]
        j3 = hand.model.jnt_qposadr[hand.model.joint('F2/J3').id]
        q[j2], q[j3] = np.deg2rad([50., -30.])
        hand.set_qpos(q)
        np.testing.assert_allclose(shape.robot_bends()[2] - at_rest[2], q[[j2, j3]], atol=1e-9)
        target = np.full((3, 2), np.nan)
        target[2] = np.deg2rad([18., 30.])
        full = shape.loss(target, np.ones(3))
        self.assertGreater(full, 1.)
        self.assertAlmostEqual(shape.loss(target, [.9, 1., .25]), .25 * full)
        self.assertEqual(shape.loss(target, [1., 1., 0.]), 0.)
        q[j2], q[j3] = target[2] - at_rest[2]
        hand.set_qpos(q)
        self.assertAlmostEqual(shape.loss(target, np.ones(3)), 0.)
