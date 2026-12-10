"""Regression checks for material pad-only contact scoring on a finite surface region."""
import unittest

import numpy as np
from grasp_retargeting.native_hands import NativeHand, model_dir, source_entries

from video_grasps.stage01_retarget.pad_contact import ContactRegion, PadContactFit, _region_loss
from video_grasps.stage02_fingertips.pads import in_pad_neighborhood
from video_grasps.stage03_surface_targets.surface import ObjectSurface


class PadContactTests(unittest.TestCase):
    def test_tangential_slip_has_tolerance_but_normal_gap_and_flipped_pad_cost(self):
        axis = np.array([0., 0., -1.])
        region = ContactRegion(np.zeros((1, 3)), -axis[None])
        patch = np.array([[.002, .001, 0.]])
        self.assertAlmostEqual(_region_loss(patch, axis, region), 0.)
        self.assertGreater(_region_loss(patch + [0, 0, .002], axis, region), 0.)
        self.assertGreater(_region_loss(patch + [.004, 0, 0], axis, region), 0.)
        self.assertGreater(_region_loss(patch, -axis, region), _region_loss(patch, axis, region))

    def test_contact_region_can_be_met_at_one_demonstrated_location(self):
        region = ContactRegion(np.array([[0., 0., 0.], [.02, 0., 0.]]), np.tile([0., 0., 1.], (2, 1)))
        witnesses = np.tile([.02, 0., 0.], (64, 1))
        axis = np.array([0., 0., -1.])
        self.assertEqual(_region_loss(witnesses, axis, region), 0.)
        # One isolated vertex cannot satisfy a finite patch.
        witnesses[1:, 2] = .004
        self.assertGreater(_region_loss(witnesses, axis, region), 0.)

    def test_measured_anchor_and_normals_respect_the_proxy_reference_neighborhood(self):
        # Reversed winding on a measured open triangle close to the upper hull.
        planes = np.array([[0., 0., 1., 0.]])
        vertices = np.array([[-.1, -.1, -.001], [0, .1, -.001], [.1, -.1, -.001]])
        surface = ObjectSurface(vertices, np.array([[0, 1, 2]]), planes)
        targets = np.array([[0., 0., 0.], [.25, 0, 0.]])
        region = ContactRegion.from_reference(targets, planes, surface)
        np.testing.assert_allclose(region.points[0], [0, 0, -.001], atol=1e-10)
        np.testing.assert_allclose(region.normals, [[0, 0, 1.], [0, 0, 1.]])
        np.testing.assert_array_equal(region.points[1], targets[1])

    def test_unsupported_normal_does_not_invent_an_orientation_or_deadband(self):
        region = ContactRegion.from_reference([[0, 0, 0]], np.array([[0., 0., 1., -.05]]), None)
        np.testing.assert_array_equal(region.normals, np.zeros((1, 3)))
        patch = np.array([[0., 0., .001]])
        up = np.array([0., 0., 1.])
        self.assertGreater(_region_loss(patch, up, region), 0.)
        self.assertEqual(_region_loss(patch, up, region), _region_loss(patch, -up, region))

    def test_native_material_patch_transforms_with_distal_body_only(self):
        name = 'shadow_dexee'
        if not (model_dir() / source_entries()[name]['source']['model_file']).is_file():
            self.skipTest('Pinned DexEE model is required')
        hand = NativeHand(name)
        hand.set_qpos(hand.controls_to_qpos(hand.entry['neutral_ctrl']))
        fit = PadContactFit(hand, {})
        self.assertEqual(fit.loss(np.eye(4), {}), 0.)
        for f, patch in enumerate(fit.patches):
            binding = fit.binding
            self.assertTrue(in_pad_neighborhood(patch, binding.points_body[f], binding.normals_body[f],
                                                binding.interiors_body[f], .020).all())
            self.assertEqual(len(patch), fit.settings['samples_per_finger'][f])
            self.assertEqual(fit.settings['visual_patch_geoms'][f], f'F{f}/distal_sensor_geom')
            # Selecting a point of the middle-link visual mesh gives no fingertip credit.
            mid = hand.model.geom(f'F{f}/middle_geom').id
            middle_mesh = hand.geom_mesh(mid)
            middle_point = hand.geom_pose(mid) @ np.r_[middle_mesh.vertices[0], 1.]
            target = ContactRegion(middle_point[None, :3], np.zeros((1, 3)))
            self.assertGreater(fit.loss(np.eye(4), {f: target}), .1)
            body = binding.body_ids[f]
            rot = hand.data.xmat[body].reshape(3, 3)
            position = hand.data.xpos[body]
            moved = np.eye(4)
            moved[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
            moved[:3, 3] = [.3, -.35, .5]
            pad_patch = (patch @ rot.T + position) @ moved[:3, :3].T + moved[:3, 3]
            pad_axis = moved[:3, :3] @ rot @ binding.normals_body[f]
            region = ContactRegion(pad_patch, np.tile(-pad_axis, (len(patch), 1)))
            self.assertAlmostEqual(fit.loss(moved, {f: region}), 0.)
