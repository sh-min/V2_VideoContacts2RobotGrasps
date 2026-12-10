import unittest

import numpy as np
import trimesh

from video_grasps.stage01_retarget.haco_targets import (
    FRONT_LAYER, REAR_LAYER, UNKNOWN_LAYER, camera_layers, haco_regions,
)
from video_grasps.stage03_surface_targets.surface import ObjectSurface


def cube_surface(*, open_front=False, reverse_faces=False):
    mesh = trimesh.creation.box(extents=[.1, .1, .1])
    equations = np.c_[np.r_[np.eye(3), -np.eye(3)], np.full(6, -.05)]
    faces = mesh.faces[mesh.face_normals[:, 2] > -.9] if open_front else mesh.faces
    if reverse_faces:
        faces = faces[:, ::-1]
    return ObjectSurface(mesh.vertices, faces, equations)


def translated_pose():
    pose = np.eye(4)
    pose[:3, 3] = [0., 0., .5]
    return pose


def demo(local, digit_labels):
    pose = translated_pose()
    raw = np.full((1, 778, 3), .5)
    labels = np.full(778, -1)
    raw[0, :len(local)] = local + pose[:3, 3]
    labels[:len(local)] = digit_labels
    geometry = {'raw_mano_cv': raw, 'finger_labels': labels, 'object_pose_cv': pose[None]}
    confidence = np.zeros(raw.shape[:2])
    confidence[0, :len(local)] = .95
    return geometry, confidence


class HacoTargetTests(unittest.TestCase):
    def test_same_mesh_surface_can_be_front_or_rear_from_different_cameras(self):
        surface = cube_surface()
        points = np.array([[.01, .01, -.05], [-.01, .01, .05], [.25, .25, 0.], [.0, .0, .10]])
        normals = np.array([[0., 0., -1.], [0., 0., 1.], [0., 0., 1.], [0., 0., -1.]])
        pose = translated_pose()
        np.testing.assert_array_equal(camera_layers(surface, points, pose, normals=normals),
                                      [FRONT_LAYER, REAR_LAYER, UNKNOWN_LAYER, UNKNOWN_LAYER])
        pose[:3, :3] = np.diag([-1., 1., -1.])
        np.testing.assert_array_equal(camera_layers(surface, points, pose, normals=normals),
                                      [REAR_LAYER, FRONT_LAYER, UNKNOWN_LAYER, UNKNOWN_LAYER])

    def test_hole_does_not_turn_back_face_into_visible_contact(self):
        surface = cube_surface(open_front=True)
        layers = camera_layers(surface, np.array([[.0, .0, .05]]), translated_pose(),
                               normals=np.array([[0., 0., 1.]]))
        np.testing.assert_array_equal(layers, [UNKNOWN_LAYER])

    def test_no_intersections_has_no_layer_evidence(self):
        labels = camera_layers(cube_surface(), np.array([[.3, .4, .01]]), translated_pose())
        np.testing.assert_array_equal(labels, [UNKNOWN_LAYER])

    def test_anchors_recover_the_original_triangles_and_keep_geometric_support(self):
        surface = cube_surface(reverse_faces=True)
        local = np.array([[.008, .005, .055], [.012, -.002, .053], [.004, .011, .054],
                          [0., 0., 0.], [.0, .0, .08], [.0, .0, -.054]])
        geom, probability = demo(local, [1, 1, 1, 1, 1, 0])
        mask = np.ones_like(probability, dtype=bool)
        mask[0, 2] = False
        frame, = haco_regions(geom, probability, surface=surface, contact_mask=mask, human_fingers=(1, 0))
        rear, front = frame[0], frame[1]
        self.assertEqual(rear.dominant_layer, REAR_LAYER)
        self.assertEqual(front.dominant_layer, UNKNOWN_LAYER)  # One point cannot establish a dominant side.
        np.testing.assert_array_equal(np.sort(rear.human_vertex_ids), [0, 1])
        np.testing.assert_array_equal(front.human_vertex_ids, [5])
        np.testing.assert_allclose(rear.normals, [[0, 0, 1], [0, 0, 1]], atol=1e-10)
        np.testing.assert_array_equal(front.layer, [FRONT_LAYER])
        np.testing.assert_allclose((surface.mesh.triangles[rear.triangle_ids] * rear.barycentric[..., None]).sum(1),
                                   rear.points, atol=1e-10)

    def test_mixed_side_keeps_both_patches_without_a_forced_layer(self):
        surface = cube_surface()
        geom, probability = demo(np.array([[.011, .003, .053], [.012, .006, .054],
                                           [-.01, -.008, -.053], [-.014, -.004, -.054]]), [2, 2, 2, 2])
        frame, = haco_regions(geom, probability, surface=surface)
        self.assertEqual(frame[2].dominant_layer, UNKNOWN_LAYER)
        np.testing.assert_array_equal(np.sort(frame[2].layer), [FRONT_LAYER, FRONT_LAYER, REAR_LAYER, REAR_LAYER])

    def test_incompatible_contact_archive_is_rejected(self):
        surface = cube_surface()
        geom, probability = demo(np.array([[.01, .01, .05]]), [1])
        with self.assertRaisesRegex(ValueError, 'aligned'):
            haco_regions(geom, probability[:, :-1], surface=surface)
        with self.assertRaisesRegex(ValueError, 'Boolean'):
            haco_regions(geom, probability, surface=surface, contact_mask=probability)


if __name__ == '__main__':
    unittest.main()
