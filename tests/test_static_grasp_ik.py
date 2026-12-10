"""Static DexEE pose search uses MuJoCo signed clearance and native pad FK."""

import unittest

import numpy as np
import trimesh
from grasp_retargeting.native_hands import NativeHand, model_dir, source_entries
from scipy.spatial import ConvexHull

from video_grasps.stage01_retarget.static_grasp_ik import StaticGraspIK, StaticIKSettings, make_patch_targets


class StaticGraspIKTests(unittest.TestCase):
    def setUp(self):
        name = 'shadow_dexee'
        if not (model_dir() / source_entries()[name]['source']['model_file']).is_file():
            self.skipTest('Pinned DexEE model is required')
        self.hand = NativeHand(name)
        mesh = trimesh.creation.box(extents=(.04, .04, .04))
        self.geometry = dict(object_vertices=mesh.vertices, object_faces=mesh.faces,
                             hull_equations=ConvexHull(mesh.vertices).equations)
        self.object_pose = np.eye(4)
        self.object_pose[0, 3] = 1.
        self.neutral = np.asarray(self.hand.entry['neutral_ctrl'])
        self.qpos = self.hand.controls_to_qpos(self.neutral)

    def test_collision_distances_include_shifted_hand_and_tilted_table(self):
        solver = StaticGraspIK(self.hand, self.geometry, self.object_pose, table_plane=[0., 1., 0., 1.])
        moved = np.eye(4)
        obj, table = solver.scene.distances(moved, self.qpos)
        self.assertGreater(obj, 0.)
        self.assertGreater(table, 0.)
        moved[:3, 3] = [1., 0., 0.]
        obj, table = solver.scene.distances(moved, self.qpos)
        self.assertLess(obj, -.005)
        self.assertGreater(table, 0.)
        moved[:3, 3] = [0., -1., 0.]
        obj, table = solver.scene.distances(moved, self.qpos)
        self.assertGreater(obj, 0.)
        self.assertLess(table, -.005)

    def test_pose_recovery_matches_all_native_pads_with_one_wrist(self):
        solver = StaticGraspIK(self.hand, self.geometry, self.object_pose,
                               settings=StaticIKSettings(max_starts=1, max_iterations=36))
        true_wrist = np.eye(4)
        true_wrist[:3, 3] = [.007, -.006, .009]
        patch, axes = solver.pad_patches(true_wrist, self.qpos)
        targets = make_patch_targets([points.mean(axis=0) for points in patch], -axes)
        initial = np.eye(4)
        result = solver.solve(targets, initial, self.neutral)
        self.assertTrue(result.report['collision_feasible'])
        self.assertEqual(len(result.report['nearest_pad_anchor_mm']), 3)
        self.assertLess(result.report['worst_pad_error_mm'], 3.)
        self.assertLess(max(result.report['pad_normal_error_deg']), 25.)
        self.assertIsNone(result.report['min_hand_table_distance_mm'])

    def test_infeasible_pose_is_not_accepted_from_numeric_solver_status(self):
        solver = StaticGraspIK(self.hand, self.geometry, self.object_pose,
                               settings=StaticIKSettings(max_starts=1, max_iterations=2,
                                                         max_translation_m=0., max_rotation_deg=0.))
        inside = self.object_pose.copy()
        patch, axes = solver.pad_patches(inside, self.qpos)
        targets = make_patch_targets([points[0] for points in patch], -axes)
        result = solver.solve(targets, inside, self.neutral)
        self.assertFalse(result.report['collision_feasible'])
        self.assertLess(result.report['min_hand_object_distance_mm'], -1.)
