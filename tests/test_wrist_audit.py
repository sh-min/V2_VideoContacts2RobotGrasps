"""Wrist checks use physical gravity, fitted landmarks and source frame IDs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from video_grasps.stage01_retarget.audit import world_up_in_camera, wrist_metrics


def pose(angles, translation=(0., 0., 0.)):
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler('xyz', angles, degrees=True).as_matrix()
    transform[:3, 3] = translation
    return transform


class WristAuditTests(unittest.TestCase):
    def test_equivalent_gravity_calibrations_with_camera_and_object_motion(self):
        cameras = np.stack([pose((30, 40, 50), (1, 2, 3)), pose((-40, 20, 10), (4, 5, 6))])
        level_from_dataset = pose((15, 25, 35), (-1, 1, 2))
        dataset_from_objects = [pose((-70, 45, 30)), pose((10, 0, 0))]
        object_cv = cameras @ dataset_from_objects
        dataset_up = level_from_dataset[2, :3]
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / 'calibration.npy'
            np.save(file, dataset_up * 3)
            expected = cameras[:, :3, :3] @ dataset_up
            np.testing.assert_allclose(world_up_in_camera(file, cameras, object_cv), expected)
            np.save(file, level_from_dataset @ dataset_from_objects[0])
            np.testing.assert_allclose(world_up_in_camera(file, cameras, object_cv), expected)
            static = world_up_in_camera(file, cameras[0], object_cv)
            np.testing.assert_allclose(static, np.stack([expected[0], expected[0]]))

    def test_invalid_calibration_rejected(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / 'calibration.npy'
            rigid = np.eye(4)[None]
            for data in ([0, 0, 0], [0, np.nan, 1], np.eye(3), np.diag([-1, 1, 1, 1])):
                with self.subTest(calibration=data):
                    np.save(file, data)
                    with self.assertRaises(ValueError):
                        world_up_in_camera(file, rigid, rigid)
            np.save(file, [0, 0, 1])
            with self.assertRaises(ValueError):
                world_up_in_camera(file, rigid * 2, rigid)

    def test_metrics_count_and_examples_use_real_source_ids(self):
        tips = np.tile([0., 0., 1.], (3, 1))
        up = np.tile([0., 1., 0.], (3, 1))  # Physically above projects down in this camera.
        mounts = tips + [[0, .1, 0], [0, -.1, 0], [.1, 0, 0]]
        k = np.diag([200., 400., 1.])
        result = wrist_metrics(tips + .1 * up, tips, mounts, tips, tips, up_cv=up,
                               intrinsics=k, frame_ids=[9, 75, 100])
        self.assertEqual(result['reference_inverted_frames'], 1)
        self.assertEqual(result['worst_reference_frame'], 75)
        heights = result['heights_m']['robot_mount_minus_tips']
        self.assertEqual((heights['above_frames'], heights['below_frames']), (1, 1))
        worst, selected = result['examples']
        self.assertEqual((worst['source_frame'], selected['source_frame']), (75, 100))
        self.assertAlmostEqual(selected['human_wrist_minus_object_v_px'], 40.)
        self.assertAlmostEqual(worst['robot_mount_minus_object_m'], -.1)
        self.assertEqual(result['image_v_offsets_px']['robot_mount_minus_object_v_px']['signed_px']['min'], -40.)
        json.dumps(result, allow_nan=False)
        guided = wrist_metrics(tips + .1 * up, tips, mounts, tips, tips, reference_directions_cv=-up)
        self.assertEqual(guided['worst_reference_frame'], 0)
        self.assertNotIn('heights_m', guided)

    def test_object_behind_camera_has_no_pixel_offset(self):
        tips = np.array([[0., 0., 1.]])
        mount = tips + [0., 1., 0.]
        result = wrist_metrics(mount, tips, mount, tips, -tips, intrinsics=np.eye(3))
        self.assertIsNone(result['examples'][0]['image_uv_px']['object_center'])
        self.assertIsNone(result['examples'][0]['robot_mount_minus_object_v_px'])
        self.assertEqual(result['image_v_offsets_px']['robot_mount_minus_object_v_px']['projected_frames'], 0)
        json.dumps(result, allow_nan=False)

    def test_projected_knuckles_compare_with_their_own_fingertips(self):
        human_tips = np.tile([.1, .2, 1.], (3, 1))
        robot_tips = np.tile([-.2, -.3, 1.], (3, 1))
        human_base = human_tips + [[0, -.1, 0], [0, -.2, 0], [0, 0, 0]]
        robot_base = robot_tips + [[0, .3, 0], [0, -.1, 0], [0, .1, -2]]
        result = wrist_metrics(human_tips + [1, 0, 0], human_tips, robot_tips + [1, 0, 0],
                               robot_tips, human_tips, frame_ids=[100, 205, 210], intrinsics=np.diag([100, 200, 1]),
                               human_knuckle_centers_cv=human_base, robot_knuckle_centers_cv=robot_base)
        human = result['image_v_offsets_px']['human_knuckles_minus_tips_v_px']
        robot = result['image_v_offsets_px']['robot_knuckles_minus_tips_v_px']
        self.assertEqual((human['screen_above_frames'], human['screen_below_frames'], human['projected_frames']),
                         (2, 0, 3))
        self.assertEqual((robot['screen_above_frames'], robot['screen_below_frames'], robot['projected_frames']),
                         (1, 1, 2))
        sample = result['examples'][0]
        self.assertEqual(sample['source_frame'], 100)
        self.assertAlmostEqual(sample['human_knuckles_minus_tips_v_px'], -20.)
        self.assertAlmostEqual(sample['robot_knuckles_minus_tips_v_px'], 60.)

    def test_knuckles_require_matching_frame_counts_and_both_tracks(self):
        tips = np.array([[0., 0., 1.]])
        wrist = tips + [0., 1., 0.]
        for human, robot in [(wrist, None), (None, wrist), (wrist, np.zeros((2, 3)))]:
            with self.subTest(human=human, robot=robot), self.assertRaises(ValueError):
                wrist_metrics(wrist, tips, wrist, tips, tips, human_knuckle_centers_cv=human,
                              robot_knuckle_centers_cv=robot)


if __name__ == '__main__':
    unittest.main()
