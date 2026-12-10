"""Geometric DexEE wrist contracts, independent of the contact optimizer."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from video_grasps.stage01_retarget.wrist import PALM_GUIDE, WRIST_GUIDES, palm_wrist_pose


class WristAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.mount = np.array([.015, -.012, .01])
        self.tips = self.mount + [[0, .035, .30], [.04, -.0175, .30], [-.04, -.0175, .30]]
        self.knuckles = self.mount + [[0., .04, .14], [.04, 0., .14], [-.04, 0., .14]]
        self.translation = np.array([.2, -.1, .45])
        self.target = self.tips.mean(axis=0) + self.translation
        self.joints = np.tile(self.target, (21, 1))
        self.joints[[4, 8, 12]] = self.tips + self.translation
        self.joints[0] += [0, 0, .16]
        self.joints[[5, 9, 13, 17]] += [[.02, 0, .1], [-.02, 0, .1], [-.03, 0, .1], [-.05, 0, .1]]

    def test_exact_ordered_tip_fit_can_put_mount_on_wrong_side(self):
        # A pure translation fits all three tips *exactly* but leaves the
        # native mount below them while the demonstrated wrist is above them.
        np.testing.assert_allclose(self.tips + self.translation, self.joints[[4, 8, 12]])
        self.assertLess((self.mount + self.translation)[2], self.target[2])
        pose = palm_wrist_pose(self.tips, self.mount, self.knuckles, self.joints)
        rot, trans = pose[:3, :3], pose[:3, 3]
        np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(rot), 1)
        np.testing.assert_array_equal(pose[3], [0, 0, 0, 1])
        np.testing.assert_allclose(rot @ self.tips.mean(axis=0) + trans, self.target)
        np.testing.assert_allclose(rot @ self.mount + trans, self.target + [0, 0, .30])
        self.assertGreater((rot @ (self.tips[1] - self.tips[2])) @ (self.joints[5] - self.joints[9]), 0)

    def test_nearly_collinear_matched_knuckles_use_ordered_palm_width(self):
        reference = palm_wrist_pose(self.tips, self.mount, self.knuckles, self.joints)
        self.joints[[5, 9]] = self.target + [[5e-7, 0., .11], [-5e-7, 0., .09]]
        pose = palm_wrist_pose(self.tips, self.mount, self.knuckles, self.joints)
        np.testing.assert_allclose(pose, reference, atol=1e-12)
        self.joints[13] = self.joints[5]
        pose = palm_wrist_pose(self.tips, self.mount, self.knuckles, self.joints)
        np.testing.assert_allclose(pose, reference, atol=1e-12)

    def test_unresolved_or_conflicting_roll_is_rejected(self):
        self.joints[[5, 9]] = self.target + [0., 0., .1]
        self.joints[17] = self.joints[5] + [.03, 0., 0.]
        with self.assertRaisesRegex(ValueError, "spans disagree"):
            palm_wrist_pose(self.tips, self.mount, self.knuckles, self.joints)
        self.joints[[13, 17]] = self.joints[5] + [0., 0., .03]
        with self.assertRaisesRegex(ValueError, "no transverse MCP"):
            palm_wrist_pose(self.tips, self.mount, self.knuckles, self.joints)

    def test_degenerate_directions_and_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "DexEE mount-to-tip"):
            palm_wrist_pose(self.tips, self.tips.mean(axis=0), self.knuckles, self.joints)
        with self.assertRaisesRegex(ValueError, "shape"):
            palm_wrist_pose(self.tips, self.mount, self.knuckles, self.joints[:12])
        with self.assertRaisesRegex(ValueError, "finite"):
            palm_wrist_pose(self.tips, [0., np.nan, 1.], self.knuckles, self.joints)
        self.joints[0] = self.target
        with self.assertRaisesRegex(ValueError, "MANO wrist-to-tip"):
            palm_wrist_pose(self.tips, self.mount, self.knuckles, self.joints)

    def test_palm_guide_registers_two_anatomical_rays_and_the_contact_center(self):
        self.assertEqual(WRIST_GUIDES, (PALM_GUIDE,))
        knuckles = self.mount + [[0., .04, .14], [.04, -.02, .14], [-.04, -.02, .14]]
        self.joints[0] = self.target + [0, .10, .15]
        self.joints[[5, 9]] = self.target + [[.03, -.05, .12], [-.03, -.05, .12]]
        pose = palm_wrist_pose(self.tips, self.mount, knuckles, self.joints)
        rot = pose[:3, :3]
        native_center = self.tips.mean(axis=0)

        def unit(v):
            return v / np.linalg.norm(v)

        native_wrist = unit(native_center - self.mount)
        native_palm = unit(native_center - knuckles[1:].mean(axis=0))
        human_wrist = unit(self.target - self.joints[0])
        human_palm = unit(self.target - self.joints[[5, 9]].mean(axis=0))
        np.testing.assert_allclose(rot @ unit(native_wrist + native_palm), unit(human_wrist + human_palm),
                                   atol=1e-12)
        np.testing.assert_allclose(rot @ native_center + pose[:3, 3], self.target)
        self.assertGreater(rot @ native_wrist @ human_wrist, 0)
        self.assertGreater(rot @ native_palm @ human_palm, 0)
        self.assertAlmostEqual(np.linalg.det(rot), 1.)
        self.assertGreater(rot @ (knuckles[1] - knuckles[2]) @ (self.joints[5] - self.joints[9]), 0)
        # Curling fingers can reverse the tip-to-tip width. The fixed
        # knuckle width keeps roll stable when the contact centroid agrees.
        crossed = palm_wrist_pose(self.tips[[0, 2, 1]], self.mount, knuckles, self.joints)
        np.testing.assert_allclose(crossed, pose, atol=1e-12)

        camera = np.eye(4)
        camera[:3, :3] = Rotation.from_euler("xyz", [-.72, 1.1, .43]).as_matrix()
        camera[:3, 3] = [.57, .3, .1]
        moved = self.joints @ camera[:3, :3].T + camera[:3, 3]
        moved_pose = palm_wrist_pose(self.tips, self.mount, knuckles, moved)
        np.testing.assert_allclose(moved_pose, camera @ pose, atol=1e-12)

    def test_palm_guide_rejects_opposed_rays_or_collapsed_knuckles(self):
        knuckles = self.mount + [[0., .04, .14], [.04, -.02, .14], [-.04, -.02, .14]]
        self.joints[[5, 9]] = self.target + [[.03, 0., -.12], [-.03, 0., -.12]]
        with self.assertRaisesRegex(ValueError, "opposing wrist and knuckle"):
            palm_wrist_pose(self.tips, self.mount, knuckles, self.joints)
        self.joints[[5, 9]] = self.target + [[.03, 0., .12], [-.03, 0., .12]]
        knuckles[2] = knuckles[1]
        with self.assertRaisesRegex(ValueError, "no transverse F1/F2"):
            palm_wrist_pose(self.tips, self.mount, knuckles, self.joints)


if __name__ == "__main__":
    unittest.main()
