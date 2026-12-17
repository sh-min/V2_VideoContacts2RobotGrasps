"""Synthetic tests for experiment C's alternating surface update."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mujoco as mj
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from experiments.projected_dots import sites
from video_grasps.stage03_surface_targets.dot_sets import screen


def boxes(extra=""):
    return mj.MjModel.from_xml_string(f"""
        <mujoco><worldbody><body name="object">
        <geom name="object_collision" type="box" size=".03 .03 .01" pos="0 0 -.01"/>
        {extra}
        </body></worldbody></mujoco>
    """)


class TestSurfaceProjection(unittest.TestCase):
    def test_projection_skips_hidden_faces_and_opposite_side(self):
        model = boxes('<geom name="object_collision_1" type="box" size=".03 .03 .002" pos="0 0 -.001"/>')
        # The z=0 face of the large box is buried inside the smaller box.
        query = np.array([0.003, 0.002, -0.0001])
        p, n = sites._project(sites._collider(model), query, np.zeros(3), np.eye(3)[2], 0.012)
        np.testing.assert_allclose(p, [0.003, 0.002, 0.001], atol=1e-10)
        np.testing.assert_allclose(n, [0, 0, 1])
        self.assertIsNone(sites._project(sites._collider(model), query, np.zeros(3), -np.eye(3)[2], 0.012))

    def setUp(self):
        mesh = trimesh.creation.box(extents=[0.06, 0.06, 0.02])
        mesh.apply_translation([0, 0, -0.01])
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_rotvec([0.2, 0.6, -0.1]).as_matrix()
        pose[:3, 3] = [0.13, 0.27, 0.18]
        self.demo = SimpleNamespace(
            vertices=mesh.vertices,
            faces=mesh.faces,
            pose=pose,
            rotation=pose[:3, :3],
            variant_weights=None,
            site_costs=lambda role, p, n, weights: (np.zeros(len(p)), np.full(len(p), 100 + role)),
        )

        def check(p, n):
            return {
                "valid": p[:, 1] < 0.008,
                "table_gap_m": np.zeros(len(p)),
                "offset_m": np.zeros(len(p)),
                "centers_object_m": p + 0.004 * n,
            }

        placement = SimpleNamespace(check=check, support=None, radius_m=0.004, alignment_m=0.002)
        hand = SimpleNamespace(entry={"human_fingers": [1, 3]})
        self.scene = SimpleNamespace(
            demo=self.demo, model=boxes(), placement=placement, binding=SimpleNamespace(hand=hand)
        )
        self.points = np.array([[-0.01, 0.0, 0.0], [0.01, 0.0, 0.0]])
        p, tri, bary, _ = sites.closest(self.points, mesh.vertices, mesh.faces)
        n = np.tile([0.0, 0.0, 1.0], (2, 1))
        raw = {"point": p, "tri": tri, "bary": bary, "normal": n, "frame": np.array([10, 20])}
        self.parent = sites.Proposal(
            screen(raw, mesh.vertices, mesh.faces, placement), 0, 0.0, 0.0, {}, 0.0, np.zeros(2)
        )
        self.config = {"radius_m": 0.01, "budget": 24}
        self.prior = SimpleNamespace(
            evaluate=lambda p, n: (np.ones(len(p), bool), np.zeros(len(p)), np.zeros(len(p), int))
        )

    def update(self, target, current=None):
        rotation, shift = self.demo.rotation, self.demo.pose[:3, 3]
        pose = {
            "pad_point_world_m": self.points @ rotation.T + shift,
            "separated_pad_world_m": target @ rotation.T + shift,
            "pad_normal_world": -self.parent.sites["normal"] @ rotation.T,
        }
        with patch.object(sites, "equilibrium", return_value=({}, 0.0)), patch.object(sites, "attention"):
            return sites.update(
                self.scene, self.prior, self.config, self.parent, current or self.parent, pose
            )

    def test_separated_pose_uses_triangle_interior_original_frame_and_total_bound(self):
        goal = self.points.copy()
        goal[0] += [-0.006, 0.0, -0.0002]
        moved, stats = self.update(goal)
        self.assertTrue(stats["changed"])
        np.testing.assert_allclose(moved.sites["point"][0], [-0.016, 0.0, 0.0], atol=1e-9)
        self.assertTrue(np.all(moved.sites["bary"][0] > 0.0))
        np.testing.assert_array_equal(moved.sites["frame"], [101, 20])
        goal[0] = [-0.024, 0.0, 0.0]
        again, _ = self.update(goal, moved)
        self.assertAlmostEqual(again.move[0], 1.0)
        self.assertAlmostEqual(again.sites["point"][0, 0], -0.02)
        np.testing.assert_allclose(self.parent.sites["point"], self.points, atol=1e-10)

    def test_overlap_and_invalid_screen_rejected(self):
        goal = np.zeros_like(self.points)
        moved, stats = self.update(goal)
        self.assertLess(stats["separated"], np.prod(stats["candidates_per_finger"]))
        self.assertGreaterEqual(np.linalg.norm(np.diff(moved.sites["center"], axis=0)), 0.008)
        moved, _ = self.update(self.points + [0.0, 0.009, 0.0])
        np.testing.assert_allclose(moved.sites["point"][:, 1], 0.0045)

    def test_prior_cannot_reintroduce_forbidden_set(self):
        self.prior.evaluate = lambda p, n: (np.zeros(len(p), bool), None, None)
        moved, stats = self.update(self.points + [0.0, 0.003, 0.0])
        self.assertIs(moved, self.parent)
        self.assertFalse(stats["changed"])
        self.assertGreater(stats["tested"], 0)

    def test_new_set_still_gets_ik_when_current_prior_is_better(self):
        self.prior.evaluate = lambda p, n: (
            np.ones(len(p), bool),
            np.full(len(p), 8.0),
            np.zeros(len(p), int),
        )
        moved, stats = self.update(self.points + [0.0, 0.003, 0.0])
        self.assertIsNot(moved, self.parent)
        self.assertTrue(stats["changed"])
        self.assertGreater(stats["feasible_bounds"], 0)
        self.assertLess(stats["cost_before"], stats["cost_after"])
