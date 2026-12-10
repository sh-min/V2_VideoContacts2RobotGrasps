"""Keep proposed points on the measured face of the assigned grasp region."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial import ConvexHull
import trimesh

from video_grasps.stage01_retarget.compare_condex_alignment import candidate_goals, summarize_regions
from video_grasps.stage01_retarget.haco_targets import MeshRegion
from video_grasps.stage03_surface_targets.surface import ObjectSurface


class ConDexAlignmentTests(unittest.TestCase):
    def test_wrong_face_is_excluded_and_points_off_triangle_are_detected(self):
        mesh = trimesh.creation.box(extents=[.040, .040, .008])
        surface = ObjectSurface(mesh.vertices, mesh.faces, ConvexHull(mesh.vertices).equations)
        object_pose = np.eye(4)
        object_pose[2, 3] = .5
        anchors = np.array([[-.008, -.004, -.004], [-.007, -.003, .004], [.009, .003, .004]])
        normals = np.array([[0., 0., -1.], [0., 0., 1.], [0., 0., 1.]])
        layers = [1, 2, 2]
        regions = []
        for i in range(3):
            region_points = anchors[[i]] + [[0., 0., 0.], [.001, 0., 0.]]
            projection = surface.project(region_points)
            regions.append(MeshRegion(region_points, np.repeat(normals[[i]], 2, axis=0), projection['triangle_id'],
                                      projection['barycentric'], np.full(2, layers[i]), np.full(2, .8),
                                      np.array([.9, .5]), np.array([i * 2, i * 2 + 1]), np.zeros(2), layers[i]))
        for i, goal in enumerate(summarize_regions(dict(enumerate(regions)))):
            np.testing.assert_array_equal(goal.points[0], anchors[i])

        proposals = np.stack([anchors, anchors])
        directions = np.stack([normals, normals])
        # Half a centimetre away but on the wrong side of the relatively thin shape.
        proposals[1, 1, 2] = -.004
        directions[1, 1, 2] = -1.
        faces = surface.project(proposals.reshape(-1, 3))['triangle_id'].reshape(2, 3)
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / 'candidates.npz'
            metadata = dict(source_frame_id=78, geometry_sha256='geometry', reference_sha256='haco',
                            native_finger_names=['F0', 'F1', 'F2'], network_log_scores=[-2., -1.])
            options = dict(frame=78, object_pose=object_pose, geometry_sha='geometry', reference_sha='haco')
            np.savez(source, points_object=proposals, normals_object=directions, triangle_ids=faces, **metadata)
            candidates = candidate_goals(source, surface, regions, **options)
            self.assertEqual([row for row, _, _ in candidates], [0])
            self.assertEqual([goal.dominant_layer for goal in candidates[0][2]], layers)
            proposals[0, 1, 2] += .0002
            np.savez(source, points_object=proposals, normals_object=directions, triangle_ids=faces, **metadata)
            with self.assertRaisesRegex(ValueError, 'outside its recorded mesh triangle'):
                candidate_goals(source, surface, regions, **options)
