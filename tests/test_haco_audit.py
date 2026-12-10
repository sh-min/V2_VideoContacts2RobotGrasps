"""Guard the distinction between proximity to the object and the assigned contact face."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial import ConvexHull
import trimesh

from video_grasps.files import digest
from video_grasps.stage01_retarget.haco_audit import inspect_pad, load_haco_reference
from video_grasps.stage01_retarget.haco_targets import REAR_LAYER, MeshRegion
from video_grasps.stage01_retarget.pad_contact import _region_loss
from video_grasps.stage03_surface_targets.surface import ObjectSurface


class HacoAuditTests(unittest.TestCase):
    def test_rear_pad_needs_the_assigned_layer_and_facing_direction(self):
        # The front wall is near enough for the ordinary 5 mm patch test.
        mesh = trimesh.creation.box(extents=[.03, .03, .004])
        surface = ObjectSurface(mesh.vertices, mesh.faces, ConvexHull(mesh.vertices).equations)
        pose = np.eye(4)
        pose[2, 3] = .5
        anchor = np.array([[.001, .003, .002]])
        target = surface.project(anchor)
        region = MeshRegion(points=anchor, normals=np.array([[0., 0., 1.]]), triangle_ids=target['triangle_id'],
                            barycentric=target['barycentric'], layer=np.array([REAR_LAYER]),
                            probabilities=np.array([.9]), confidence=np.array([.9]),
                            human_vertex_ids=np.array([14]), source_gaps_m=np.zeros(1), dominant_layer=REAR_LAYER)
        facing = np.array([0., 0., -1.])
        pad = anchor + [0, 0, .0004]
        self.assertTrue(inspect_pad(surface, pad, facing, region, pose)['witness'])
        self.assertFalse(inspect_pad(surface, pad, -facing, region, pose)['witness'])
        self.assertFalse(inspect_pad(surface, anchor + [0, 0, -.004], facing, region, pose)['witness'])
        self.assertFalse(inspect_pad(surface, anchor + [.012, 0, 0], facing, region, pose)['witness'])
        self.assertLess(_region_loss(anchor + [0, 0, .001], facing, region, surface_side=True),
                        _region_loss(anchor - [0, 0, .001], facing, region, surface_side=True))

    def test_reference_is_bound_to_exact_geometry_and_frames(self):
        with TemporaryDirectory() as folder:
            geometry = Path(folder) / 'geometry.npz'
            reference = Path(folder) / 'haco_reference.npz'
            geometry.write_bytes(b'exact geometry')
            ids = np.array([17, 18])
            np.savez(reference, geometry_sha256=digest(geometry), source_frame_ids=ids,
                     probabilities=np.full((2, 778), .8), contact_mask=np.ones((2, 778), bool), min_probability=.6)
            p, mask, threshold = load_haco_reference(reference, geometry, ids)
            self.assertEqual(p.shape, (2, 778))
            self.assertTrue(mask.all())
            self.assertEqual(threshold, .6)
            with self.assertRaisesRegex(ValueError, 'measured source clip'):
                load_haco_reference(reference, geometry, ids + 1)
            geometry.write_bytes(b'other geometry')
            with self.assertRaisesRegex(ValueError, 'measured source clip'):
                load_haco_reference(reference, geometry, ids)
