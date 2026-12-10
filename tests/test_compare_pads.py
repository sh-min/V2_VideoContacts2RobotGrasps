"""An all-frame pad comparison preserves the single-frame Stage 3 decisions."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import ConvexHull
import trimesh
from grasp_retargeting.native_hands import source_entries

from video_grasps.files import digest
from video_grasps.stage03_surface_targets import compare_pads
from video_grasps.stage03_surface_targets.targets import MissingSurfaceWitness


class ComparePadsTests(unittest.TestCase):
    def test_counts_frames_after_first_match_and_pairs_on_common_validity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline, candidate = root / 'baseline', root / 'candidate'
            ids = np.array([10, 12, 14, 16, 18])
            cube = trimesh.creation.box(extents=np.full(3, .1))
            entry = source_entries()['shadow_dexee']
            pads = {}
            for run in (baseline, candidate):
                run.mkdir()
                valid = np.ones(5, bool)
                if run == candidate:
                    valid[3] = False
                np.savez(run / 'trajectory.npz', source_frame_ids=ids, valid=valid, embodiment='shadow_dexee',
                         source_revision=entry['source']['revision'])
                np.savez(run / 'geometry.npz', source_frame_ids=ids, collision_proxy='convex_hull',
                         object_vertices=cube.vertices, object_faces=cube.faces, hull_equations=ConvexHull(cube.vertices).equations)
                (run / 'native_model.json').write_text(json.dumps(entry))
                centers = np.zeros((5, 3, 3))
                centers[:, :, 2] = .051
                centers[2, 1, 2] = .08  # This frame can be rejected before sampling.
                normals = np.zeros_like(centers)
                normals[:, :, 2] = -1
                pads[run] = dict(hand='shadow_dexee', finger_names=['F0', 'F1', 'F2'], source_frame_ids=ids, valid=valid,
                                 pad_centers_object_m=centers, pad_normals_object=normals, pad_interiors_object_m=centers,
                                 geometry_sha256=digest(run / 'geometry.npz'), trajectory_sha256=digest(run / 'trajectory.npz'),
                                 model_sha256=entry['source']['model_sha256'])
            expected = {baseline: [12, 16, 18], candidate: [10, 18]}
            calls = {baseline: [], candidate: []}

            def check_frame(run, dots, frame, **options):
                calls[run].append(frame)
                if frame not in expected[run]:
                    raise MissingSurfaceWitness(frame, ['F1'])
                return {'source_frame_id': frame}

            output = root / 'report.json'
            cli = ['--baseline', str(baseline), '--candidate', str(candidate), '--pad-neighborhood-mm', '20',
                   '--inspect-frame', '10', '--output', str(output)]
            with patch.object(compare_pads, 'fingertip_trajectory', side_effect=pads.__getitem__), \
                    patch('video_grasps.stage03_surface_targets.scan.surface_targets', side_effect=check_frame), \
                    patch.object(compare_pads, 'surface_targets', side_effect=check_frame), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(compare_pads.main(cli), 0)
                with self.assertRaises(FileExistsError):
                    compare_pads.main(cli)
            report = json.loads(output.read_text())
            self.assertEqual(calls, {baseline: [10, 12, 16, 18], candidate: [10, 12, 18]})
            self.assertEqual(report['baseline']['simultaneous_witness_frames'], [12, 16, 18])
            self.assertEqual(report['candidate']['simultaneous_witness_frames'], [10, 18])
            self.assertFalse(report['baseline']['inspected_frame']['all_pads_have_witness'])
            self.assertTrue(report['candidate']['inspected_frame']['all_pads_have_witness'])
            self.assertAlmostEqual(report['candidate']['inspected_frame']['pad_center_distance_to_mesh_mm']['F0'], 1.)
            self.assertEqual(report['common_valid_frames'], dict(valid_frame_count=4, baseline_witness_count=2,
                             candidate_witness_count=2, gained_frames=[10], lost_frames=[12]))

    def test_refuses_comparison_of_different_measurements(self):
        old = dict(geometry_sha256='A', hand='shadow_dexee', model_sha256='M', finger_names=('F0', 'F1', 'F2'),
                   source_frame_ids=np.arange(3))
        with patch.object(compare_pads, 'fingertip_trajectory', side_effect=[old, dict(old, geometry_sha256='B')]), \
                self.assertRaisesRegex(ValueError, 'same measured clip'):
            compare_pads.compare_pads('old', 'new', pad_neighborhood_m=.020)
