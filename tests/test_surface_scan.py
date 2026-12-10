import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import trimesh
from grasp_retargeting.native_hands import source_entries
from scipy.spatial import ConvexHull

from video_grasps.files import digest
from video_grasps.stage03_surface_targets.__main__ import main
from video_grasps.stage03_surface_targets.scan import scan_surface_targets
from video_grasps.stage03_surface_targets.targets import MissingSurfaceWitness


class SurfaceScanTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.dots = self.root / 'dots.npz'
        self.report = self.root / 'scan.json'
        self.target = self.root / 'target.npz'
        ids = np.arange(98, 103)
        entry = source_entries()['shadow_dexee']
        cube = trimesh.creation.box(extents=np.full(3, .10))
        np.savez(self.root / 'geometry.npz', source_frame_ids=ids, collision_proxy='convex_hull',
                 object_vertices=cube.vertices, object_faces=cube.faces, hull_equations=ConvexHull(cube.vertices).equations)
        np.savez(self.root / 'trajectory.npz', source_frame_ids=ids, valid=np.ones(5, bool),
                 embodiment='shadow_dexee', source_revision=entry['source']['revision'])
        (self.root / 'native_model.json').write_text(json.dumps(entry))
        centers = np.zeros((5, 3, 3))
        centers[:, :, 2] = .051
        centers[2, 1, 2] = .074  # At frame 100, even the closest possible pad sample is too far.
        normals = np.zeros_like(centers)
        normals[:, :, 2] = -1.
        self.pad = dict(hand='shadow_dexee', finger_names=['F0', 'F1', 'F2'], source_frame_ids=ids,
                        valid=np.ones(5, bool), pad_centers_object_m=centers, pad_normals_object=normals,
                        pad_interiors_object_m=centers.copy(), geometry_sha256=digest(self.root / 'geometry.npz'),
                        trajectory_sha256=digest(self.root / 'trajectory.npz'), model_sha256=entry['source']['model_sha256'])
        np.savez(self.dots, **self.pad)
        self.cli = ['scan', '--run', str(self.root), '--dots', str(self.dots), '--preferred-frame', '100',
                    '--pad-neighborhood-mm', '20', '--report', str(self.report), '--output', str(self.target)]

    def test_nearest_eligible_frame_tie_lower_requires_actual_witnesses(self):
        def exact(run, dots, frame, **kwargs):
            if frame == 99:
                raise MissingSurfaceWitness(frame, ['F2'])
            return {'source_frame_id': frame}
        with patch('video_grasps.stage03_surface_targets.scan.surface_targets', side_effect=exact), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(self.cli), 0)
        report = json.loads(self.report.read_text())
        self.assertEqual(report['tested_frames'], [99, 101])
        self.assertEqual(report['missing_witnesses'], {'99': ['F2']})
        self.assertEqual(report['selected_frame'], 101)
        self.assertAlmostEqual(report['preferred_pad_center_gap_mm']['F1'], 24.)
        with np.load(self.target) as t:
            self.assertEqual(t['source_frame_id'], 101)

    def test_no_evidence_writes_only_report_and_never_reuses_prior_target(self):
        def missing(run, dots, frame, **kwargs):
            raise MissingSurfaceWitness(frame, ['F0', 'F1', 'F2'])
        with patch('video_grasps.stage03_surface_targets.scan.surface_targets', side_effect=missing), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(self.cli), 3)
        self.assertFalse(self.target.exists())
        report = json.loads(self.report.read_text())
        self.assertEqual(report['tested_frames'], [99, 101, 98, 102])
        self.assertEqual(report['status'], 'no_eligible_frame')
        self.assertIsNone(report['selected_frame'])
        self.report.unlink()
        self.target.write_bytes(b'old')
        with self.assertRaises(FileExistsError):
            main(self.cli)
        self.assertEqual(self.target.read_bytes(), b'old')
        self.assertFalse(self.report.exists())

    def test_malformed_sources_and_validation_errors_are_not_missing_witnesses(self):
        with patch('video_grasps.stage03_surface_targets.scan.surface_targets', side_effect=ValueError('model mismatch')), \
                self.assertRaisesRegex(ValueError, 'model mismatch'):
            main(self.cli)
        self.assertFalse(self.report.exists())
        self.assertFalse(self.target.exists())
        options = dict(pad_neighborhood_m=.020)
        for override, message in (({'finger_names': ['F1', 'F0', 'F2']}, 'finger order'),
                                  ({'trajectory_sha256': 'different'}, 'same conversion'),
                                  ({'source_frame_ids': [1, 2, 3, 4, 5]}, 'Frame IDs'),
                                  ({'pad_centers_object_m': np.full((5, 3, 3), np.nan)}, 'Invalid fingertip track')):
            with self.subTest(message=message):
                np.savez(self.dots, **(self.pad | override))
                with self.assertRaisesRegex(ValueError, message):
                    scan_surface_targets(self.root, self.dots, 100, **options)
