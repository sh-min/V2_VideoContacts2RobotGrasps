"""Check cached fingertip visuals independently of the optimizer and native convex hulls."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from video_grasps.stage01_retarget.visual_collision import _finger_visuals, audit, main


class RenderedFingerTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        self.xml = self.run / 'hand.xml'
        bodies = ''.join(f'<body name="digit{i}"><geom name="helper{i}" group="5"/><body name="tip{i}">'
                         f'<geom name="tip_mesh{i}" class="finger/visual"/></body></body>' for i in range(3))
        self.xml.write_text(f'<mujoco><worldbody><geom name="floor"/>{bodies}</worldbody></mujoco>')
        checksum = hashlib.sha256(self.xml.read_bytes()).hexdigest()
        self.entry = dict(id='shadow_dexee', source={'model_sha256': checksum, 'revision': 'fixture'},
                          mjcf_path=str(self.xml), finger_groups=[
                              dict(id=f'F{i}', body_names=[f'digit{i}', f'tip{i}']) for i in range(3)])
        (self.run / 'native_model.json').write_text(json.dumps(self.entry))

    def test_link_ids_follow_native_xml_and_exclude_helpers(self):
        # The simulated cache contains a deliberately reordered set of slots.
        ids = np.array([6, 1, 2, 3, 4, 5])
        self.assertEqual(_finger_visuals(self.entry, ids),
                         [(2, 'F0', 'tip_mesh0'), (4, 'F1', 'tip_mesh1'), (0, 'F2', 'tip_mesh2')])
        with self.assertRaisesRegex(ValueError, 'missing from render cache'):
            _finger_visuals(self.entry, ids[1:])
        self.xml.write_text(self.xml.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'differs'):
            _finger_visuals(self.entry, ids)

    @unittest.skipUnless(importlib.util.find_spec('coal'), 'Requires the optional Coal image environment')
    def test_triangle_crossing_frame_ids_and_non_overwriting_report(self):
        import trimesh
        assets = self.run / 'render_assets'
        assets.mkdir()
        trimesh.creation.box().export(assets / 'cube.ply')
        ids = np.array([100, 102])
        q = np.zeros((2, 1))
        np.savez(self.run / 'trajectory.npz', source_frame_ids=ids, qpos=q.astype(np.float32),
                 valid=np.ones(2, bool), joint_names=['J'], embodiment='shadow_dexee', source_revision='fixture')
        poses = np.tile(np.eye(4), (2, 3, 1, 1))
        poses[:, 1, 0, 3] = [1.8, .8]
        poses[:, 1, 1, 3] = .1
        poses[:, 2, 1, 3] = 2.
        cache = self.run / 'native_render.npz'

        def save():
            np.savez(cache, geom_ids=[2, 4, 6], material_model_sha256=self.entry['source']['model_sha256'],
                     geom_poses_native=poses, qpos=q, joint_names=['J'], mesh_files=['cube.ply'] * 3)

        save()
        output = self.run / 'check.json'
        cmd = ['--run', str(self.run), '--output', str(output)]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(cmd), 3)
        report = json.loads(output.read_text())
        self.assertEqual(report['checked_frames'], 2)
        self.assertEqual(report['intersecting_frames'], 1)
        self.assertEqual(report['pairs']['F0-F1']['source_frames'], [102])
        self.assertEqual(report['pairs']['F0-F1']['peak_geometry_pairs'], [['tip_mesh0', 'tip_mesh1']])
        self.assertEqual(report['pairs']['F0-F2']['source_frames'], [])
        self.assertEqual(report['render_cache_sha256'], hashlib.sha256(cache.read_bytes()).hexdigest())
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(cmd)
        poses[:, 1, 0, 3] = 1.8
        save()
        self.assertEqual(audit(self.run)['status'], 'clear')
        q[:] = 1
        save()
        with self.assertRaisesRegex(ValueError, 'disagree'):
            audit(self.run)


if __name__ == '__main__':
    unittest.main()
