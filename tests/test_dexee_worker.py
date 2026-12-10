"""Check the optimizer-to-video and fingertip file contracts with static native FK."""
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from grasp_retargeting.native_hands import model_dir, RenderCache, source_entries

from video_grasps.stage01_retarget import dexee_retarget
from video_grasps.stage02_fingertips.pads import fingertip_trajectory


class DexeeWorkerTests(unittest.TestCase):
    def test_corrected_pose_reaches_native_render_and_stage_two(self):
        hand = dexee_retarget.HAND
        if not (model_dir() / source_entries()[hand]['source']['model_file']).is_file():
            self.skipTest('Pinned DexEE model is required for the native file contract')
        # The fingertips match a triangle in front of the camera. The wrist
        # and proximal knuckles sit higher in the source image (smaller v).
        joints = np.tile([0., 0., .7], (21, 1))
        joints[[4, 8, 12], :2] = [[0., .02], [.02, -.01], [-.02, -.01]]
        joints[0] += [.08, -.09, .02]
        joints[[2, 5, 9, 13, 17], :2] = [[.01, -.035], [.04, -.04], [0, -.05], [-.025, -.06], [-.045, -.06]]
        pose = np.eye(4)
        pose[:3, 3] = [0., 0., .7]
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            np.savez(output / 'geometry.npz', joints_cv=np.stack([joints, joints]), source_frame_ids=[100, 101],
                     contact_mask=np.ones((2, 3), bool), finger_labels=[0, 1, 2], contact_points_object=np.zeros((2, 3, 3)),
                     collision_field=np.ones((4, 4, 4)), grid_step=.1, grid_origin=np.full(3, -.15),
                     object_pose_cv=np.stack([pose, pose]), fps=30., K=np.diag([300., 300., 1.]),
                     hull_equations=[[1., 0., 0., -.01], [-1., 0., 0., -.01],
                                     [0., 1., 0., -.01], [0., -1., 0., -.01],
                                     [0., 0., 1., -.01], [0., 0., -1., -.01]])
            (output / 'camera.json').write_text(json.dumps({'camera_id': 'ego'}))
            (output / 'calib.json').write_text(json.dumps({'extrinsics': {'ego': {key: np.eye(4).tolist() for key in ('00100', '00101')}}}))
            (output / 'geometry_report.json').write_text(json.dumps({'source_processed': tmp,
                                        'camera_calibration': str(output / 'calib.json')}))
            args = Namespace(output=output, wrist_guide='human-palm', world_up_file=None, sigma=2.5, max_iterations=1)

            starts = []

            def supply_two_postures(loss, x, **kwargs):
                # Supply known feasible commands without running optimization.
                # Only native fingers change between frames; identical MANO
                # observations and translation residual must give identical roots.
                starts.append(x.copy())
                chosen = x.copy()
                if len(starts) == 1:
                    chosen[-3:] = [.2, .1, -.1]
                else:
                    self.assertEqual(len(starts), 2)
                    np.testing.assert_allclose(x[-3:], [.2, .1, -.1])
                    lower, upper = kwargs['bounds'][3]
                    self.assertLess(lower, x[3])
                    self.assertLess(upper - lower, .3)
                    chosen[3] = upper
                self.assertTrue(np.isfinite(loss(chosen)))
                return SimpleNamespace(x=chosen, fun=0., success=True)

            with patch.object(dexee_retarget, 'minimize', side_effect=supply_two_postures), redirect_stdout(StringIO()):
                dexee_retarget.run(args)
            cache = RenderCache(output, hand)
            with np.load(output / 'trajectory.npz') as result:
                self.assertEqual(str(result['wrist_guide']), 'human-palm')
                self.assertEqual(len(starts), 2)
                self.assertEqual(result['fit_version'], dexee_retarget.FIT_VERSION)
                delta = np.abs(np.diff(result['unsmoothed_controls'], axis=0))[0]
                self.assertGreater(delta.max(), .05)
                self.assertTrue(np.all(delta <= result['native_command_slew_rad_s'] / 30. + 1e-10))
                roots = result['unsmoothed_root_pose_cv']
                np.testing.assert_allclose(roots[0], roots[1], atol=1e-12)
                cache.set_frame_index(0)
                self.assertGreater(len(cache.fk(result['qpos'][0])), 0)
                self.assertLess(result['fitted_mount_cv_m'][0, 1], result['fitted_tips_cv_m'][0, :, 1].mean())
            self.assertEqual(fingertip_trajectory(output)['pad_centers_object_m'].shape, (2, 3, 3))
            audit = json.loads((output / 'native_retarget_report.json').read_text())['wrist_metrics']
            self.assertEqual(audit['reference_inverted_frames'], 0)
            self.assertEqual(audit['examples'][0]['source_frame'], 100)
