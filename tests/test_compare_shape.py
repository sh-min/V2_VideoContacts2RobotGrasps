"""Compare same-frame finger shape and fingertip residuals without running a fit."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from grasp_retargeting.native_hands import NativeHand, model_dir, source_entries

from video_grasps.stage01_retarget.compare_shape import FINGERS, SITES, _paired_digit, compare_shape, main


def chain(bend_deg):
    theta = np.deg2rad(bend_deg)
    rays = np.array([[1., 0., 0.], [np.cos(theta), np.sin(theta), 0.], [np.cos(theta), np.sin(theta), 0.]])
    return np.vstack(([0., 0., 0.], np.cumsum(.03 * rays, axis=0)))


class ShapeComparisonTests(unittest.TestCase):
    def test_first_annotation_ends_comparison_even_if_annotation_later_disappears(self):
        ids = np.array([31, 42, 43, 44, 50])
        human = np.stack([chain(a) for a in (10, 70, 30, 80, 90)])
        old = np.stack([chain(a) for a in (40, 0, 70, 80, 90)])
        new = human.copy()
        new[:, :, 1] += .012
        row, example = _paired_digit(ids, np.array([0, 0, 0, 1, 0], bool), np.array([1, 0, 1, 1, 1], bool),
                                     human, old, new, 2)
        self.assertEqual(row['first_source_contact_frame'], 44)
        self.assertEqual(row['shape_frame_count'], 2)
        np.testing.assert_allclose(row['baseline']['mean_absolute_bend_error_deg'], [35., 0.], atol=1e-9)
        np.testing.assert_allclose(row['human_bend_min_deg'], [10., 0.], atol=1e-9)
        np.testing.assert_allclose(row['human_bend_max_deg'], [30., 0.], atol=1e-9)
        np.testing.assert_allclose(row['candidate']['mean_absolute_bend_error_deg'], [0., 0.], atol=1e-9)
        self.assertAlmostEqual(row['candidate']['mean_tip_error_mm'], 12.)
        np.testing.assert_allclose(example['human']['bend_deg'], [30., 0.], atol=1e-9)

    def test_empty_approach_and_unresolved_landmarks_are_reported(self):
        ids = np.array([43]); measured = np.zeros((1, 4, 3)); fit = chain(20.)[None]
        summary, inspected = _paired_digit(ids, np.array([True]), np.array([True]), measured, fit, fit, 0)
        self.assertEqual(summary['shape_frame_count'], 0)
        self.assertIsNone(summary['candidate']['mean_absolute_bend_error_deg'])
        self.assertEqual(inspected['human']['bend_deg'], [None, None])
        summary, _ = _paired_digit(ids, np.array([False]), np.array([True]), measured, fit, fit, None)
        self.assertIsNone(summary['first_source_contact_frame'])
        self.assertEqual(summary['shape_frame_count'], 0)
        self.assertEqual(summary['tip_frame_count'], 1)

    def test_cli_compares_fk_and_rejects_mismatched_measurements(self):
        name = 'shadow_dexee'
        if not (model_dir() / source_entries()[name]['source']['model_file']).is_file():
            self.skipTest('Pinned DexEE model is required')
        hand = NativeHand(name)
        neutral = hand.controls_to_qpos(hand.entry['neutral_ctrl'])
        hand.set_qpos(neutral)
        human = np.zeros((2, 21, 3))
        for f, finger in enumerate(FINGERS):
            site_ids = [hand.model.site(f'{finger}/{key}').id for key in SITES]
            human[:, 1+4*f:5+4*f] = hand.data.site_xpos[site_ids]
        ids = np.array([42, 43])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / 'v4'; new = root / 'v5'
            old.mkdir(); new.mkdir()
            np.savez(old / 'geometry.npz', source_frame_ids=ids, joints_cv=human,
                     finger_labels=[0, 1, 2], contact_mask=[[False, False, False], [True, False, False]])
            shutil.copyfile(old / 'geometry.npz', new / 'geometry.npz')
            for i, run in enumerate((old, new)):
                roots = np.stack([np.eye(4)] * 2)
                roots[:, 0, 3] = i * .02
                np.savez(run / 'trajectory.npz', embodiment=name, source_frame_ids=ids, valid=[True, True],
                         qpos=np.stack([neutral, neutral]), root_pose_cv=roots, joint_names=hand.joint_names,
                         source_revision=hand.entry['source']['revision'], fit_version=4+i)
                (run / 'native_model.json').write_text(json.dumps(hand.entry))
            output = root / 'audit.json'
            argv = ['--baseline', str(old), '--candidate', str(new), '--output', str(output), '--inspect-frame', '43']
            with redirect_stdout(StringIO()):
                self.assertEqual(main(argv), 0)
            report = json.loads(output.read_text())
            self.assertEqual(report['precontact']['F0']['shape_frame_count'], 1)
            self.assertEqual(report['precontact']['F2']['shape_frame_count'], 2)
            self.assertIsNone(report['precontact']['F2']['first_source_contact_frame'])
            for finger in FINGERS:
                snapshot = report['inspect_frame']['fingers'][finger]
                np.testing.assert_allclose(snapshot['candidate']['bend_deg'], snapshot['human']['bend_deg'], atol=1e-9)
                self.assertLess(snapshot['candidate']['signed_flexion_deg'][1], 0)
                self.assertAlmostEqual(snapshot['baseline']['tip_error_mm'], 0.)
                self.assertAlmostEqual(snapshot['candidate']['tip_error_mm'], 20.)
            with self.assertRaises(FileExistsError):
                main(argv)
            np.savez(new / 'geometry.npz', source_frame_ids=[43])
            with self.assertRaisesRegex(ValueError, 'same measured geometry'):
                compare_shape(old, new)
