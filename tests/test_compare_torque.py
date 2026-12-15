import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from video_grasps.compare.prepare import ROOT
from video_grasps.compare.posture import (
    DEFAULT_ALPHAS, aggregate, cancellation, check_alphas, publish_sweep,
)
from video_grasps.compare.torque import MODES, enable_effort, prepare_motors, run_pair


def make_servo(limited=True):
    limit = 'forcerange="-.3 .3"' if limited else ''
    return mj.MjModel.from_xml_string(f"""
    <mujoco>
      <worldbody>
        <body><joint name="q" range="-90 90"/><geom size=".01"/></body>
      </worldbody>
      <actuator><position joint="q" kp="4" kv=".08" ctrlrange="-.9 .9" {limit}/></actuator>
    </mujoco>""")


class MotorTests(unittest.TestCase):
    def test_sweep_weights_and_opposing_components(self):
        check_alphas(DEFAULT_ALPHAS)
        for bad in ([], [0, 0.], [-.01], [1.01], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                check_alphas(bad)
        force = np.array([.6, -.6, .2, 0., -.4])
        posture = np.array([-.2, .7, .1, 1., 0.])
        opposite, overlap = cancellation(force, posture)
        np.testing.assert_array_equal(opposite, [True, True, False, False, False])
        np.testing.assert_allclose(overlap, [.2, .6, 0., 0., 0.])

    def test_sweep_excludes_failed_dot_but_counts_failed_hand(self):
        sample = dict(physics_ms=.25, alpha=.1, reference='dot_success', dot=True,
                      physical_success=True, strict_success=False, lift_tip_rmse_n=.2,
                      force_rmse_n=.1, lift_moment_error_nm=.01, lift_all_pct=80.,
                      squeeze_cancel_pct=None, lift_cancel_pct=25., hold_cancel_pct=20.)
        total, empty = aggregate([
            sample, dict(sample, physical_success=False, lift_tip_rmse_n=.6),
            dict(sample, dot=False, reference='failed_dot_diagnostic'),
            dict(sample, dot=False, alpha=.5, reference='failed_dot_diagnostic')])
        self.assertEqual((total['eligible'], total['success'], total['excluded']), (2, 1, 1))
        self.assertAlmostEqual(total['lift_tip_rmse_n'], .4)
        self.assertIsNone(empty['success_pct'])

    @unittest.skipUnless((ROOT/'runs/timestep_check/inputs/lemon/3f/dot/episode.npz').exists(),
                         'Requires the archived HRDexDB 3F experiment')
    def test_sweep_matches_both_controllers_and_records_command_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            task = (ROOT/'runs/timestep_check/inputs', folder, 'lemon', 3, 8, .52,
                    ('torque', 'impedance'))
            plain = run_pair(task)
            sweep = run_pair(task, alphas=[0., .25, 1.])
            for base, trial in zip(plain, [sweep[0], sweep[-1]]):
                with np.load(folder/base['trace']) as a, np.load(folder/trial['trace']) as b:
                    np.testing.assert_array_equal(a['qpos'], b['qpos'])
            for row in sweep:
                path = folder/row['trace']
                with np.load(path) as z, np.load(path.with_name('posture.npz')) as s:
                    i = s['index']
                    np.testing.assert_array_equal(s['time_s'], z['time_s'][i])
                    np.testing.assert_array_equal(s['tip_world_n'], z['tip_world_n'][i])
                    np.testing.assert_array_equal(s['command_effort'], z['actuator_effort'][i+1])
                    np.testing.assert_allclose(s['posture_effort'], row['alpha']*s['raw_posture_effort'])
                    np.testing.assert_allclose(s['force_effort'] + s['posture_effort'], s['request_effort'])
                    # The Allegro has nine independent unit-gear hinges.
                    np.testing.assert_allclose(s['command_nm'], s['command_effort'])
                    if row['alpha'] == 0:
                        self.assertFalse(s['opposed'].any())
            publish_sweep(folder, sweep)
            for name in ('alpha.csv', 'joints.csv', 'fingers.csv', 'index.html'):
                self.assertTrue((folder/name).is_file())

    def test_motor_keeps_limits_and_does_not_add_servo_torque(self):
        model = make_servo()
        data = mj.MjData(model)
        data.qpos[0], data.qvel[0] = .45, -.8
        data.ctrl[0] = .12
        mj.mj_forward(model, data)
        self.assertAlmostEqual(data.actuator_force[0], -.3)
        joint_range = model.jnt_range.copy()
        enable_effort(model)
        np.testing.assert_array_equal(model.jnt_range, joint_range)
        for command, expected in [(.12, .12), (.6, .3), (-.7, -.3), (0., 0.)]:
            data.ctrl[0] = command
            mj.mj_forward(model, data)
            self.assertAlmostEqual(data.actuator_force[0], expected)
            self.assertAlmostEqual(data.qfrc_actuator[0], expected)
            self.assertEqual(data.qfrc_applied[0], 0.)

    def test_missing_effort_limits_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'bounded signed effort'):
            prepare_motors(make_servo(False), SimpleNamespace(hand=SimpleNamespace(name='other')),
                           [], None, None, leap_cap=.52)

    @unittest.skipUnless((ROOT/'runs/timestep_check/inputs/lemon/3f/dot/episode.npz').exists(),
                         'Requires the archived HRDexDB 3F experiment')
    def test_same_approach_and_bounded_torque(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            src = ROOT/'runs/timestep_check/inputs'
            rows = run_pair((src, folder, 'lemon', 3, 8, .52, MODES))
            self.assertEqual([r['mode'] for r in rows], list(MODES))
            for row in rows:
                with np.load(folder/row['trace']) as z:
                    use = z['motor_enabled']
                    self.assertEqual(bool(use.any()), row['mode']!='position')
                    self.assertFalse(use[z['phase']=='approach'].any())
                    self.assertTrue((np.abs(z['actuator_effort']) <= 1.).all())
                    np.testing.assert_allclose(z['actuator_effort'][use], z['motor_command'][use])
                    np.testing.assert_allclose(np.diff(z['time_s']), .002)
