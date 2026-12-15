"""Selection, held-out splits and reporting on synthetic records. No physics runs."""
import csv
import tempfile
import unittest
from pathlib import Path

from video_grasps.compare.inputs import HANDS
from video_grasps.compare.posture import DEFAULT_ALPHAS
from video_grasps.compare.study import PILOT, calibrate, policies, publish, split_for


class StudyTests(unittest.TestCase):
    def test_split_by_object_before_looking_at_hand_outcomes(self):
        self.assertEqual(split_for('lemon', 1), 'calibration')
        self.assertEqual(split_for('lemon', 0), 'seen_object')
        self.assertEqual(split_for('lemon_squeezer', 1), 'unseen')

    def test_selection_uses_success_then_error_then_hold(self):
        rows = []
        for name in PILOT:
            for n, hand in HANDS.items():
                for a in DEFAULT_ALPHAS:
                    dot = name != 'lemon'
                    rows.append(dict(case=name, fingers=n, hand=hand, alpha=a, dot=dot,
                                     reference='dot_success' if dot else 'failed_dot_diagnostic',
                                     physics_ms=.25, control_ms=2., physical_success=n != 5 or a == 1.,
                                     lift_tip_rmse_n=abs(a-.25) if n == 2 else 0.,
                                     final_hold_s=.5 if a == 0 else .4))
        chosen, scores = calibrate(rows)
        self.assertEqual(chosen, {'2': .25, '3': 0., '4': 0., '5': 1., 'shared': 1.})
        self.assertTrue(all(r['eligible'] == 2 for r in scores if r['fingers'] == 2))
        with self.assertRaises(ValueError):
            calibrate(rows[:-1])
        with self.assertRaises(ValueError):
            calibrate(rows + [dict(rows[0], case='unseen_object')])
        rows[-1]['dot'] = not rows[-1]['dot']
        with self.assertRaises(ValueError):
            calibrate(rows)

    def test_paired_gains_and_losses_and_early_failure_coverage(self):
        weights = {'3': 0., 'shared': .25}
        pair = dict(case='mug/0', object='mug', episode=0, fingers=3, dot_success=True,
                    split='unseen', stage='complete')
        pairs = []
        for i in range(2):
            replays = []
            for a in set(policies(weights, 3).values()):
                success = a == (0., .25)[i]
                replays.append(dict(alpha=a, physical_success=success, strict_success=False,
                                    first_invalid_s=None, max_overlap_mm=.02, squeeze_missing='',
                                    lift_tip_rmse_n=.5, force_rmse_n=.2, moment_rmse_nm=.001,
                                    status='success' if success else 'below_height', lift_all_pct=0.))
            pairs.append(dict(pair, case=f'mug/{i}', episode=i, replays=replays))
        pairs.append(dict(pair, case='mug/2', episode=2, stage='dot', dot_success=False))
        pairs.append(dict(pair, case='mug/3', episode=3, stage='fit', dot_success=False, error='fit'))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            totals = publish(root, pairs, weights)
            with (root/'issues.csv').open(encoding='utf-8-sig') as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 4)
        by_method = {r['method']: r for r in totals if r['fingers'] == 3}
        shared = by_method['shared']
        self.assertEqual((shared['robot_wins'], shared['robot_losses']), (1, 1))
        self.assertEqual(by_method['torque']['robot_wins'], 0)
        robot = by_method['robot_specific']
        self.assertEqual((robot['paired_pct'], robot['transfer_pct']), (25., 50.))
        self.assertEqual(robot['successes_never_all_loaded'], 1)
        self.assertEqual(robot['errors'], 1)
