"""Paired batch tests with synthetic inputs, no grasp trials."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_compare_physics import XML, hand, toy
from video_grasps.compare import recovery as pilot
from video_grasps.compare import recovery_batch as batch


def item(name):
    return dict(case=f'{name}/0', object=name, episode=0, split='unseen', source='source')


def recorded(it, n, status):
    placed = status == 'placed'
    stage = 'dot' if placed else 'input' if status == 'input_blocked' else 'targets'
    return dict(it, episode='0', hand=batch.HANDS[n], stage=stage, status=status, placement=status,
                error='not settled' if stage == 'input' else '', placed=str(placed), targets_ok=str(placed),
                balanced='False' if placed else '', residual='', trace='', dot_result='', fit_max_mm='',
                dot_attempted=str(placed), dot_ok='False', hand_evaluated='False', hand_ok='False',
                strict_ok='False', lift_tip_rmse_n='')


class BatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.items = {it['case']: it for it in map(item, ('box', 'blocked'))}
        self.config = dict(baseline=str(self.root), object_folds={'box':0, 'blocked':1}, mode='targets',
                           options=6, budget=24, shared_alpha=.25, methods={'C':'haco_projected'})
        (self.root/'box/0').mkdir(parents=True)
        (self.root/'box/0/source.json').write_text('{}')
        self.raw = {}
        for case, it in self.items.items():
            for n in batch.HANDS:
                status = 'input_blocked' if case.startswith('blocked') else 'placed' if n == 2 else 'missing_site'
                self.raw[case, n] = recorded(it, n, status)

    def test_no_jobs_for_blocked_cases_and_no_successes_in_failed_only(self):
        with patch.object(batch, 'reference_data', return_value=(self.config, self.items, self.raw)):
            _, results, jobs = batch.plan(self.root, 'targets', ['C', 'D'], False)
            self.assertEqual(len(results), 8)
            self.assertEqual(jobs, [(item('box'), [2, 3, 4, 5])])
            self.assertEqual(set(results['blocked/0', 2]), {'KP', 'C', 'D'})
            _, results, jobs = batch.plan(self.root, 'targets', ['C', 'D'], True)
            self.assertEqual(len(results), 7)
            self.assertEqual(jobs, [(item('box'), [3, 4, 5])])
            with self.assertRaises(ValueError):
                batch.plan(self.root, 'targets', ['C', 'C'], True)

    def test_multi_hand_target_checkpoints_and_resume(self):
        out = self.root/'out'
        out.mkdir()
        xml = self.root/'scene.xml'
        xml.write_text(XML)
        demo = toy()
        def fake_load(baseline, root, it, *, contact_source):
            batch.checkpoint(root/it['case']/'source.json', dict(contact_source=contact_source,
                             active_frames=[1,1,1], active_vertex_samples=[1,1,1]))
            return demo
        info = dict(contact_source='haco_projected', active_frames=[1,1,1], active_vertex_samples=[1,1,1])
        with (patch.object(batch, 'load_paired', side_effect=fake_load) as load,
              patch.object(pilot, 'observations', return_value=(None, info)) as obs,
              patch.object(pilot, 'get_hand', side_effect=lambda n, root: hand(n)),
              patch.object(pilot, 'make_scene', return_value=(xml, None)),
              patch.object(pilot, 'rank', return_value=dict(winner=0)),
              patch.object(batch, 'prepare_linkage'),
              patch.object(batch, 'ProcessPoolExecutor', side_effect=lambda **kw: ThreadPoolExecutor(1)),
              redirect_stdout(io.StringIO())):
            for _ in range(2):
                results = {('box/0', n): {'KP': batch.baseline_row(
                    self.root, item('box'), n, self.raw['box/0', n], 'targets')} for n in (2,3)}
                batch.evaluate(out, self.config, results, [(item('box'), [2,3])], 1)
                self.assertTrue(all(arms['C']['placed'] for arms in results.values()))
            self.assertEqual((load.call_count, obs.call_count), (1, 1))
        self.assertIn('2/2 (100.0%)', (out/'report.md').read_text())
        self.assertNotIn('손 인양', (out/'report.md').read_text())

    def test_gain_loss_retention_and_transfer_contact_counts(self):
        results = {}
        for i, (old, new) in enumerate([(True,True),(False,True),(True,False),(False,False)]):
            name = f'item{i}'
            key = name+'/0', 2
            results[key] = {}
            for method, ok in [('KP',old), ('D',new)]:
                row = batch.baseline_row(self.root, item(name), 2, recorded(item(name), 2, 'placed'), 'full')
                row.update(method=method, stage='complete', dot_ok=True, hand_evaluated=True,
                           hand_ok=ok, assigned_ok=False, all_pad_fraction=.3 if ok else 0.)
                results[key][method] = row
        rows, groups, paired = batch.group_results(results, ['D'], 'full')
        self.assertEqual(len(rows), 8)
        self.assertEqual(groups[0]['with_contact_success'], 2)
        self.assertEqual(groups[0]['without_contact_success'], 0)
        self.assertEqual([paired[0]['hand_ok_'+k] for k in ('gained','lost','retained')], [1,1,1])
        with redirect_stdout(io.StringIO()):
            batch.publish(self.root, dict(mode='full', methods={'D':'soft'}), results)
        self.assertIn('1/2 (50.0%)', (self.root/'report.md').read_text())
        del results[key]['D']
        with self.assertRaises(ValueError):
            batch.group_results(results, ['D'], 'full')

    def test_early_unavailable_pose_and_no_trace_mismatches(self):
        it = item('box')
        raw = recorded(it, 2, 'placed')
        raw.update(stage='complete', hand_evaluated='True', dot_ok='True', hand_ok='True', trace='native.npz')
        batch.checkpoint(self.root/'native.json', dict(reference='dot_success', physical_success=True,
                         strict_success=False, assigned_contact_evaluation=dict(success=True),
                         all_pad_fraction=.84, target_up_n=1., hand_up_n=.9, force_rmse_n=.1))
        self.assertTrue(batch.baseline_row(self.root, it, 2, raw, 'full')['assigned_ok'])
        with self.assertRaises(ValueError):
            batch.baseline_row(self.root, it, 2, dict(raw, hand_ok='False'), 'full')
