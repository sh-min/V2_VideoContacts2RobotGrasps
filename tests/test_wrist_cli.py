"""Exercise Stage 1 process routing without running either fitting or rendering."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from video_grasps.stage01_retarget import __main__ as cli


class WristCLI(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.clip = self.root / 'clip'
        self.clip.mkdir()
        self.camera = {'width': 4, 'height': 3, 'K': np.eye(3).tolist(), 'frames': 6}
        (self.clip / 'camera.json').write_text(json.dumps(self.camera))
        self.calib = self.root / 'calibration.json'
        self.calib.write_text('{}')
        self.mano = self.root / 'mano.npz'
        self.mano.touch()
        self.old = self.root / 'old'
        self.old.mkdir()
        np.savez(self.old / 'geometry.npz', K=np.eye(3), image_size=[4, 3], source_frame_ids=[3, 4])
        report = {'source_processed': str(self.clip), 'source_frames': [3, 4], 'camera_calibration': str(self.calib)}
        (self.old / 'geometry_report.json').write_text(json.dumps(report))
        self.pose = self.old / cli.POSE
        np.save(self.pose, np.eye(4))
        self.output = self.root / 'new'
        self.full = ['--processed', str(self.clip), '--mano-model', str(self.mano), '--episode', str(self.root / 'raw'),
                     '--output', str(self.output)]
        self.refit = ['refit', '--source', str(self.old), '--output', str(self.output)]

    def run_cli(self, args):
        stream = StringIO()
        with redirect_stdout(stream):
            cli.main(args)
        return stream.getvalue()

    def test_dexee_plans_route_only_its_solver(self):
        dexee = self.run_cli(['plan', '--hand', 'shadow_dexee', *self.full])
        other = self.run_cli(['plan', '--hand', 'leap_hand', *self.full])
        self.assertIn(cli.WORKER, dexee)
        self.assertIn('--wrist-guide human-palm', dexee)
        calibrated = self.run_cli(['plan', '--hand', 'shadow_dexee', *self.full, '--world-up-file', str(self.pose)])
        self.assertIn('--wrist-guide human-palm --world-up-file', calibrated)
        self.assertIn('grasp_retargeting.native_retarget', other)
        self.assertNotIn(cli.WORKER, other)
        self.assertFalse(self.output.exists())

    def test_all_native_refits_use_the_same_haco_reference(self):
        reference = self.old / 'haco_reference.npz'
        np.savez(reference, geometry_sha256=cli.digest(self.old / 'geometry.npz'),
                 source_frame_ids=[3, 4], probabilities=np.zeros((2, 778)))
        for hand in ('robotiq_2f85', 'leap_hand', 'shadow_hand', 'shadow_dexee'):
            with self.subTest(hand=hand), patch.object(cli, 'execute') as execute:
                output = self.root / hand
                self.run_cli(['refit', '--source', str(self.old), '--output', str(output),
                              '--hand', hand, '--haco-reference', str(reference)])
                _, command = execute.call_args.args
                expected = cli.WORKER if hand == 'shadow_dexee' else cli.NATIVE_HACO_WORKER
                self.assertEqual(command[command.index('-m') + 1], expected)
                copied = Path(command[command.index('--haco-reference') + 1])
                self.assertEqual(copied, output / cli.HACO_REFERENCE)
                manifest = json.loads((output / 'native_run.json').read_text())
                self.assertEqual(manifest['haco_reference']['sha256'], cli.digest(reference))
                self.assertEqual(cli.digest(copied), cli.digest(reference))

    def test_fresh_refit_uses_cached_measurements_and_writes_provenance(self):
        with patch.object(cli, 'execute') as execute:
            self.run_cli([*self.refit, '--plan'])
            execute.assert_not_called()
            self.assertFalse(self.output.exists())
            self.run_cli([*self.refit, '--world-up-file', str(self.pose)])
            stage, cmd = execute.call_args.args
            self.assertEqual(stage, 'retarget')
            self.assertIn(cli.WORKER, cmd)
            self.assertIn('human-palm', cmd)
            self.assertEqual(cmd[-1], str(self.pose))
            manifest = json.loads((self.output / 'native_run.json').read_text())
            self.assertEqual(manifest['start_frame'], 3)
            self.assertEqual(manifest['frames'], 2)
            self.assertEqual(manifest['dexee_wrist']['world_up_sha256'], cli.digest(self.pose))
            self.assertEqual(manifest['geometry_sha256']['geometry.npz'], cli.digest(self.old / 'geometry.npz'))
            self.assertTrue((self.output / cli.POSE).is_file())
            with self.assertRaises(FileExistsError):
                self.run_cli(self.refit)
            execute.assert_called_once()

    def test_resume_render_needs_a_completed_fit(self):
        def geometry_only(stage, command):
            self.assertEqual(stage, 'geometry')
            for name in cli.GEOMETRY:
                (self.output / name).write_bytes((self.old / name).read_bytes())

        with patch.object(cli, 'execute', side_effect=geometry_only):
            self.run_cli(['run', '--hand', 'shadow_dexee', *self.full, '--stop-after', 'geometry'])
        (self.output / 'trajectory.npz').touch()  # Left by an interrupted or unrelated worker.
        with patch.object(cli, 'execute') as execute, self.assertRaisesRegex(ValueError, 'completed retarget'):
            self.run_cli(['run', '--hand', 'shadow_dexee', *self.full, '--resume', '--from-stage', 'render'])
        execute.assert_not_called()

    def test_legacy_run_cannot_resume(self):
        self.output.mkdir()
        (self.output / 'native_run.json').write_text('{}')
        with patch.object(cli, 'execute') as execute, self.assertRaisesRegex(ValueError, 'legacy'):
            self.run_cli(['run', '--hand', 'shadow_dexee', *self.full, '--resume', '--from-stage', 'retarget'])
        execute.assert_not_called()
