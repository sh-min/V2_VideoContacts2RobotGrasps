"""Interleaved recordings, interrupted hand jobs and GPU run compatibility."""

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from video_grasps.compare.full import checkpoint, read
from video_grasps.files import digest
from video_grasps.gpu_lift import __main__ as cli
from video_grasps.gpu_lift import frozen


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.root = base / "out"
        self.root.mkdir()
        self.names = ["apple/0", "lemon/0", "apple/1", "lemon/1"]
        self.pairs = [(name, n) for name in self.names for n in [3, 5]]
        self.upgrade = read(Path(cli.__file__).with_name("object_batch_upgrade.json"))
        self.spec = {
            "mode": "frozen",
            "code": {**self.upgrade["after"], "physics.py": "abc"},
            "inputs": {"id": 1},
        }
        self.old = dict(self.spec, code={**self.spec["code"], **self.upgrade["before"]})
        checkpoint(self.root / "config.json", self.old)

    def test_serial_order_unchanged_and_gpu_groups_are_contiguous(self):
        self.assertEqual(frozen.pending_recordings(self.pairs, by_object=False), self.names)
        self.assertEqual(
            frozen.pending_recordings(self.pairs, by_object=True),
            ["apple/0", "apple/1", "lemon/0", "lemon/1"],
        )

    def test_only_recognized_scheduler_upgrade_can_resume(self):
        for other in (
            dict(self.spec, inputs={"id": 2}),
            dict(self.spec, code={**self.spec["code"], "physics.py": "changed"}),
            dict(self.spec, code={**self.spec["code"], "gpu_lift/frozen.py": "changed"}),
        ):
            with self.assertRaisesRegex(ValueError, "Resume configuration"):
                cli.resume_config(self.root, other, check_only=False)
        self.assertEqual(read(self.root / "config.json"), self.old)
        self.assertFalse((self.root / "config.before_object_batches.json").exists())

    def test_no_settle_is_frozen_only_with_distinct_output_and_resume(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.arguments(["pilot", "--no-settle"])
        base = ["frozen", "--hybrid", "--input", str(self.root), "--fingers", "3"]
        settled = cli.arguments(base)
        direct = cli.arguments([*base, "--no-settle"])
        self.assertNotEqual(settled.output, direct.output)
        checkpoint(self.root / "completed.json", {})
        old = cli.config(settled, self.pairs, {})
        new = cli.config(direct, self.pairs, {})
        self.assertEqual(old["initial_pose"], "settled")
        self.assertEqual(new, dict(old, initial_pose="stage1_reference"))
        checkpoint(self.root / "config.json", old)
        with self.assertRaisesRegex(ValueError, "Resume configuration"):
            cli.resume_config(self.root, new, check_only=False)
        checkpoint(self.root / "config.json", new)
        with self.assertRaisesRegex(ValueError, "Resume configuration"):
            cli.resume_config(self.root, old, check_only=False)
        cli.resume_config(self.root, new, check_only=True)

    def test_legacy_batched_results_only_resume_with_settling(self):
        batched = dict(self.spec, code={**self.spec["code"], **self.upgrade["batched"]})
        checkpoint(self.root / "config.json", batched)
        with self.assertRaisesRegex(ValueError, "Resume configuration"):
            cli.resume_config(self.root, dict(self.spec, initial_pose="stage1_reference"), check_only=False)
        spec = dict(self.spec, initial_pose="settled")
        cli.resume_config(self.root, spec, check_only=False)
        self.assertEqual(read(self.root / "config.before_no_settle.json"), batched)
        self.assertEqual(read(self.root / "config.json"), spec)

    def test_resume_plan_is_read_only_then_retries_only_pending_pairs(self):
        args = cli.arguments(["frozen", "--hybrid", "--fingers", "3", "5", "--resume", "--plan"])
        args.output = self.root
        path = self.root / "pairs/apple/0"
        path.mkdir(parents=True)
        checkpoint(path / "5f.json", {"case": "apple/0", "fingers": 5, "status": "unsettled"})
        checkpoint(
            path / "3f.json", {"case": "apple/0", "fingers": 3, "status": "ready", "hand_error": "retry"}
        )

        def snapshot():
            return {p: digest(p) for p in self.root.rglob("*") if p.is_file()}

        def prepare(root, attempt, names, hands, *, pending, no_settle):
            self.assertFalse(no_settle)
            self.assertEqual(names, ["apple/0", "apple/1", "lemon/0", "lemon/1"])
            self.assertEqual(pending, set(self.pairs) - {("apple/0", 5)})
            return [(k, n) for k in names for n in hands if (k, n) in pending]

        def results(items, attempt, options):
            for name, n in items:
                yield {"case": name, "fingers": n, "status": "unsettled", "elapsed_s": 0.0}

        with (
            redirect_stdout(io.StringIO()) as log,
            patch.object(cli, "hardware", return_value={}),
            patch.object(cli, "config", return_value=self.spec),
            patch.object(frozen, "frozen_plan", return_value=self.pairs),
            patch.object(frozen, "iter_frozen", side_effect=prepare) as stream,
            patch.object(cli, "batched", side_effect=results),
            patch.object(cli, "write_report") as report,
        ):
            before = snapshot()
            cli.run(args)
            self.assertIn("1/8 complete | 7 remaining", log.getvalue())
            self.assertIn("4 recordings / 2 objects | 4 object-hand groups", log.getvalue())
            self.assertEqual(snapshot(), before)
            stream.assert_not_called()
            args.plan = False
            cli.run(args)
            self.assertEqual(read(self.root / "config.before_object_batches.json"), self.old)
            self.assertEqual(read(self.root / "config.json"), self.spec)
            self.assertEqual(digest(path / "5f.json"), before[path / "5f.json"])
            rows = report.call_args.args[1]
            self.assertEqual([(r["case"], r["fingers"]) for r in rows], self.pairs)
            cli.run(args)
            self.assertIn("8/8 complete | 0 remaining", log.getvalue())
            stream.assert_called_once()
