"""Synthetic CDEF payloads and stubbed workers. No recordings are evaluated."""

import csv
import io
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import test_workspace_dots_study as fixture

from experiments.reachable_dots import study as base
from experiments.surface_workspace import study


class TestSurfaceRunner(unittest.TestCase):
    def setUp(self):
        upstream = fixture.TestWorkspaceRunner()
        self.addCleanup(upstream.doCleanups)
        upstream.setUp()
        upstream.launch()
        self.source = upstream.root
        self.root = self.source.parent / "FG"
        self.argv = [*upstream.argv, "--reference-f", str(self.source), "--output", str(self.root)]
        self.calls = []
        self.fail = None

        def generate_f(scene, prior, config, *, arm, samples):
            self.assertEqual((arm, samples), ("F", 4096))
            self.calls.append((scene, arm))
            return fixture._result(scene, arm)

        def generate_g(scene, prior, config):
            self.calls.append((scene, "G"))
            if self.fail == scene:
                raise RuntimeError("synthetic G error")
            # G builds its own shortlist, so its initial coordinates can differ from F.
            return fixture._result(scene, "D", delta=0.002)

        for stub in (
            patch.object(study, "ProcessPoolExecutor", side_effect=lambda **kw: ThreadPoolExecutor(1)),
            patch.dict(
                sys.modules,
                {
                    "experiments.workspace_dots.generate": SimpleNamespace(generate=generate_f),
                    "experiments.surface_workspace.generate": SimpleNamespace(generate=generate_g),
                },
            ),
        ):
            stub.start()
            self.addCleanup(stub.stop)

    def launch(self, *flags):
        with redirect_stdout(io.StringIO()) as output:
            study.run(study.arguments([*self.argv, *flags]))
        return output.getvalue()

    def test_plan_and_exact_failure_cohort(self):
        self.assertIn("F 2/3", self.launch("--plan"))
        self.assertIn("F 2/2", self.launch("--plan", "--cohort", "failures"))
        self.assertIn("F 0/1", self.launch("--plan", "--fingers", "3"))
        self.assertFalse(self.root.exists())
        with self.assertRaisesRegex(ValueError, "No matching"):
            self.launch("--plan", "--cohort", "failures", "--fingers", "3")
        self.launch("--cohort", "failures")
        self.assertCountEqual(self.calls, [(2, "G"), (4, "G")])

    def test_f_only_then_add_g(self):
        before = {p: base.digest(p) for p in self.source.rglob("*") if p.is_file()}
        self.launch("--f-only")
        self.assertEqual(self.calls, [(3, "F")])
        self.assertTrue((self.root / "completed_F.json").exists())
        self.assertFalse((self.root / "completed.json").exists())
        self.assertFalse((self.root / "G").exists())
        f_report = self.root / "summary_F.csv"
        saved_f = base.digest(f_report)
        with f_report.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["F_placed"] for r in rows], ["False", "True", "True"])
        self.assertNotIn("G_placed", rows[0])
        self.launch("--status", "--f-only")
        self.launch("--resume", "--workers", "2")
        self.launch("--resume")
        self.assertCountEqual(self.calls, [(3, "F"), (2, "G"), (3, "G"), (4, "G")])
        self.assertEqual(base.digest(f_report), saved_f)
        self.assertTrue((self.root / "completed.json").exists())
        self.assertEqual(before, {p: base.digest(p) for p in self.source.rglob("*") if p.is_file()})
        for name in ("selection.json", "after.npz", "pose.npz"):
            src, dst = [r / "F/pairs/box/0/4f" / name for r in (self.source, self.root)]
            self.assertEqual(src.read_bytes(), dst.read_bytes())
            self.assertFalse(src.samefile(dst))
        with (self.root / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["G_placed"] for r in rows], ["False"] * 3)
        with self.assertRaisesRegex(ValueError, "Cannot resume"):
            self.launch("--resume", "--cohort", "failures")
        (self.root / "comparisons_F.csv").write_text("changed")
        with self.assertRaisesRegex(ValueError, "Changed or incomplete"):
            self.launch("--status")

    def test_retry_only_failed_arm(self):
        self.fail = 3
        with self.assertRaisesRegex(SystemExit, "Incomplete"):
            self.launch()
        self.assertIn("errors 1", self.launch("--status"))
        self.assertFalse((self.root / "completed.json").exists())
        log = self.root / "errors/box/0/3f.log"
        self.assertIn("synthetic G error", log.read_text())
        self.calls.clear()
        self.fail = None
        self.launch("--resume")
        self.assertEqual(self.calls, [(3, "G")])
        self.assertFalse(log.exists())
        self.assertTrue((self.root / "completed.json").exists())
        (self.root / "F/pairs/box/0/4f/pose.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed DOT checkpoint"):
            self.launch("--status")

    def test_even_unselected_f_payload_validated(self):
        (self.source / "F/pairs/box/0/4f/pose.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed DOT checkpoint"):
            self.launch("--plan", "--fingers", "3")

    def test_changed_frozen_settings_rejected(self):
        config = self.source / "config.json"
        base.checkpoint(config, dict(base.read(config), samples=128))
        with self.assertRaisesRegex(ValueError, "Frozen CDEF differs"):
            self.launch("--plan")

    def test_outputs_and_worker_bounds(self):
        for flags in (
            ("--workers", "0"),
            ("--output", str(self.source / "bad")),
            ("--output", str(study.workspace.REFERENCE / "bad")),
        ):
            with (
                self.subTest(flags=flags),
                patch.object(study.argparse.ArgumentParser, "error", side_effect=SystemExit),
                self.assertRaises(SystemExit),
            ):
                self.launch(*flags)
