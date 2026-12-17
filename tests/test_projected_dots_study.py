"""C always compares the exact recording/hand pair and keeps the B run immutable."""

import argparse
import csv
import io
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from experiments.projected_dots import study
from experiments.reachable_dots import study as base


def _publish(root, job, sha, passed):
    pose = {
        "gap_mm": [-0.4 if passed else -2.5, 0.7 if passed else 3.0],
        "max_abs_gap_mm": 0.7 if passed else 3.0,
        "max_pad_mm": 6.0,
        "max_local_gap_mm": 0.8,
        "max_angle_deg": 20.0,
        "passed": passed,
    }
    report = {"collision": {"object_mass_kg": 0.12}}
    dots = None
    if passed:
        pose.update(
            {
                k: [0.0]
                for k in (
                    "controls",
                    "wrist",
                    "joint_positions",
                    "joint_names",
                    "pad_point_world_m",
                    "object_point_world_m",
                    "pad_normal_world",
                    "object_normal_world",
                )
            }
        )
        report.update(
            status="placed", pose=pose, displacement_mm=[0.0], support={"balanced": False, "residual": 0.7}
        )
        dots = {"reference_pose": [0.0], "finger_names": ["index", "thumb"]}
    elif job["fingers"] == 2:
        report.update(status="outside_hand_bounds")
    else:
        report.update(status="no_verified_pose", closest_metrics=pose, closest_failed=["penetration"])
    return base.publish(base.folder(root, job), job, sha, report, dots)


class TestProjectedStudy(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "B"
        self.output = Path(tmp.name) / "C"
        self.source.mkdir()
        source = self.output.parent / "fixtures"
        self.argv = ["--input", str(source), "--baseline", str(self.source), "--output", str(self.output)]
        (source / "sites").mkdir(parents=True)
        recording = source / "I/pairs/box/0"
        recording.mkdir(parents=True)
        base.checkpoint(source / "sites/config.json", {"reference": "stub"})
        jobs = []
        for n in (2, 3, 4):
            record = recording / f"{n}f.json"
            record.write_text("fixture")
            jobs.append({"case": "box/0", "fingers": n, "record": base.digest(record)})
        self.b = {
            "method": "reachable_dots_B",
            "branches": 3,
            "steps": 40,
            "total_available": 3,
            "source_config": base.digest(source / "sites/config.json"),
            "jobs": jobs,
            "code": {"old.py": "hash"},
        }
        base.checkpoint(self.source / "config.json", self.b)
        sha = base.digest(self.source / "config.json")
        rows = {
            base.folder(self.source, j): _publish(self.source, j, sha, j["fingers"] == 3)
            for j in self.b["jobs"]
        }
        base.finalize(self.source, self.b, rows)
        self.stub = patch.object(base, "plan", side_effect=lambda args: deepcopy(self.b))
        self.stub.start()
        self.addCleanup(self.stub.stop)

    def args(self, *extra):
        return study.arguments([*self.argv, *extra])

    def test_exact_pairs_and_signed_depth(self):
        spec = study.plan(self.args())
        self.assertEqual(spec["baseline_placed"], 1)
        self.assertEqual([j["fingers"] for j in spec["jobs"]], [2, 4])
        self.assertIsNone(spec["jobs"][0]["baseline"]["b_penetration_mm"])
        self.assertEqual(spec["jobs"][1]["baseline"]["b_penetration_mm"], 2.5)
        filtered = study.plan(self.args("--cohort", "all", "--cases", "box/0", "--fingers", "3"))
        self.assertEqual([j["fingers"] for j in filtered["jobs"]], [3])
        with self.assertRaisesRegex(ValueError, "No matching pair"):
            study.plan(self.args("--fingers", "3"))
        with redirect_stdout(io.StringIO()):
            study.run(self.args("--plan"))
        self.assertFalse(self.output.exists())

    def test_changed_source_or_payload_rejected_even_on_unselected_hands(self):
        original = self.b["jobs"][1]["record"]
        self.b["jobs"][1]["record"] = "changed"
        with self.assertRaisesRegex(ValueError, "differs from the frozen"):
            study.plan(self.args())
        self.b["jobs"][1]["record"] = original
        (base.folder(self.source, self.b["jobs"][1]) / "pose.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed DOT checkpoint"):
            study.plan(self.args())

    def test_paired_completion_status_and_resume(self):
        args = self.args("--cohort", "all")
        before = base.digest(self.source / "completed.json")

        def synthetic(options, spec, config_sha, todo, pairs, errors):
            for job in todo:
                row = _publish(options.output, job, config_sha, job["fingers"] == 4)
                pairs[base.folder(options.output, job)] = study._paired(options.output, job, row)

        output = io.StringIO()
        with patch.object(study, "_execute", side_effect=synthetic) as execute, redirect_stdout(output):
            study.run(args)
            study.run(self.args("--status"))
            study.run(self.args("--cohort", "all", "--resume", "--workers", "2"))
            execute.assert_called_once()
            with self.assertRaisesRegex(ValueError, "Cannot resume"):
                study.run(self.args("--cohort", "all", "--rounds", "3", "--resume"))
        self.assertIn("All matched | 1/3 | 1/3 | 0/3 | 1/2 | 1/1", output.getvalue())
        with (self.output / "summary.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["recovered"] for r in rows], ["False", "False", "True"])
        self.assertEqual([r["lost"] for r in rows], ["False", "True", "False"])
        self.assertEqual((rows[-1]["b_penetration_mm"], rows[-1]["penetration_mm"]), ("2.5", "0.4"))
        self.assertEqual(base.digest(self.source / "completed.json"), before)
        (self.output / "summary.csv").write_text("changed")
        with self.assertRaisesRegex(ValueError, "Changed or incomplete"), redirect_stdout(output):
            study.run(self.args("--cohort", "all", "--resume"))

    def test_worker_retry_only_reprocesses_the_error(self):
        calls = []

        def generate(n, prior, config, *, branches, steps, rounds):
            calls.append(n)
            if n == 4 and calls.count(n) == 1:
                raise RuntimeError("synthetic error")
            self.assertEqual((branches, steps, rounds), (3, 40, 2))
            return {"collision": {"object_mass_kg": 0.1}, "status": "outside_hand_bounds"}, None

        with (
            redirect_stdout(io.StringIO()),
            patch.object(study, "ProcessPoolExecutor", side_effect=lambda **kw: ThreadPoolExecutor(1)),
            patch.object(base, "load_scene", side_effect=lambda source, case, n, cfg: n),
            patch.object(base, "prior_for", return_value=None),
            patch.dict(
                sys.modules, {"experiments.projected_dots.generate": SimpleNamespace(generate=generate)}
            ),
        ):
            with self.assertRaisesRegex(SystemExit, "Correct the errors"):
                study.run(self.args())
            log = self.output / "errors/box/0/4f.log"
            self.assertIn("synthetic error", log.read_text())
            self.assertFalse((self.output / "completed.json").exists())
            study.run(self.args("--resume"))
            self.assertFalse(log.exists())
            self.assertTrue((self.output / "completed.json").exists())
            self.assertEqual(calls, [2, 4, 4])

    def test_output_and_nonpositive_settings_rejected(self):
        for flags in (("--output", str(self.source / "bad")), ("--rounds", "0"), ("--steps", "3")):
            with (
                self.subTest(flags=flags),
                patch.object(argparse.ArgumentParser, "error", side_effect=SystemExit),
                self.assertRaises(SystemExit),
            ):
                self.args(*flags)
