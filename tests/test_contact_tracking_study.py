"""Failure selection, immutable J recordings and resumable native K trials."""

import os
import unittest
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import test_gpu_mesh_sites as boxes
from test_contact_tracking_replay import synthetic_j

from experiments.contact_ik import report as j_report
from experiments.contact_ik.plan import (
    ROOT,
    SOURCE_SETTINGS,
    code_hashes,
    entry,
    key,
    read,
)
from experiments.contact_ik.study import save
from experiments.contact_tracking import plan, study
from video_grasps.compare.inputs import HANDS
from video_grasps.compare.prepare import MODELS
from video_grasps.files import digest


def _j_archive(source, rows):
    jobs = []
    for row in rows:
        job = {k: row[k] for k in ("case", "fingers", "object_mass_kg")}
        job.update(I_success=False, regression=False)
        jobs.append(job)
        row.update(job, status="evaluated", I=dict(row["J"], success=False))
        save(entry(source, row), row)
    spec = {
        "arm": "J",
        "baseline": SOURCE_SETTINGS,
        "jobs": jobs,
        "scope": "all",
        "planned": len(jobs),
        "by_hand": {str(n): sum(j["fingers"] == n for j in jobs) for n in range(2, 6)},
        "dot_total": len(jobs),
        "native_code": code_hashes(ROOT / "video_grasps"),
        "code": code_hashes(ROOT / "experiments/contact_ik"),
        "packages": {k: version(k) for k in ("mujoco", "numpy", "scipy")},
    }
    save(source / "config.json", spec)
    j_report.publish(source, spec, {key(r): r for r in rows})
    return spec


class TestTrackingStudy(unittest.TestCase):
    def test_filters_exclude_successful_hands_and_reject_modified_verdict(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp).resolve()
            rows = []
            for n in range(2, 6):
                metrics = dict.fromkeys(j_report.METRICS, 0)
                metrics.update(success=n == 5, missing_pre=n in (2, 3, 5))
                rows.append({"case": "cube/0", "fingers": n, "object_mass_kg": 0.12, "J": metrics})
            cfg = _j_archive(source, rows)

            def pick(*extra):
                args = study.arguments(["--input", tmp, "--plan", *extra])
                selected, failed = plan.select(args, cfg)
                self.assertEqual(failed, 3)
                return [r["fingers"] for r in selected]

            self.assertEqual(pick(), [2, 3, 4])
            self.assertEqual(pick("--scope", "missing"), [2, 3])
            self.assertEqual(pick("--cases", "cube/0", "--fingers", "3", "5"), [3])
            with self.assertRaisesRegex(ValueError, "No matching"):
                pick("--fingers", "5")
            with self.assertRaisesRegex(ValueError, "separate K"):
                study.run(study.arguments(["--input", tmp, "--output", str(source / "K"), "--plan"]))
            rows[-1]["J"]["success"] = False
            save(entry(source, rows[-1]), rows[-1])
            with self.assertRaisesRegex(ValueError, "differs"):
                pick()

    @unittest.skipUnless((plan.DEFAULT_INPUT / "comparison.csv").is_file(), "Needs completed J")
    def test_saved_scope_selection(self):
        cfg = read(plan.DEFAULT_INPUT / "config.json")
        for scope, count in (("failures", 242), ("missing", 148)):
            args = study.arguments(["--scope", scope])
            rows, failed = plan.select(args, cfg)
            self.assertEqual((len(rows), failed, cfg["dot_total"], cfg["planned"]), (count, 242, 569, 1336))
            self.assertFalse(any(row["J"]["success"] for row in rows))
            self.assertEqual(sum(row["J"]["missing_pre"] for row in rows), 148)

    @unittest.skipUnless((ROOT / "runs/attention_full/models/wrench_0.pt").is_file(), "Needs frozen KP")
    @unittest.skipUnless((MODELS / HANDS[2]).is_dir(), "Needs native gripper model")
    @patch.dict(os.environ, CGR_MODEL_DIR=str(MODELS))
    def test_synthetic_replay_and_resume(self):
        box = boxes.TestMeshSites()
        box.setUp()
        self.addCleanup(box.doCleanups)
        source, row = synthetic_j(box)
        _j_archive(source, [row])
        original = {p: digest(p) for p in source.rglob("*") if p.is_file()}
        dest = box.work / "K"

        def run(*extra):
            options = ["--input", str(source), "--output", str(dest), "--workers", "1", *extra]
            study.run(study.arguments(options))

        run("--plan")
        self.assertFalse(dest.exists())
        run()
        spec = read(dest / "config.json")
        path = entry(dest, row)
        pair = read(path)
        self.assertEqual(pair["status"], "evaluated")
        self.assertFalse(pair["J"]["success"])
        for arm in ("J", "K"):
            self.assertIsInstance(pair[arm]["started_on_support"], bool)
            self.assertIn("tip_clipped", pair[arm])
            self.assertIn("saturation_frames", pair[arm])
        self.assertEqual(
            set(pair["files"]), {pair["work"] + "/" + name for name in ("native.npz", "metrics.json")}
        )
        before = (dest / "comparison.csv").read_bytes()
        with patch.object(study, "ProcessPoolExecutor", side_effect=AssertionError("Unexpected rerun")):
            run("--resume", "--workers", "2")
            run("--status")
        self.assertEqual(before, (dest / "comparison.csv").read_bytes())
        self.assertEqual(original, {p: digest(p) for p in source.rglob("*") if p.is_file()})
        with patch("experiments.contact_tracking.replay.replay", side_effect=ValueError("interrupted")):
            failed = study.trial(source, dest, dest / "test_error", spec["jobs"][0])
            self.assertEqual(failed["status"], "error")
            self.assertTrue((dest / failed["work"] / "error.log").exists())
            save(path, failed)
            self.assertEqual(study.completed(dest, spec), {})
        save(path, dict(pair, seconds=0))
        with self.assertRaisesRegex(ValueError, "Changed K record"):
            run("--resume", "--plan")
        save(path, pair)
        (dest / pair["work"] / "native.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed K archive"):
            run("--resume", "--plan")
        (source / next(iter(row["files"]))).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed J fit"):
            run("--resume", "--plan")
