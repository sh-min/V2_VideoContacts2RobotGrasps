"""J cohort, paired reporting, frozen inputs, native replay and checkpoint recovery."""

import csv
import os
import unittest
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import test_contact_ik_replay as fixtures
import test_gpu_mesh_sites as boxes

from experiments.contact_ik import plan, report, study
from video_grasps.compare.prepare import MODELS, ROOT


def saved_row(job, status, verdict=False):
    r = dict(job, status=status)
    if status == "evaluated":
        for arm, result in (("I", job["I_success"]), ("J", verdict)):
            r[arm] = dict.fromkeys(report.METRICS, 0)
            r[arm].update(success=result, peak_cm=9.0 if result else 0.0)
    return r


class TestJ(unittest.TestCase):
    def test_fixed_denominators_and_no_start(self):
        jobs = [
            {"case": f"x/{k}", "fingers": 3, "object_mass_kg": 0.24, "I_success": k < 2, "regression": k == 2}
            for k in range(4)
        ]
        spec = {"planned": 8, "dot_total": 4, "jobs": jobs, "by_hand": {"3": 8}}
        rows = {
            plan.key(j): saved_row(j, s, w)
            for j, s, w in zip(
                jobs,
                ["evaluated", "no_clear_start", "evaluated", "error"],
                [False, False, True, False],
                strict=True,
            )
        }
        text = report.summary(spec, rows)
        self.assertIn("2/8 (25.0%) → J 1/8 (12.5%)", text)
        self.assertIn("| 전체 | 2/4 (50.0%) | 1/4 (25.0%) | 2/4 | 0/2 (0.0%) | 1/2 (50.0%) | 1 | 1 |", text)
        self.assertIn("오류 1건", text)
        self.assertNotIn("두 단계 모두 성공", report.summary(dict(spec, dot_total=6), rows))
        with TemporaryDirectory() as tmp:
            report.publish(Path(tmp), spec, {})
            with (Path(tmp) / "comparison.csv").open(encoding="utf-8-sig") as stream:
                pending = list(csv.DictReader(stream))
            self.assertEqual(len(pending), 4)
            self.assertEqual(
                (pending[0]["status"], pending[0]["I_success"], pending[0]["J_success"]),
                ("pending", "True", ""),
            )

    @unittest.skipUnless((plan.DEFAULT_INPUT / "comparison.csv").exists(), "Needs the I results")
    def test_saved_scope_selection(self):
        cfg = plan.read(plan.DEFAULT_INPUT / "config.json")
        for scope, count in (("all", 569), ("failures", 329), ("regressions", 82)):
            jobs, total, hands = plan.select(study.arguments(["--scope", scope]), cfg)
            self.assertEqual((len(jobs), total, sum(hands.values())), (count, 569, 1336))
            self.assertEqual(sum(j["I_success"] for j in jobs), 240 if scope == "all" else 0)

    @unittest.skipUnless((ROOT / "runs/attention_full/models/wrench_0.pt").exists(), "Needs frozen KP")
    @patch.dict(os.environ, CGR_MODEL_DIR=str(MODELS))
    def test_synthetic_native_run(self):
        box = boxes.TestMeshSites()
        box.setUp()
        self.addCleanup(box.doCleanups)
        source, row = fixtures.synthetic_source(box)
        # Bind the full saved I metadata to the two-piece synthetic box.
        root = box.work / "baseline"
        root.mkdir()
        source = source.rename(root / "I")
        hand = plan.read(
            source
            / row["traces"]
            / "hand/cpu"
            / row["case"]
            / f"{row['fingers']}f/x8/alpha_0.25/metrics.json"
        )
        row.update(
            status="ready",
            preload_n=1.0,
            planner_mass_kg=row["object_mass_kg"],
            tip_clipped=hand["tip_clipped"],
            saturation_frames=hand["saturation_frames"],
        )
        study.save(plan.entry(source, row), row)
        cfg = dict(
            plan.SOURCE_SETTINGS,
            pairs=[plan.key(row)],
            code=plan.code_hashes(ROOT / "video_grasps"),
            packages={k: version(k) for k in ("mujoco", "numpy", "scipy")},
        )
        study.save(root / "config.json", cfg)
        with (root / "comparison.csv").open("w") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    "case",
                    "fingers",
                    "object_mass_kg",
                    "I_dot_gpu",
                    "I_hand_cpu",
                    "I_hand_reference",
                    "I_dot_error",
                    "I_hand_error",
                    "G_dot_gpu",
                    "G_hand_cpu",
                ]
            )
            writer.writerow(
                [
                    row["case"],
                    row["fingers"],
                    row["object_mass_kg"],
                    True,
                    row["hand_cpu"],
                    "dot_success",
                    "",
                    "",
                    True,
                    True,
                ]
            )
        dest = box.work / "trial"
        options = ["--input", str(root), "--output", str(dest), "--workers", "1"]
        study.run(study.arguments(options + ["--plan"]))
        self.assertFalse(dest.exists())
        study.run(study.arguments(options))
        path = plan.entry(dest, row)
        pair = plan.read(path)
        self.assertEqual(pair["status"], "evaluated")
        self.assertEqual(pair["I"]["success"], row["hand_cpu"])
        self.assertIn("weak_up", pair["J"])
        self.assertLessEqual(pair["J"]["pre_count"], 2)
        self.assertEqual(len(pair["files"]), 2)
        before = (dest / "comparison.csv").read_bytes()
        with patch.object(study, "ProcessPoolExecutor", side_effect=AssertionError("Unexpected rerun")):
            study.run(study.arguments(options + ["--resume", "--workers", "2"]))
        self.assertEqual(before, (dest / "comparison.csv").read_bytes())
        args = study.arguments(options + ["--resume", "--plan"])
        with patch("experiments.contact_ik.replay.replay", side_effect=ValueError(study.NO_START)):
            attempt = dest / "test_nostart"
            spec = plan.read(dest / "config.json")
            blocked = study.trial(source, dest, attempt, spec["jobs"][0])
            self.assertEqual(blocked["status"], "no_clear_start")
            self.assertNotIn("J", blocked)
        with patch("experiments.contact_ik.replay.replay", side_effect=ValueError("unexpected")):
            failed = study.trial(source, dest, dest / "test_error", spec["jobs"][0])
            self.assertEqual(failed["status"], "error")
            study.save(path, failed)
            self.assertEqual(study.completed(dest, spec), {})
            study.save(path, pair)
        (dest / next(iter(pair["files"]))).write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "Changed J archive"):
            study.run(args)
        (source / row["reference_path"] / "fit.npz").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "Changed J cohort"):
            study.run(args)
