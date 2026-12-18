"""Synthetic compound-scene tests for the G-to-lift archive adapter."""

import unittest
from dataclasses import asdict
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import test_reachable_dots as synthetic

from experiments.contact_ik.plan import SOURCE_SETTINGS
from experiments.dot_reachability.models import CALIBRATION
from experiments.reachable_dots import study
from experiments.surface_lift import prepare
from experiments.surface_workspace.generate import generate
from video_grasps.compare.full import checkpoint, read
from video_grasps.files import digest
from video_grasps.gpu_lift import mass
from video_grasps.gpu_lift.force_qp import ForceSettings, PlanningError

HAS_ASSETS = (synthetic.MODELS / "ranked.json").is_file() and (
    CALIBRATION / "native_linkage_table.npz"
).is_file()


def box(test):
    """Build a measured-mass synthetic I input and a real verified 2F G result."""
    fixture = synthetic.TestGeneration()
    test.addCleanup(fixture.doCleanups)
    scene, prior, config = fixture.case()
    output = TemporaryDirectory()
    test.addCleanup(output.cleanup)
    root = Path(output.name)
    source, placement = root / "mesh", root / "placement"
    placement.mkdir()
    name, n = scene.item["case"], 2
    for archive in ("I", "sites"):
        copytree(scene.xml.parents[6] / archive, source / archive)
    checkpoint(source / "config.json", dict(SOURCE_SETTINGS, force_qp=asdict(ForceSettings())))
    record = source / "I/pairs" / name / f"{n}f.json"
    checkpoint(record, dict(read(record), dot_gpu=False))
    job = {"case": name, "fingers": n, "record": digest(record), "baseline": {"b_placed": True}}
    checkpoint(
        placement / "config.json",
        {
            "method": prepare.METHOD,
            "arms": {"G": {"seed": "surface_workspace", "steps": 120}},
            "source": str(source),
            "source_config": digest(source / "sites/config.json"),
            "source_manifest": digest(source / "sites/completed.json"),
            "jobs": [job],
            "cohort": "all",
            "total_available": 1,
            "code": {},
        },
    )
    report, targets = generate(scene, prior, config)
    test.assertEqual(report["status"], "placed")
    study.publish(
        study.folder(placement / "G", job),
        dict(job, arm="G"),
        digest(placement / "config.json"),
        report,
        targets,
    )
    labels = patch.object(mass, "load_masses", return_value={"box": 0.24})
    labels.start()
    test.addCleanup(labels.stop)
    return source, placement, name, n


@unittest.skipUnless(HAS_ASSETS, "Requires native hand assets and frozen KP weights")
class TestPrepare(unittest.TestCase):
    def setUp(self):
        self.source, self.placement, self.name, self.n = box(self)
        self.upstream = self.placement / "G/pairs" / self.name / f"{self.n}f"
        self.attempt = self.source.parent / "attempt"
        self.folder = self.attempt / "_prepared" / self.name / f"{self.n}f"

    def stream(self):
        (item,) = prepare.iter_surface(
            self.source,
            self.placement,
            self.attempt,
            [self.name],
            pending={(self.name, self.n)},
        )
        return item[2:]

    def test_frozen_hand_and_original_vertices_survive_reload(self):
        before = {p: digest(p) for p in self.source.parent.rglob("*") if p.is_file()}
        case, status = self.stream()
        if status != "ready":
            self.fail((self.folder / "prepare_error.log").read_text())
        self.assertEqual(case.folder, self.folder)
        self.assertEqual(before, {p: digest(p) for p in before})
        self.assertEqual(case.loads.shape, (1, self.n))
        self.assertEqual(case.report["parts"], 2)
        self.assertEqual(case.report["force_qp"]["preload_n"], 1.0)
        self.assertEqual(case.report["force_qp"]["planner_mass_kg"], 0.24)
        self.assertAlmostEqual(case.report["table_shift_m"], 0.0015, places=7)
        self.assertEqual(digest(self.upstream / "after.npz"), digest(self.folder / "targets.npz"))
        self.assertEqual(digest(self.upstream / "pose.npz"), digest(self.folder / "pose.npz"))
        with patch.object(prepare, "plan_forces", side_effect=AssertionError("second solve")):
            reloaded = prepare.load_prepared(self.folder, self.name, self.n)
        np.testing.assert_array_equal(reloaded.pose, case.pose)
        np.testing.assert_array_equal(reloaded.vertices, case.vertices)
        np.testing.assert_array_equal(reloaded.loads, case.loads)
        self.assertEqual(reloaded.report, case.report)
        for key in case.targets:
            np.testing.assert_array_equal(reloaded.targets[key], case.targets[key])
        (self.folder / "pose.npz").write_bytes(b"changed pose")
        with self.assertRaisesRegex(ValueError, "Changed prepared input"):
            prepare.load_prepared(self.folder, self.name, self.n)

    def test_unbalanced_still_attempts_qp_and_logs_solver_error(self):
        # A residual wrench must not block an otherwise valid G placement.
        path = self.upstream / "selection.json"
        report = read(path)
        report["support"]["balanced"] = False
        with np.load(self.upstream / "after.npz", allow_pickle=False) as archive:
            targets = dict(archive)
        result = read(self.upstream / "result.json")
        self.upstream.rename(self.source.parent / "previous")
        study.publish(self.upstream, result["job"], result["config_sha256"], report, targets)
        with patch.object(prepare, "plan_forces", side_effect=PlanningError("synthetic QP failure")) as qp:
            self.assertEqual(self.stream(), (None, "prepare_error"))
            qp.assert_called_once()
        self.assertIn("synthetic QP failure", (self.folder / "prepare_error.log").read_text())
        self.assertFalse((self.folder / "selection.json").exists())

    def test_changed_targets_and_output_overlap(self):
        self.attempt = self.placement / "bad"
        with self.assertRaisesRegex(ValueError, "outside both input archives"):
            self.stream()
        self.attempt = self.source.parent / "attempt"
        (self.upstream / "after.npz").write_bytes(b"changed")
        self.assertEqual(self.stream(), (None, "prepare_error"))
        self.assertIn("Changed DOT checkpoint", (self.folder / "prepare_error.log").read_text())
