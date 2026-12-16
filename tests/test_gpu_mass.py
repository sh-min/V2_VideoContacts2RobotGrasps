"""Mass data provenance, matched denominators and changes to the frozen physical model."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np

from video_grasps.compare.dots import load_candidates
from video_grasps.compare.full import checkpoint
from video_grasps.files import digest
from video_grasps.gpu_lift import frozen, mass
from video_grasps.gpu_lift.__main__ import arguments
from video_grasps.gpu_lift.synthetic import cube


class MassTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "object_masses.json"

    def test_catalog_rejects_bad_values_and_unpinned_changes(self):
        for bad in [-1, 0, True, "0.12", float("nan")]:
            self.source.write_text(json.dumps([{"object_id": "box", "mass_kg": bad}]))
            with patch.object(mass, "SHA256", digest(self.source)), self.assertRaises(ValueError):
                mass.load_masses(self.source)
        self.source.write_text("[]")
        with self.assertRaisesRegex(ValueError, "Unexpected HRDexDB"):
            mass.load_masses(self.source)

    def test_matched_reporting_rejects_wrong_mass_and_unknown_object(self):
        pairs = [("box/0", 3), ("box/0", 4), ("unknown/0", 3)]
        args = SimpleNamespace(input=self.root / "source", output=self.root / "new")
        args.output.mkdir()
        args.input.mkdir()
        checkpoint(args.input / "completed.json", {})
        archive = self.root / "archive"
        archive.mkdir()
        checkpoint(
            archive / "config.json",
            {
                "mode": "frozen",
                "stage": "both",
                "hybrid": True,
                "gpu_only": False,
                "initial_pose": "stage1_reference",
                "input": str(args.input),
                "pairs": pairs,
                "alpha": 0.25,
                "hand_substeps": 8,
                "inputs": {"completed.json": digest(args.input / "completed.json")},
            },
        )
        folder = archive / "pairs/box/0"
        folder.mkdir(parents=True)
        trials = archive / "t/dot/gpu"
        trials.mkdir(parents=True)
        checkpoint(trials / "summary.json", {"trials": [{"success": False, "lift_command_started": True}]})
        checkpoint(
            folder / "3f.json",
            {"case": "box/0", "fingers": 3, "trials": 1, "traces": "t", "dot_gpu": False, "hand_cpu": True},
        )
        checkpoint(folder / "4f.json", {"case": "box/0", "fingers": 4, "dot_error": "fixture"})
        with (
            patch.object(mass, "BASELINE", archive),
            patch.object(mass, "load_masses", return_value={"box": 0.018, "unknown": None}),
        ):
            exp = mass.MassComparison(args, pairs)
        self.assertEqual(exp.pairs, pairs[:2])
        self.assertEqual(exp.missing, {"unknown": 1})
        done = {
            key: {"status": "ready", "object_mass_kg": 0.018, "dot_gpu": True, "hand_cpu": False}
            for key in exp.pairs
        }
        exp.validate_resume(done)
        exp.publish(args.output, done)
        with (args.output / "mass_comparison.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]["fixed120_dot_gpu"], "")
        self.assertIn("1/2 | 1 | 0 |", (args.output / "mass_comparison.md").read_text())
        done[pairs[0]]["object_mass_kg"] = 0.12
        with self.assertRaisesRegex(ValueError, "Wrong mass"):
            exp.validate_resume(done)
        with (
            patch.object(mass, "BASELINE", archive),
            patch.object(mass, "load_masses", return_value={"box": 0.018}),
            self.assertRaisesRegex(ValueError, "Unmatched"),
        ):
            mass.MassComparison(args, pairs)

    def test_shape_and_inertia_at_both_mass_extremes(self):
        for kg in [0.003, 0.502]:
            case = cube(self.root / str(kg))
            old = mujoco.MjModel.from_xml_path(str(case.xml))
            updated = frozen._apply_mass(case.xml, old, kg)
            self.assertAlmostEqual(updated.body("object").mass[0], kg)
            self.assertNotEqual(frozen.settling.fingerprint(updated), case.fingerprint)
            np.testing.assert_allclose(
                updated.body("object").inertia, old.body("object").inertia * kg / 0.12
            )
            np.testing.assert_array_equal(updated.mesh_vert, old.mesh_vert)

    def test_weight_changes_lp_but_preserves_other_commands(self):
        normals = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
        inputs = (normals * 0.03, normals, np.zeros(3), 1)
        standard = np.stack(list(load_candidates(*inputs)))
        same = np.stack(list(load_candidates(*inputs, weight_n=0.12 * 9.81)))
        heavy = np.stack(list(load_candidates(*inputs, weight_n=0.24 * 9.81)))
        np.testing.assert_array_equal(standard, same)
        np.testing.assert_allclose(heavy[0], 2 * standard[0])
        np.testing.assert_array_equal(standard[1:], heavy[1:])
        with self.assertRaises(ValueError):
            list(load_candidates(*inputs, weight_n=0))

    def test_separate_output_for_fixed_and_measured_mass(self):
        base = ["frozen", "--no-settle", "--hybrid"]
        self.assertNotEqual(arguments(base).output, arguments([*base, "--hrdex-mass"]).output)
