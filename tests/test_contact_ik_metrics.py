"""Synthetic archived-fit and hand traces for the isolated I/J comparison."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.contact_ik.metrics import measure


class ContactIKMetricsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.fit = Path(tmp.name) / "fit.npz"
        self.native = Path(tmp.name) / "native.npz"
        phase = np.repeat(["settle", "approach", "squeeze", "lift", "hold"], [151, 300, 225, 500, 425])
        size = len(phase)
        self.start = int(np.flatnonzero(phase == "lift")[0])
        self.z = {
            "reference": "dot_success",
            "time_s": np.arange(size) * 0.002,
            "phase": phase,
            "finger_names": ["index", "middle", "thumb"],
            "tip_load_n": np.zeros((size, 3)),
            "table_n": (phase == "settle").astype(float) * 2,
            "hand_table_n": np.zeros(size),
            "hand_force_world_n": np.zeros((size, 3)),
            "target_world_n": np.zeros((size, 3, 3)),
            "hand_moment_world_nm": np.zeros((size, 3)),
            "target_moment_world_nm": np.zeros((size, 3)),
            "rise_m": np.zeros(size),
            "clearance_m": np.zeros(size),
            "physical_hold_valid": phase == "hold",
        }
        self.z["hand_force_world_n"][phase == "hold", 2] = 1
        self.z["rise_m"][phase == "hold"] = 0.10
        self.z["clearance_m"][phase == "hold"] = 0.08
        np.savez(self.fit, error=[0.001, 0.002, 0.006], gap=[-0.004, 0.001, 0.002])

    def read(self):
        np.savez(self.native, **self.z)
        return measure(self.fit, self.native, 2.0)

    def test_contact_coverage_is_independent_of_success(self):
        self.z["tip_load_n"][self.start - 1] = [0.05, 0, 0.1]
        r = self.read()
        json.dumps(r, allow_nan=False)
        self.assertEqual((r["fit_max_mm"], r["fit_mean_mm"]), (6, 3))
        self.assertEqual((r["gap_abs_mm"], r["gap_mm"], r["penetration_mm"]), (4, 2, 4))
        self.assertEqual(r["pre_count"], 2)
        self.assertTrue(r["pre_pair"] and r["missing_pre"] and r["success"])
        self.assertEqual(r["peak_cm"], 8)
        self.assertTrue(r["reach_3"] and r["reach_5"] and r["reach_8"])
        self.z["tip_load_n"][self.start - 1] = [0.07, 0.1, 0]
        self.z["tip_load_n"][self.start - 2] = [0, 0, 0.05]
        r = self.read()
        self.assertFalse(r["missing_pre"])
        self.assertFalse(r["pre_pair"])

    def test_pair_requires_both_jaws_for_two_fingers(self):
        np.savez(self.fit, error=[0, 0], gap=[0.001, 0.003])
        self.z["finger_names"] = ["right", "left"]
        self.z["tip_load_n"] = self.z["tip_load_n"][:, :2]
        self.z["target_world_n"] = self.z["target_world_n"][:, :2]
        self.z["tip_load_n"][self.start - 1] = [0.0499, 0.05]
        self.z["tip_load_n"][self.start] = [0.1, 0.1]
        r = self.read()
        self.assertFalse(r["pre_pair"])
        self.assertTrue(r["missing_pre"])
        self.assertEqual(r["penetration_mm"], 0)
        self.z["tip_load_n"][self.start - 1, 0] = 0.05
        self.assertTrue(self.read()["pre_pair"])

    def test_early_force_window_and_vector_errors(self):
        window = slice(self.start + 50, self.start + 100)
        self.z["table_n"][window] = 3
        self.z["hand_force_world_n"][window, 2] = -1
        self.z["target_world_n"][window, :, 2] = [1, 1, 1]
        self.z["hand_force_world_n"][window, 0] = 3
        self.z["target_moment_world_nm"][window, 1] = 0.2
        r = self.read()
        self.assertEqual((r["up_ratio"], r["target_ratio"], r["table_ratio"]), (-0.5, 1.5, 1.5))
        self.assertTrue(r["weak_up"])
        self.assertAlmostEqual(r["force_rmse_n"], 5 * np.sqrt(50 / 500))
        self.assertAlmostEqual(r["moment_rmse_nm"], 0.2 * np.sqrt(50 / 500))
        self.z["hand_force_world_n"][window, 2] = 1
        self.assertFalse(self.read()["weak_up"])

    def test_final_contiguous_hold_and_initial_support(self):
        self.z["hand_table_n"][-202] = 0.05
        self.z["physical_hold_valid"][-202] = False
        r = self.read()
        self.assertEqual(r["final_hold_s"], 0.4)
        self.assertTrue(r["success"])
        self.z["table_n"][:] = 0
        self.assertFalse(self.read()["success"])
        self.z["table_n"][0] = 2
        self.z["rise_m"][-201] = 0.079
        self.z["physical_hold_valid"][-201] = False
        r = self.read()
        self.assertFalse(r["success"])
        self.assertTrue(r["reach_8"])

    def test_reject_drift_and_non_measured_inputs(self):
        for field, invalid in (
            ("reference", "command_only_diagnostic"),
            ("time_s", self.z["time_s"] + 0.002),
            ("phase", np.roll(self.z["phase"], 1)),
            ("finger_names", ["thumb", "index", "middle"]),
            ("physical_hold_valid", ~self.z["physical_hold_valid"]),
            ("target_world_n", self.z["target_world_n"][:, :2]),
            ("hand_moment_world_nm", np.full_like(self.z["hand_moment_world_nm"], np.nan)),
        ):
            with self.subTest(field=field):
                old = self.z[field]
                self.z[field] = invalid
                with self.assertRaises(ValueError):
                    self.read()
                self.z[field] = old
        del self.z["table_n"]
        with self.assertRaisesRegex(ValueError, "table_n"):
            self.read()
