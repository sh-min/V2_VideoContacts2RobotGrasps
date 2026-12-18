"""Archived metadata checks and synthetic-only Q15 replays."""

import contextlib
import io
import unittest
from collections import Counter
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import test_approach_dots_lift as fixture

from experiments.approach_dots import lift
from experiments.qp_limits import (
    BASE,
    METHOD,
    PLANS,
    Q15,
    SOURCE,
    inputs,
    replay,
    report,
    study,
)
from experiments.qp_limits import __main__ as cli
from video_grasps.compare.full import read
from video_grasps.files import digest, save_npz


class TestDesign(unittest.TestCase):
    def test_filter_and_design(self):
        row = {"arm": "E", "placed": True, "started": True, "reach_8": False, "strict_8": False}
        self.assertTrue(inputs.eligible(row))
        for key, value in (
            ("arm", "F"),
            ("placed", False),
            ("started", False),
            ("reach_8", True),
            ("strict_8", True),
        ):
            self.assertFalse(inputs.eligible({**row, key: value}))
        self.assertEqual(Q15.force_limit_n, 5.0)
        for tag, cap, mu in (("base", 2.5, 0.62), ("cap", 5.0, 0.62), ("mu", 2.5, 1.4), ("both", 5.0, 1.4)):
            self.assertEqual(PLANS[tag], replace(BASE, max_normal_n=cap, friction=mu))
        self.assertNotEqual(cli.arguments([]).output, cli.arguments(["--fingers", "2"]).output)

    @unittest.skipUnless((SOURCE / "completed.json").is_file(), "Requires E manifest")
    def test_only_e_under8(self):
        spec = inputs.plan(cli.arguments([]))
        self.assertEqual(spec["e_total"], 162)
        self.assertEqual(len(spec["jobs"]), 119)
        self.assertEqual(Counter(j["fingers"] for j in spec["jobs"]), {2: 72, 3: 19, 4: 17, 5: 11})
        self.assertTrue(all(j["archived_peak_cm"] < 8 for j in spec["jobs"]))

    def test_measured_forces_exclude_table_and_use_exact_interval(self):
        b = {
            "weight_n": 2.0,
            "phases": np.array([["pre"] * 376 + ["lift"] * 200]),
            "time_s": np.arange(576) * 0.002,
            "initial_loads_n": np.ones((1, 2)),
            "forces": np.zeros((1, 576, 2, 3)),
            "conditions": np.ones((1, 576, 3)) * 7,
            "motor_world_n": np.zeros((1, 576, 2, 3)),
            "normal": np.ones((1, 576, 2)),
        }
        b["forces"][0, 425:476, :, 2] = 0.5
        b["forces"][0, [424, 476], :, 2] = 5
        b["motor_world_n"][0, 475, 0, 0] = 5
        q = {
            "normal_commands_n": [1.0, 1.0],
            "friction": 0.62,
            "cap_n": 2.5,
            "required_up_n": 2.1,
            "planned_up_n": 1.8,
            "normal_total_n": 2.0,
            "normal_at_cap": 0,
            "max_planned_resultant_n": 2.0,
        }
        m = replay._forces(b, 0, q, True)
        self.assertEqual(m["actual_up_ratio"], 0.5)
        self.assertEqual(m["table_n"], 7.0)
        self.assertAlmostEqual(m["saturation_fraction"], 1 / 51)
        self.assertIsNone(replay._forces(b, 0, q, False)["actual_up_ratio"])
        jobs = [
            {"case": f"box/{i}", "fingers": 2, "archived_peak_cm": 0.0, "archived_up_ratio": 0.8}
            for i in range(2)
        ]
        rows = report.make_rows({"jobs": jobs}, {"box/0/2f": None})
        self.assertEqual(Counter(r["state"] for r in rows), {"error": 4, "pending": 4})
        self.assertTrue(all("strict_8" not in r for r in rows))


@unittest.skipUnless(find_spec("mujoco_warp") and find_spec("warp"), "Requires CUDA overlay")
class TestFourWorlds(unittest.TestCase):
    def test_replay_and_resume(self):
        import warp as wp

        from experiments.qp_limits.gpu import rollout

        wp.config.quiet = True
        if not wp.is_cuda_available():
            self.skipTest("Requires CUDA")
        with TemporaryDirectory() as tmp, wp.ScopedDevice("cuda:0"):
            root = Path(tmp)
            scene, state = lift.settled_scene(fixture.falling_box(root))
            targets = fixture.side_targets(scene)
            reference, _, qp = lift.run(scene, targets, state)
            # Exercise independent servo targets, including actuator saturation.
            commands = np.array([reference["initial_loads_n"][0], [0.15, 0.15], [2.5, 2.5], [5.0, 5.0]])
            batch = rollout(
                lift._verified_case(scene, targets), commands, (state["free_state"], state["free_warmstart"])
            )
            self.assertEqual(batch["lift"].shape, (4,))
            np.testing.assert_allclose(batch["bottom"][0], reference["bottom"][0], rtol=0, atol=1e-4)
            self.assertLess(batch["bottom"][1].max(), 0.08)
            self.assertGreater(batch["bottom"][3].max(), 0.08)
            self.assertLessEqual(np.linalg.norm(batch["motor_world_n"], axis=-1).max(), 5.00001)
            self.assertEqual(float(batch["dot_object_mu"]), 1.4)

            files = {
                "xml": scene.xml,
                "targets": root / "after.npz",
                "geometry": root / "geometry.npz",
                "reference": root / "ref.npz",
            }
            save_npz(files["targets"], targets)
            save_npz(files["geometry"], {"object_vertices": scene.demo.vertices})
            save_npz(files["reference"], reference)
            job = {
                "case": "box/0",
                "fingers": 2,
                "physical": scene.audit["physical_object_sha256"],
                "mass_kg": 0.12,
                "archived_peak_cm": 0.0,
                "archived_up_ratio": float(
                    np.asarray(qp["predicted_forces_world_n"])[:, 2].sum() / reference["weight_n"]
                ),
                "files": {k: [str(v), digest(v)] for k, v in files.items()},
            }
            case, ref = inputs.load(job)
            with self.assertRaisesRegex(ValueError, "archived E loads"):
                replay.allocate(case, 0.12, dict(ref, initial_loads_n=np.array([[0.1, 0.1]])))
            spec = {
                "method": METHOD,
                "jobs": [dict(job, case=f"box/{i}") for i in range(3)],
                "e_total": 3,
                "available": 3,
            }
            dest = root / "results"
            args = ["--output", str(dest), "--workers", "3"]
            with (
                patch.object(inputs, "plan", side_effect=lambda _: dict(spec)),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                cli.main(args)
                self.assertEqual(read(dest / "completed.json")["pairs"], 12)
                old = read(dest / "completed.json")["comparison"]
                cli.main([*args, "--status"])
                cli.main([*args, "--resume"])
                self.assertEqual(read(dest / "completed.json")["comparison"], old)
            sha = digest(dest / "config.json")
            rows = study.cached(dest, job, sha)
            self.assertTrue(rows["base"]["strict_8"])
            self.assertEqual(rows["base"]["max_command_change_n"], 0)
            self.assertGreater(rows["mu"]["max_command_change_n"], 0)
            with np.load(dest / "pairs/box/0/2f/batch.npz") as b:
                np.testing.assert_array_equal(b["point_object"], targets["point_object"])
                np.testing.assert_array_equal(b["free_state"], state["free_state"])
                np.testing.assert_array_equal(b["initial_loads_n"][0], reference["initial_loads_n"][0])
            (dest / "pairs/box/0/2f/qp.json").write_text("changed")
            with self.assertRaisesRegex(ValueError, "Changed"):
                study.cached(dest, job, sha)
