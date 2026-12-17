"""Synthetic matched rosters for CDEF, including immutable C and interrupted workers."""

import csv
import io
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import test_projected_dots_study as fixture

from experiments.projected_dots import study as projected
from experiments.reachable_dots import study as base
from experiments.workspace_dots import study


def _result(n, arm, delta=0.0):
    result = {"collision": {"object_mass_kg": 0.2}, "status": "outside_hand_bounds", "trials": []}
    if n == 2:
        return result, None
    passed = arm in ("C", "F")
    starts = [
        {"nfev": study.ARMS[arm]["steps"], "passed": passed and i == 0, "projection": {"sqp_status": 9}}
        for i in range(2)
    ]
    result.update(
        fits=2,
        trials=[
            {
                "branch": 0,
                "stage": "initial",
                "atlas_index": 42,
                "points_object_m": [[delta, 0.0, 0.0]] * n,
                "starts": starts,
            }
        ],
    )
    if not passed:
        return dict(result, status="no_verified_pose", closest_failed=["gap"]), None
    pose = {
        "gap_mm": [-0.7] * n,
        "passed": True,
        "max_abs_gap_mm": 0.7,
        "max_pad_mm": 0.9,
        "max_local_gap_mm": 0.8,
        "max_angle_deg": 37.0,
    }
    for name in (
        "controls",
        "wrist",
        "joint_positions",
        "joint_names",
        "pad_point_world_m",
        "object_point_world_m",
        "pad_normal_world",
        "object_normal_world",
    ):
        pose[name] = [0.0]
    result.update(
        status="placed", pose=pose, displacement_mm=[1.0], support={"balanced": True, "residual": 0.0}
    )
    return result, {"reference_pose": [0.0], "finger_names": ["thumb"]}


class TestWorkspaceRunner(unittest.TestCase):
    def setUp(self):
        b = fixture.TestProjectedStudy()
        self.addCleanup(b.doCleanups)
        b.setUp()
        self.reference = b.output
        self.root = b.output.parent / "CDEF"
        self.argv = [*b.argv, "--reference-c", str(self.reference), "--output", str(self.root)]
        c = projected.plan(b.args())
        self.reference.mkdir()
        base.checkpoint(self.reference / "config.json", c)
        sha = base.digest(self.reference / "config.json")
        rows = {}
        for j in c["jobs"]:
            path = base.folder(self.reference, j)
            rows[path] = base.publish(path, j, sha, *_result(j["fingers"], "C"))
        base.finalize(self.reference, c, rows)
        self.calls = []
        self.fail_on = self.mismatch = None

        def generate(scene, prior, config, *, arm, samples):
            self.assertEqual(samples, 4096)
            self.calls.append((scene, arm))
            if self.fail_on == arm:
                raise RuntimeError("synthetic fitting error")
            return _result(scene, arm, delta=0.002 if arm == self.mismatch else 0.0)

        for stub in (
            patch.object(study, "ProcessPoolExecutor", side_effect=lambda **kw: ThreadPoolExecutor(1)),
            patch.object(base, "load_scene", side_effect=lambda source, case, n, cfg: n),
            patch.object(base, "prior_for", return_value=None),
            patch.dict(
                sys.modules, {"experiments.workspace_dots.generate": SimpleNamespace(generate=generate)}
            ),
        ):
            stub.start()
            self.addCleanup(stub.stop)

    def launch(self, *args):
        with redirect_stdout(io.StringIO()) as output:
            study.run(study.arguments([*self.argv, *args]))
        return output.getvalue()

    def test_exact_cohorts_and_verified_copy(self):
        self.assertIn("C reused 2/2 | new arm runs 6", self.launch("--plan"))
        self.assertIn("C reused 2/3 | new arm runs 10", self.launch("--plan", "--cohort", "all"))
        self.assertIn("C reused 0/1", self.launch("--plan", "--cohort", "all", "--fingers", "3"))
        self.assertFalse(self.root.exists())
        with self.assertRaisesRegex(ValueError, "No matching"):
            self.launch("--plan", "--fingers", "3")
        before = {p: base.digest(p) for p in self.reference.rglob("*") if p.is_file()}
        self.launch("--cohort", "all")
        self.assertEqual(len(self.calls), 10)
        self.assertEqual([n for n, a in self.calls if a == "C"], [3])
        for f in ("selection.json", "pose.npz", "after.npz"):
            src, copy = [root / "pairs/box/0/4f" / f for root in (self.reference, self.root / "C")]
            self.assertFalse(src.samefile(copy))
            self.assertEqual(src.read_bytes(), copy.read_bytes())
        self.assertEqual(before, {p: base.digest(p) for p in self.reference.rglob("*") if p.is_file()})
        self.assertIn("C reused 2/3", self.launch("--status"))
        self.launch("--cohort", "all", "--resume", "--workers", "3")
        self.assertEqual(len(self.calls), 10)
        with (self.root / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["C_placed"] for r in rows], ["False", "True", "True"])
        self.assertEqual([rows[1][f"{a}_nfev"] for a in "CDEF"], ["80", "240", "80", "240"])
        with self.assertRaisesRegex(ValueError, "Cannot resume"):
            self.launch("--cohort", "all", "--resume", "--samples", "128")
        (self.root / "comparisons.csv").write_text("changed")
        with self.assertRaisesRegex(ValueError, "Changed or incomplete"):
            self.launch("--status")

    def test_resume_only_missing_arms(self):
        self.fail_on = "E"
        with self.assertRaisesRegex(SystemExit, "Incomplete"):
            self.launch("--fingers", "4")
        log = self.root / "errors/box/0/4f.log"
        self.assertIn("synthetic fitting error", log.read_text())
        self.assertIn("errors 1", self.launch("--status"))
        self.assertFalse((self.root / "completed.json").exists())
        self.fail_on = None
        self.launch("--fingers", "4", "--resume")
        self.assertTrue((self.root / "completed.json").exists())
        self.assertFalse(log.exists())
        self.assertEqual(self.calls, [(4, a) for a in "DEEF"])

    def test_different_initial_shortlist_cannot_be_published(self):
        self.mismatch = "D"
        with self.assertRaisesRegex(SystemExit, "Incomplete"):
            self.launch("--fingers", "4")
        self.assertIn("Initial DOTs", (self.root / "errors/box/0/4f.log").read_text())
        self.assertFalse((self.root / "D/pairs/box/0/4f").exists())
        self.assertFalse((self.root / "completed.json").exists())
        a, _ = _result(4, "D")
        b, _ = _result(4, "E")
        b["trials"][0]["atlas_index"] += 1
        with self.assertRaisesRegex(ValueError, "atlas"):
            study._match(a, b)

    def test_validate_frozen_c_before_filtering(self):
        (self.reference / "pairs/box/0/4f/pose.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed DOT checkpoint"):
            self.launch("--plan", "--fingers", "2")

    def test_changed_frozen_settings(self):
        config = self.reference / "config.json"
        base.checkpoint(config, dict(base.read(config), steps=120))
        with self.assertRaisesRegex(ValueError, "Frozen C differs"):
            self.launch("--plan")

    def test_guard_outputs_and_sample_size(self):
        for flags in (("--output", str(self.reference / "bad")), ("--samples", "63"), ("--workers", "0")):
            with (
                self.subTest(flags=flags),
                patch.object(study.argparse.ArgumentParser, "error", side_effect=SystemExit),
                self.assertRaises(SystemExit),
            ):
                self.launch(*flags)
