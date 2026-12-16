"""Synthetic geometry and checkpoint coverage. Never use recorded HRDexDB input arrays."""

import csv
import shutil
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import test_compare_surface as fixtures
import trimesh
from scipy.spatial import ConvexHull

from video_grasps.compare import recovery
from video_grasps.compare.full import checkpoint, read
from video_grasps.compare.prepare import ALLEGRO, MODELS, ROOT
from video_grasps.dot_stage1 import generate
from video_grasps.files import digest
from video_grasps.hull_abcd import ARMS, geometry, selection, worker
from video_grasps.hull_abcd.__main__ import (
    CONTINUATION,
    SOLID_REVISION,
    arguments,
    resume_revision,
    roster,
)
from video_grasps.hull_abcd.report import aggregate, publish
from video_grasps.stage03_surface_targets.dot_sets import Support


class GeometryTests(unittest.TestCase):
    def test_wall_inner_and_outer_normals(self):
        # A pair of thin walls. Their inner surfaces disappear under a single hull.
        walls = []
        for x in [-0.025, 0.025]:
            walls.append(
                trimesh.creation.box(extents=(0.002, 0.06, 0.08)).apply_translation(
                    [x, 0, 0]
                )
            )
        mesh = trimesh.util.concatenate(walls)
        v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
        hull = ConvexHull(v)
        demo = SimpleNamespace(
            vertices=v, faces=f, hull_ids=hull.vertices, hull_planes=hull.equations
        )
        centroids = v[f].mean(1)
        face_ids = [int(np.argmin(abs(centroids[:, 0] - x))) for x in [-0.026, -0.024]]
        obs = {
            "frames": np.array([0, 0]),
            "roles": np.array([0, 1]),
            "count": 1,
            "point": centroids[face_ids],
            "normal": geometry.face_normals(v, f)[face_ids],
        }
        obs["hull"] = obs["point"].copy()
        obs["hull"][:, 0] = -0.026
        for source, expected in (("mesh", 1), ("hull", 0), ("parts", 1)):
            stats = geometry.direction_counts(
                demo,
                obs,
                source,
                [(np.asarray(w.vertices), np.asarray(w.faces)) for w in walls],
            )
            self.assertEqual(geometry.opposition(stats, [1, 0]), (1, expected))
        sites = {
            "tri": np.r_[np.zeros(len(hull.vertices), int), face_ids],
            "is_face": np.arange(len(hull.vertices) + 2) >= len(hull.vertices),
        }
        np.testing.assert_allclose(
            geometry.material_normals(demo, sites)[-2:, 0], [-1, 1]
        )

    def test_force_direction_and_moment_are_distinct(self):
        support = Support(np.zeros(3), np.array([0.0, 0.0, 1.0]), 0.1, 0.8, 0.05, 5.0)
        p = np.array([[-0.03, 0.0, 0.0], [0.03, 0.0, 0.0]])
        normals = np.array([[-1.0, 0, 0], [1.0, 0, 0]])
        feasible = geometry.direction_feasibility
        self.assertEqual(feasible(p, normals, support), (True, True))
        self.assertEqual(
            feasible(p + np.array([0.0, 0.03, 0.0]), normals, support), (True, False)
        )
        self.assertEqual(
            feasible(p, np.repeat(normals[:1], 2, axis=0), support), (False, False)
        )

    def test_empty_observations_are_not_opposition_or_a_gate(self):
        blank = geometry.direction_counts(
            None, {"frames": [], "count": 2}, "mesh", None
        )
        self.assertEqual(geometry.opposition(blank, [0, 1]), (0, 0))

    def test_missing_evidence_does_not_call_kp(self):
        demo = SimpleNamespace(clouds=[([], []), ([], [])], variant_info={})
        with patch.object(recovery, "rank", side_effect=AssertionError):
            targets, info = selection.select(
                demo,
                fixtures.binding(2),
                {"reason": np.array(["ok"])},
                None,
                "mesh",
                {},
                {},
            )
        self.assertIsNone(targets)
        self.assertEqual(info["status"], "missing_evidence")
        self.assertEqual(selection.measure(targets, info, None)["placed"], False)

    def test_cohort_is_a_pair_manifest(self):
        with (ROOT / "benchmarks/dot_stage1_v1/summary.csv").open() as f:
            keys = sorted({r["case"] for r in csv.DictReader(f)})
        jobs = [{"item": {"case": c}, "hands": [2, 3, 4, 5]} for c in keys]
        selected = roster(jobs, arguments([]))
        self.assertEqual(len(selected), 97)
        self.assertEqual(sum(len(j["hands"]) for j in selected), 207)
        self.assertEqual(
            roster(jobs, arguments(["--cases", "attached_container/0"]))[0]["hands"],
            [4, 5],
        )
        self.assertEqual(roster(jobs, arguments(["--scope", "all"])), jobs)
        with self.assertRaises(ValueError):
            roster(jobs, arguments(["--fingers", "2"]))


@unittest.skipUnless((MODELS / ALLEGRO).is_dir(), "Needs native hand models")
class PipelineTests(unittest.TestCase):
    def setUp(self):
        t = fixtures.SurfaceTests()
        t.setUp()
        self.addCleanup(t.doCleanups)
        box = t.box(0.06)
        self.initial = box.pose_path
        self.root = t.root / "abcd"
        self.job = {"item": t.it, "hands": [2, 3, 4, 5]}
        self.cfg = dict(
            t.config,
            jobs=[self.job],
            methods={k: list(v) for k, v in ARMS.items()},
            scope="synthetic",
            cache=str(t.root / "cache"),
            decomposition={
                "standard": {"threshold": 0.05, "max_convex_hull": 32, "seed": 0},
                "fine": {
                    "threshold": 0.01,
                    "max_convex_hull": 128,
                    "seed": 0,
                    "preprocess_resolution": 100,
                    "resolution": 4000,
                },
            },
        )
        self.parts = [(np.asarray(t.mesh.vertices), np.asarray(t.mesh.faces))]

    def run_box(self):
        self.root.mkdir(exist_ok=True)
        cfg = self.cfg
        checkpoint(self.root / "config.json", cfg)
        config = dict(cfg, config_sha256=digest(self.root / "config.json"))
        cache = Path(cfg["cache"])
        cache.mkdir(exist_ok=True)

        def parts(v, f, folder, options):
            stored = folder / f"{options['max_convex_hull']}.npz"
            stored.write_bytes(b"test")
            return self.parts, stored

        with (
            patch.object(worker.decomposition, "decompose", side_effect=parts) as split,
            patch.object(
                worker.solids,
                "decompose",
                side_effect=lambda *args: (*parts(*args), []),
            ) as fine,
            patch.object(recovery, "rank", return_value={"winner": 0}),
            patch(
                "video_grasps.compare.refine_sites.optimize", side_effect=AssertionError
            ),
            patch("mujoco.mj_step", side_effect=AssertionError),
            patch(
                "video_grasps.initialization.settling.register",
                side_effect=AssertionError,
            ),
        ):
            rows = worker.group(self.root, config, self.job)
            self.assertEqual(split.call_count, 1)
            self.assertEqual(fine.call_count, 1)
            publish(self.root, cfg, rows)
            return config, rows

    def test_shared_geometry_and_no_refinement(self):
        cfg, rows = self.run_box()
        self.assertEqual(len(rows), 16)
        self.assertTrue(all(r["placed"] for r in rows))
        self.assertEqual(len(read(self.root / "completed.json")["results"]), 16)
        case = self.job["item"]["case"]

        def load(arm, name):
            return read(self.root / arm / case / "3f" / name)

        self.assertEqual(
            load("B", "result.json")["parts_file"],
            load("C", "result.json")["parts_file"],
        )
        self.assertNotEqual(
            load("D", "result.json")["parts_file"],
            load("C", "result.json")["parts_file"],
        )
        for arm in "BCD":
            s = load(arm, "selection.json")
            self.assertEqual(s["anchor"], "material_video")
            self.assertEqual(
                s["prior_points"], load("B", "selection.json")["prior_points"]
            )
            self.assertEqual(s["evidence"]["projection"], "original_mesh")
        with patch.object(generate, "prepare", side_effect=AssertionError):
            self.assertEqual(len(worker.group(self.root, cfg, self.job)), 16)
        with self.assertRaises(ValueError):
            aggregate(cfg, rows[:-1])
        (self.root / "C" / case / "3f" / "targets.npz").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "Changed DOTs"):
            worker.group(self.root, cfg, self.job)

    def test_control_reproduces_initial_points(self):
        self.run_box()
        it = self.job["item"]
        demo = generate.prepare(Path(self.cfg["batch"]), self.root / "inputs", it)
        binding = worker.hand(3)
        placement, _, _ = worker.collider(self.cfg, demo, "hull", 3)
        raw = geometry.samples(demo, self.cfg["samples"])
        checked = geometry.checked_sites(demo, raw, "hull", None, placement)
        with patch.object(recovery, "rank", return_value={"winner": 0}):
            _, ref = generate.select(
                demo,
                binding,
                placement,
                checked,
                dict(self.cfg, radius_m=0.01, passes=2),
                dict(it, fingers=3, missing_roles=[]),
            )
        with np.load(self.root / "A" / it["case"] / "3f/targets.npz") as d:
            np.testing.assert_array_equal(ref["initial_points"], d["point_object"])

    def test_pre_fragment_resume_preserves_completed_arms(self):
        self.root.mkdir()
        pinned = read(SOLID_REVISION)
        for name, expected in pinned["after"].items():
            self.assertEqual(digest(ROOT / "video_grasps" / name), expected)
        old = dict(self.cfg, code=pinned["before"])
        current = dict(self.cfg, code=pinned["after"])
        path = self.root / "config.json"
        checkpoint(path, old)
        predecessor = dict(
            old,
            config_sha256=digest(path),
            methods={a: old["methods"][a] for a in "ABC"},
        )
        case = self.job["item"]["case"]
        with patch.object(recovery, "rank", return_value={"winner": 0}):
            self.assertEqual(len(worker.group(self.root, predecessor, self.job)), 12)
        saved = {p: digest(p) for p in self.root.rglob("result.json")}
        sidecar = self.root / CONTINUATION
        note = resume_revision(self.root, current)
        self.assertFalse(sidecar.exists())
        with self.assertRaises(SystemExit):
            resume_revision(self.root, dict(current, samples=1))
        with self.assertRaises(SystemExit):
            resume_revision(
                self.root, dict(current, code={**current["code"], "other": "bad"})
            )
        checkpoint(sidecar, note)
        shared = dict(
            current, config_sha256=digest(path), solid_resume_sha256=digest(sidecar)
        )
        raw = [*self.parts, (self.parts[0][0][:3], [[0, 1, 2]])]
        with (
            patch("coacd.run_coacd", return_value=raw) as split,
            patch.object(recovery, "rank", return_value={"winner": 0}) as rank,
        ):
            rows = worker.group(self.root, shared, self.job)
            self.assertEqual(len(rows), 16)
            split.assert_called_once()
            self.assertEqual(rank.call_count, 4)
            publish(self.root, current, rows)
            self.assertCountEqual(worker.group(self.root, shared, self.job), rows)
            self.assertEqual(rank.call_count, 4)
        self.assertTrue(all(digest(p) == value for p, value in saved.items()))
        self.assertEqual(read(path), old)
        self.assertEqual(resume_revision(self.root, current), note)
        for n in self.job["hands"]:
            folder = self.root / "D" / case / f"{n}f"
            self.assertEqual(read(folder / "selection.json")["fragment_indices"], [1])
            self.assertEqual(
                read(folder / "result.json")["solid_resume_sha256"], digest(sidecar)
            )
        self.assertIn(
            "충돌 형상에서 제외한 조각", (self.root / "report.md").read_text()
        )
        checkpoint(sidecar, {})
        with self.assertRaises(SystemExit):
            resume_revision(self.root, current)

    @unittest.skipUnless(
        (ROOT / "runs/attention_full/models/wrench_0.pt").is_file(), "Needs frozen KP"
    )
    def test_cli_spawn_all_arms_and_resume_on_synthetic_box(self):
        # Borrow only the name, model and fold. The alternate batch contains a synthetic cube.
        batch = Path(self.cfg["batch"])
        it = read(ROOT / "runs/attention_full/config.json")["recordings"][0]
        attempt = batch / it["source"]
        shutil.copytree(self.initial.parent, attempt / attempt.parent.name)
        cmd = [
            "bash",
            "run_compare.sh",
            "hull_abcd",
            "--scope",
            "all",
            "--batch",
            str(batch),
            "--output",
            str(self.root),
            "--workers",
            "2",
            "--cases",
            it["case"],
            "--fingers",
            "3",
        ]
        for extra in [[], ["--resume"]]:
            proc = subprocess.run(
                cmd + extra,
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertEqual(len(read(self.root / "completed.json")["results"]), 4)
        proc = subprocess.run(
            cmd + ["--resume", "--fine-parts", "96"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
            timeout=60,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Resume requires", proc.stderr)
