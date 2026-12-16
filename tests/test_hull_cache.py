"""Standalone monitor and cache warming, with synthetic inputs only."""

import fcntl
import io
import os
import unittest
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import trimesh

import hull_cache as helper


class HullCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / "cache"
        self.cfg = {
            "batch": str(self.root),
            "cache": str(self.cache),
            "jobs": [],
            "methods": {"A": [], "D": ["mesh", "mesh", "fine"]},
            "decomposition": {"fine": {"threshold": 0.01, "seed": 0}},
        }
        for idx, name in enumerate(("box", "block", "box")):
            case = f"{name}/{idx}"
            src = f"{case}/hand/run"
            self.cfg["jobs"].append(
                {"item": {"object": name, "case": case, "source": src}, "hands": [2, 3]}
            )
            path = self.root / src / "hand"
            path.mkdir(parents=True)
            box = trimesh.creation.box([1 if name == "box" else 2, 1, 1])
            np.savez(
                path / "geometry.npz",
                object_vertices=box.vertices,
                object_faces=box.faces,
            )

    def test_partial_progress_and_read_only_plan(self):
        for arm, case in (("A", "box/0"), ("D", "box/0"), ("A", "block/1")):
            for hand in (2, 3):
                path = self.root / arm / case / f"{hand}f"
                path.mkdir(parents=True)
                (path / "result.json").touch()
        with redirect_stdout(io.StringIO()) as output:
            helper.progress(self.root, self.cfg)
            tasks = helper.plan(self.cfg)
        self.assertIn("4/12  Saved 6/12", output.getvalue())
        self.assertEqual([task[0] for task in tasks], ["block", "box"])
        self.assertFalse(self.cache.exists())

    def test_busy_stale_and_ready(self):
        block, box = helper.plan(self.cfg)
        self.cache.mkdir()
        box[2].touch()
        with block[2].with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.assertEqual(helper.plan(self.cfg), [])
            self.assertEqual(helper.prepare(block), "skip block")
        self.assertEqual(helper.plan(self.cfg), [block])

    def test_spawn_and_reuse_canonical_archive(self):
        block, _ = helper.plan(self.cfg)
        with (
            patch.dict(
                os.environ,
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                MUJOCO_GL="egl",
                CGR_MODEL_DIR=str(helper.ROOT / "models"),
            ),
            ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool,
        ):
            self.assertIn("ready block", pool.submit(helper.prepare, block).result())
        self.assertTrue(block[2].is_file())
        self.assertEqual(helper.prepare(block), "skip block")
        self.assertFalse((self.root / "D").exists())

    def test_triangle_is_recorded_only_in_versioned_cache(self):
        block, _ = helper.plan(self.cfg)
        _, source, standard, options = block
        vertices, faces = helper.mesh(source)
        raw = [(vertices[:3], [[0, 1, 2]]), (vertices, faces)]
        with patch("coacd.run_coacd", return_value=raw) as coacd:
            self.assertIn("1 parts", helper.prepare(block))
            self.assertEqual(helper.prepare(block), "skip block")
            parts, output, indices = helper.solids.decompose(
                vertices, faces, self.cache, options
            )
            coacd.assert_called_once()
            self.assertEqual(coacd.call_args.kwargs, options)
        self.assertEqual(indices, [0])
        self.assertEqual(len(parts), 1)
        self.assertFalse(standard.exists())
        self.assertEqual(output, helper.solids.filtered(standard))
        with np.load(output, allow_pickle=False) as data:
            self.assertEqual(int(data["raw_count"]), 2)
            np.testing.assert_array_equal(data["fragment_0"], vertices[:3])
        self.assertTrue(trimesh.Trimesh(*parts[0]).is_volume)

    def test_no_empty_or_corrupt_colliders(self):
        block, _ = helper.plan(self.cfg)
        _, source, target, _ = block
        vertices, _ = helper.mesh(source)
        for invalid in (
            [],
            [(vertices[:3], [])],
            [(vertices, []), (np.full((3, 3), np.nan), [])],
        ):
            with (
                patch("coacd.run_coacd", return_value=invalid),
                self.assertRaises(ValueError),
            ):
                helper.prepare(block)
            self.assertEqual(helper.state(target), "missing")

    def test_existing_solid_archives_are_unchanged(self):
        from video_grasps.compare.decomposition import decompose

        block, _ = helper.plan(self.cfg)
        _, source, target, options = block
        args = (*helper.mesh(source), self.cache, options)
        ref, original = decompose(*args)
        self.assertEqual(original, target)
        before = target.read_bytes()
        with patch("coacd.run_coacd", side_effect=AssertionError):
            parts, output, dropped = helper.solids.decompose(*args)
        self.assertEqual((output, dropped), (target, []))
        self.assertEqual(before, target.read_bytes())
        for (v, f), (v0, f0) in zip(parts, ref, strict=True):
            np.testing.assert_array_equal(v, v0)
            np.testing.assert_array_equal(f, f0)
