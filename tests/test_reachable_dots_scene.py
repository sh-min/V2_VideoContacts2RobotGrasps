"""Synthetic archive-only tests. No real recordings, IK, or lift rollouts."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import test_compare_surface as fixtures
import trimesh

from experiments.dot_reachability.models import CALIBRATION
from experiments.reachable_dots import scene
from video_grasps.compare import decomposition
from video_grasps.compare.fit import make_scene
from video_grasps.compare.full import checkpoint
from video_grasps.compare.torque import get_hand
from video_grasps.dot_stage1 import generate
from video_grasps.files import digest
from video_grasps.gpu_lift import mesh_sites
from video_grasps.hull_abcd import solids
from video_grasps.initialization import settling


@unittest.skipUnless((CALIBRATION / "native_linkage_table.npz").is_file(), "Requires native hand assets")
class TestReachableScene(unittest.TestCase):
    def setUp(self):
        t = fixtures.SurfaceTests()
        t.setUp()
        self.addCleanup(t.doCleanups)
        t.box(0.06)
        self.source = t.root
        sites = self.source / "sites"
        self.name = t.it["case"]
        self.n = 2
        key = Path(self.name) / "2f"
        (sites / "inputs" / self.name).mkdir(parents=True)
        demo = generate.prepare(Path(t.config["batch"]), sites / "inputs", t.it)
        self.cfg = {
            "jobs": [{"item": t.it, "hands": [self.n], "stage1_source_sha256": demo.source_sha256}],
            "methods": {"D": ["mesh", "mesh", "fine"]},
            "samples": 256,
            "linkage_sha256": digest(CALIBRATION / "native_linkage_table.npz"),
        }
        checkpoint(sites / "config.json", self.cfg)

        # The collision body extends 1.5 mm below the material mesh. Loading the
        # shifted pose before initializing Demo would reject this valid scene.
        parts = []
        for x, extra in ((-0.015, 0.0), (0.015, 0.0015)):
            box = trimesh.creation.box(extents=(0.03, 0.06, 0.06 + extra))
            box.apply_translation([x, 0, -extra / 2])
            parts.append((box.vertices, box.faces))
        archive = sites / "parts.npz"
        np.savez(archive, **solids.pack(parts))
        self.prepared = self.source / "I/batch_fixture/_prepared" / key
        self.prepared.parent.mkdir(parents=True)
        binding = get_hand(self.n, CALIBRATION)
        xml, initial = make_scene(demo, binding, self.prepared)
        model = decomposition.compound_scene(xml, initial, scene.read_solids(archive)[0])
        measured = mesh_sites._measured_scene(xml, model, 0.24)
        cfg_sha = digest(sites / "config.json")
        saved = {
            "config_sha256": cfg_sha,
            "archive": str(archive),
            "parts_sha256": digest(archive),
            "source_sha256": demo.source_sha256,
            "row": {"parts": len(parts), "hand": binding.hand.name},
        }
        result = sites / "pairs" / key / "result.json"
        result.parent.mkdir(parents=True)
        checkpoint(result, saved)
        checkpoint(sites / "completed.json", {"config": cfg_sha, "pairs": {str(key): digest(result)}})
        mesh_sites._at_table(self.prepared.parent, demo, measured, saved, settling.fingerprint(model))

        # Deliberately omit all previous targets, reference trajectories and lift outcomes.
        self.pair = self.source / "I/pairs" / key.with_suffix(".json")
        self.pair.parent.mkdir(parents=True)
        row = dict(
            demo.support,
            arm="I",
            case=self.name,
            fingers=self.n,
            position_result_sha256=digest(result),
            physical_sha256=settling.fingerprint(measured),
            traces=f"batch_fixture/traces/{key}",
        )
        checkpoint(self.pair, row)

    def load(self, kg=0.24):
        with patch.object(scene.mass, "load_masses", return_value={"box": kg}):
            return scene.load_scene(self.source, self.name, self.n, self.cfg)

    def test_measured_frame_and_video_inputs(self):
        before = {p: digest(p) for p in self.source.rglob("*") if p.is_file()}
        result = self.load()
        self.assertEqual(result.audit["parts"], 2)
        self.assertEqual(result.audit["object_mass_kg"], 0.24)
        self.assertAlmostEqual(result.audit["table_shift_m"], 0.0015, places=7)
        self.assertAlmostEqual(result.demo.center[2], 0.0315, places=7)
        self.assertAlmostEqual(result.demo.origin[2], 0.0315, places=7)
        self.assertAlmostEqual(np.linalg.norm(result.placement.support.weight_up), 0.24 * 9.81)
        self.assertEqual(result.demo.variant_info["contact_source"], "soft_fusion")
        self.assertEqual(result.demo.variant_info["projection"], "original_mesh")
        self.assertTrue(np.any(result.sites["reason"] == "ok"))
        self.assertEqual(result.audit["pose_sha256"], digest(result.demo.pose_path))
        json.dumps(result.audit, allow_nan=False)
        self.assertEqual(before, {p: digest(p) for p in self.source.rglob("*") if p.is_file()})

    def test_reject_mutated_mass_and_pose(self):
        with self.assertRaisesRegex(ValueError, "mass"):
            self.load(0.12)
        pose = self.prepared.parent / "reference_pose.npy"
        bad = np.load(pose)
        bad[0, 3] += 0.001
        np.save(pose, bad)
        with self.assertRaisesRegex(ValueError, "support pose"):
            self.load()
