"""CPU-only hand replay from a synthetic, two-piece cube recording."""

import os
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import test_gpu_mesh_sites as fixtures

from experiments.contact_ik import replay
from video_grasps.compare.full import checkpoint
from video_grasps.compare.inputs import HANDS
from video_grasps.compare.prepare import MODELS, ROOT
from video_grasps.files import digest, save_npz
from video_grasps.gpu_lift import frozen_hand, mesh_sites, pilot


def synthetic_source(box, n=2):
    """Write a CPU cube trace in the same one-world array layout used by I."""
    source = box.work / "I"
    batch = source / "batch_test"
    box.pairs = [(box.name, n)]
    box.prepare_box()
    ((name, _, case, _),) = mesh_sites.iter_mesh(
        box.root, batch, [box.name], pending=box.pairs, masses=box.masses, preload_n=1.0
    )
    out = box.work / "cpu"
    trial = pilot.run_cpu(case, 0, out, normal_damping="lift")
    if not trial["success"]:
        raise ValueError("Expected the synthetic DOT lift to succeed")
    trial["command_n"] = case.loads[0].tolist()
    path = batch / "traces" / name / f"{n}f"
    gpu = path / "dot/gpu"
    with np.load(out / "episode.npz", allow_pickle=False) as z:
        save_npz(
            gpu / "batch.npz",
            {
                "pose": case.pose,
                "loads": case.loads,
                "centers": case.demo.world(case.targets["aligned_centers_object_m"]),
                "time_s": z["time_s"],
                "phases": z["phase"],
                "position": z["object_position_world_m"][None],
                "rotation": z["object_rotation_world"][None],
                "goals": z["probe_goal_world_m"][None],
                "forces": z["contact_force_on_object_world_n"][None],
                "torque": z["contact_moment_on_object_world_nm"][None],
                "lift": [1],
            },
        )
    checkpoint(
        gpu / "summary.json",
        {
            "targets_sha256": digest(case.folder / "targets.npz"),
            "physical_object_sha256": case.fingerprint,
            "weight_n": case.report["weight_n"],
            "object_mass_kg": case.report["object_mass_kg"],
            "timestep_s": 0.002,
            "normal_damping": "lift",
            "trials": [trial],
        },
    )
    original = frozen_hand.prepare_replay(
        case, batch / "_references_test", backend="gpu", selected=0, trial_dir=gpu, report=trial
    )
    hand = pilot.run_hand(original, path / "hand/cpu")
    row = {
        "arm": "I",
        "case": name,
        "fingers": n,
        "normal_damping": "lift",
        "trials": 1,
        "gpu_selected": 0,
        "dot_gpu": True,
        "reference_backend": "gpu",
        "hand_reference": "dot_success",
        "hand_status": "evaluated",
        "hand_cpu": hand["physical_success"],
        "reference_path": str(original.folder.relative_to(source)),
        "traces": str(path.relative_to(source)),
        "physical_sha256": case.fingerprint,
        "normal_loads_n": case.loads[0].tolist(),
        **{
            k: case.report[k]
            for k in ("weight_n", "object_mass_kg", "parts_sha256", "pose_sha256", "position_result_sha256")
        },
    }
    return source, row


class TestContactIKReplay(unittest.TestCase):
    def test_rejects_mismatched_recording(self):
        row = {
            "case": "cube/0",
            "fingers": 3,
            "traces": "batch_a/traces/cube/0/3f",
            "reference_path": "batch_b/_references_1/cube/0/3f",
        }
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            replay.source_paths(ROOT, row)

    @unittest.skipUnless((ROOT / "runs/attention_full/models/wrench_0.pt").is_file(), "Needs frozen KP")
    @unittest.skipUnless((MODELS / HANDS[2]).is_dir(), "Needs native gripper model")
    @patch.dict(os.environ, CGR_MODEL_DIR=str(MODELS))
    def test_frozen_hand_and_corrupt_force_trace(self):
        box = fixtures.TestMeshSites()
        box.setUp()
        self.addCleanup(box.doCleanups)
        src, row = synthetic_source(box)
        work = box.work / "J"
        work.mkdir()
        paths = replay.input_paths(src, row)
        hashes = {k: digest(p) for k, p in paths.items()}
        self.assertEqual(replay.source_paths(src, row), (paths["fit"], paths["native"]))
        self.assertIn("linkage", paths)

        def new_fit(model, demo, binding, targets, initial):
            self.assertEqual(binding.hand.name, HANDS[2])
            self.assertEqual(model.body("object").mass[0], 0.24)
            # Change only the provenance for this test, so the physical trajectory
            # must match I exactly when running the original impedance controller.
            return replace(initial, error=initial.error + 1e-7)

        with patch("experiments.contact_ik.solver.solve", side_effect=new_fit) as mocked:
            report, fit, native = replay.replay(src, row, work)
            mocked.assert_called_once()
        self.assertEqual(report["physical_success"], row["hand_cpu"])
        self.assertNotEqual(digest(fit), hashes["fit"])
        self.assertEqual({k: digest(p) for k, p in paths.items()}, hashes)
        for a, b, fields in (
            (paths["native"], native, ["qpos", "phase", "target_world_n", "hand_force_world_n"]),
            (
                paths["episode"],
                fit.parent / "dot/episode.npz",
                [
                    "time_s",
                    "probe_goal_world_m",
                    "point_object",
                    "normal_object",
                    "contact_force_on_object_world_n",
                    "contact_moment_on_object_world_nm",
                ],
            ),
        ):
            with np.load(a, allow_pickle=False) as old, np.load(b, allow_pickle=False) as new:
                for field in fields:
                    np.testing.assert_array_equal(old[field], new[field])

        with np.load(paths["gpu_batch"], allow_pickle=False) as z:
            changed = dict(z)
        changed["forces"][0, -1, 0, 2] += 1.0
        np.savez_compressed(paths["gpu_batch"], **changed)
        with self.assertRaisesRegex(ValueError, "I force"):
            replay._verify(paths, row)
