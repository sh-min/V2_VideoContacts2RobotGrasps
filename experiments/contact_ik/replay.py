"""Replay the exact I DOT recording with a newly fitted native hand."""

from dataclasses import dataclass, replace
from pathlib import Path
from shutil import copyfile
from xml.etree import ElementTree

import mujoco
import numpy as np

from video_grasps.compare.fit import Fit
from video_grasps.compare.full import checkpoint, read
from video_grasps.compare.torque import get_hand
from video_grasps.files import digest, save_npz
from video_grasps.gpu_lift.frozen_hand import _gpu_reference
from video_grasps.gpu_lift.pilot import PilotCase, run_hand
from video_grasps.initialization.settling import fingerprint


@dataclass(frozen=True)
class _Geometry:
    """Minimal recording geometry, before MuJoCo recenters mesh assets."""

    folder: Path
    pose: np.ndarray
    vertices: np.ndarray

    @property
    def rotation(self):
        return self.pose[:3, :3]

    def world(self, points):
        return points @ self.rotation.T + self.pose[:3, 3]


def _folders(source, row):
    source = Path(source).resolve()
    name, n = Path(row["case"]), row["fingers"]
    trace, ref = Path(row["traces"]), Path(row["reference_path"])
    if (
        name.is_absolute()
        or len(name.parts) != 2
        or ".." in name.parts
        or n not in range(2, 6)
        or not trace.parts
        or not trace.parts[0].startswith("batch_")
        or len(ref.parts) != 5
        or not ref.parts[1].startswith("_references_")
    ):
        raise ValueError("Invalid I hand archive path")
    batch = Path(trace.parts[0])
    key = name / f"{n}f"
    if trace != batch / "traces" / key or ref != batch / ref.parts[1] / key:
        raise ValueError("Mismatched I hand recording and GPU trace")
    return source / ref, source / trace, source / batch / "_prepared" / key


def source_paths(source, row):
    """Paths for paired I diagnostics. The original hand controls are never edited."""
    ref, trace, _ = _folders(source, row)
    native = trace / "hand/cpu" / row["case"] / f"{row['fingers']}f/x8/alpha_0.25/native.npz"
    return ref / "fit.npz", native


def input_paths(source, row):
    """All I per-trial files read by the hand-only runner and its baselines."""
    ref, trace, prepared = _folders(source, row)
    fit, native = source_paths(source, row)
    paths = {
        "fit": fit,
        "native": native,
        "metrics": native.with_name("metrics.json"),
        "scene": ref / "scene.xml",
        "targets": ref / "targets.npz",
        "episode": ref / "dot/episode.npz",
        "summary": ref / "dot/summary.json",
        "selection": prepared / "selection.json",
        "prepared": prepared / "targets.npz",
        "gpu_batch": trace / "dot/gpu/batch.npz",
        "gpu_summary": trace / "dot/gpu/summary.json",
    }
    if row["fingers"] == 2:
        paths["linkage"] = ref.parents[2] / "native_linkage_table.npz"
    return paths


def _load(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def _verify(paths, row):
    """Check fitted targets and playback arrays against I's single measured GPU trial."""
    name, n = row["case"], row["fingers"]
    if (
        row["arm"] != "I"
        or row["dot_gpu"] is not True
        or row["gpu_selected"] != 0
        or row["trials"] != 1
        or row["normal_damping"] != "lift"
        or row["hand_status"] != "evaluated"
        or row["hand_reference"] != "dot_success"
        or row["reference_backend"] != "gpu"
    ):
        raise ValueError("Expected a successful I GPU DOT trial with hand evaluation")

    summary = read(paths["summary"])
    metrics = read(paths["metrics"])
    selection = read(paths["selection"])
    gpu = read(paths["gpu_summary"])
    if (
        metrics["dot_sha256"] != digest(paths["episode"])
        or (metrics["case"], metrics["fingers"], metrics["physical_success"]) != (name, n, row["hand_cpu"])
        or (metrics["alpha"], metrics["substeps"]) != (0.25, 8)
        or summary["scene_sha256"] != digest(paths["scene"])
        or summary["targets_sha256"] != digest(paths["targets"])
        or summary["reference_targets_sha256"] != digest(paths["prepared"])
        or summary["reference_backend"] != "gpu"
        or summary["reference_trial"] != 0
        or summary["reference"] != "dot_success"
        or summary["success"] is not True
        or summary["controller"]["normal_damping"] != "lift"
        or summary["controller"]["mesh_normal_force_targets_n"] != row["normal_loads_n"]
        or summary["force_qp"] != selection["force_qp"]
        or selection["force_qp"]["arm"] != "I"
        or summary["position_result_sha256"] != row["position_result_sha256"]
        or selection["position_result_sha256"] != row["position_result_sha256"]
        or selection["parts_sha256"] != row["parts_sha256"]
        or selection["pose_sha256"] != row["pose_sha256"]
        or selection["commands_n"] != [row["normal_loads_n"]]
        or gpu["normal_damping"] != "lift"
        or len(gpu["trials"]) != 1
        or any(s["timestep_s"] != 0.002 for s in (gpu, summary))
        or any(
            s["physical_object_sha256"] != row["physical_sha256"]
            or s["object_mass_kg"] != row["object_mass_kg"]
            or not np.isclose(s["weight_n"], row["weight_n"], rtol=1e-7, atol=0)
            for s in (selection, summary, gpu)
        )
        or (n == 2 and digest(paths["linkage"]) != selection["linkage_sha256"])
    ):
        raise ValueError("I hand, geometry, controller or GPU source changed")

    targets = _load(paths["targets"])
    raw = _load(paths["prepared"])
    if (
        str(raw["selection_sha256"]) != digest(paths["selection"])
        or str(raw["geometry_sha256"]) != selection["geometry_sha256"]
        or str(targets["trajectory_sha256"]) != digest(paths["fit"])
        or targets.keys() != raw.keys() | {"trajectory_sha256"}
        or any(not np.array_equal(targets[k], value) for k, value in raw.items())
    ):
        raise ValueError("I fitted targets differ from the frozen contact set")

    # Use the original local vertex coordinates stored in the archived MJCF. Compiled
    # mesh_vert is in a different pose and precision from the height measurement.
    mesh = ElementTree.parse(paths["scene"]).find("./asset/mesh[@name='object_surface']")
    vertices = np.fromstring(mesh.attrib["vertex"], sep=" ").reshape(-1, 3)
    demo = _Geometry(paths["scene"].parent, raw["reference_pose"], vertices)
    case = PilotCase(
        paths["prepared"].parents[3], name, n, demo, raw, np.array(selection["commands_n"]), 0, selection
    )
    trial, expected = _gpu_reference(case, paths["gpu_batch"].parent, 0)
    episode = _load(paths["episode"])
    if (
        trial["success"] is not True
        or trial["lift_command_started"] is not True
        or any(not np.array_equal(episode[k], v) for k, v in expected.items())
        or any(not np.array_equal(episode[k], targets[k]) for k in episode.keys() - expected.keys())
    ):
        raise ValueError("I force, moment, trajectory or contact data differ from the measured DOT")
    return replace(case, targets=targets, report=summary), episode


def replay(source, row, work):
    """Warm-start J from I, refit once and use the unchanged 8-substep impedance replay."""
    from .solver import solve

    source, work = Path(source).resolve(), Path(work).resolve()
    if work.is_relative_to(source) or any(work.iterdir()):
        raise ValueError("Use a new empty hand trial directory outside the I archive")
    paths = input_paths(source, row)
    case, episode = _verify(paths, row)
    root = work / "reference"
    folder = root / case.name / f"{case.n}f"
    folder.mkdir(parents=True)
    if case.n == 2:
        copyfile(paths["linkage"], root / "native_linkage_table.npz")
    scene = copyfile(paths["scene"], folder / "scene.xml")
    model = mujoco.MjModel.from_xml_path(str(scene))
    if (
        fingerprint(model) != case.fingerprint
        or not np.isclose(model.body("object").mass[0], row["object_mass_kg"], rtol=1e-8, atol=0)
        or not np.isclose(-model.opt.gravity[2] * row["object_mass_kg"], row["weight_n"])
    ):
        raise ValueError("I replay mass, inertia or compound geometry changed")

    binding = get_hand(case.n, root)
    try:
        targets = dict(case.targets)
        if (
            str(targets["model_sha256"]) != binding.hand.entry["source"]["model_sha256"]
            or not np.array_equal(targets["finger_names"], binding.finger_names)
            or str(targets["hand"]) != binding.hand.name
        ):
            raise ValueError("I replay hand changed")
        initial = Fit(**_load(paths["fit"]))
        fit = solve(model, case.demo, binding, targets, initial)
        fit_path = folder / "fit.npz"
        save_npz(fit_path, vars(fit))
        # Only the IK provenance changes inside the DOT archive. All measured data
        # (including world-space force, moment and rotation samples) are reused.
        episode["trajectory_sha256"] = targets["trajectory_sha256"] = digest(fit_path)
        save_npz(folder / "targets.npz", targets)
        save_npz(folder / "dot/episode.npz", episode)
        summary = dict(
            case.report,
            scene=str(scene),
            case=str(folder),
            targets_sha256=digest(folder / "targets.npz"),
            fit_max_mm=float(1000 * fit.error.max()),
            source_episode_sha256=digest(paths["episode"]),
            source_fit_sha256=digest(paths["fit"]),
        )
        checkpoint(folder / "dot/summary.json", summary)
        refitted = replace(case, root=root, targets=targets, report=summary)
        report = run_hand(refitted, work / "hand")
        return report, fit_path, work / "hand" / report["trace"]
    finally:
        # Every task owns a distinct reference directory and binding cache key.
        get_hand.cache_clear()
