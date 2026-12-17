"""Bind a selected measured DOT trajectory to one fitted native hand."""

from dataclasses import replace
from pathlib import Path
from shutil import copyfile

import mujoco
import numpy as np

from ..compare.dots import fit_targets
from ..compare.full import checkpoint, read
from ..compare.prepare import ROOT
from ..compare.torque import get_hand
from ..files import digest, save_npz
from ..initialization.settling import fingerprint
from .pilot import PilotCase, _output


def _cpu_reference(case, folder, index):
    saved = read(folder / "summary.json")
    if (
        saved["scene_sha256"] != digest(case.xml)
        or saved["targets_sha256"] != digest(case.folder / "targets.npz")
        or saved["initial_pose_sha256"] != digest(case.demo.pose_path)
        or saved["physical_object_sha256"] != case.fingerprint
        or not np.array_equal(saved["controller"]["mesh_normal_force_targets_n"], case.loads[index])
    ):
        raise ValueError("CPU reference differs from the prepared DOT case")
    with np.load(folder / "episode.npz", allow_pickle=False) as z:
        trace = dict(z)
    for key in ("finger_names", "geometry_sha256", "model_sha256", "point_object", "normal_object"):
        if not np.array_equal(trace[key], case.targets[key]):
            raise ValueError(f"Mismatched CPU reference {key}")
    if (
        not np.array_equal(trace["initial_object_pose_world"], case.pose)
        or bool(trace["dot_success"]) != saved["success"]
    ):
        raise ValueError("CPU reference pose or success mismatch")
    return saved, trace


def _gpu_reference(case, folder, index):
    summary = read(folder / "summary.json")
    saved = summary["trials"][index]
    if "position_result_sha256" in case.report:
        # Equal sphere centers alone do not identify the mesh anchors or force axes.
        targets = case.folder / "targets.npz"
        if summary.get("targets_sha256") != digest(targets):
            raise ValueError("GPU reference differs from the prepared mesh targets")
        with np.load(targets, allow_pickle=False) as source:
            for key in ("point_object", "normal_object"):
                if not np.array_equal(source[key], case.targets[key]):
                    raise ValueError(f"Mismatched GPU reference {key}")
        saved["controller"] = {"normal_damping": summary.get("normal_damping", "absolute")}
    with np.load(folder / "batch.npz", allow_pickle=False) as z:
        if (
            summary["physical_object_sha256"] != case.fingerprint
            or not np.array_equal(z["pose"], case.pose)
            or not np.array_equal(z["loads"], case.loads)
            or not np.array_equal(saved["command_n"], case.loads[index])
            or not np.allclose(
                z["centers"],
                case.demo.world(case.targets["aligned_centers_object_m"]),
                rtol=0.0,
                atol=1e-9,
            )
            or bool(z["lift"][index]) != saved["lift_command_started"]
        ):
            raise ValueError("GPU reference differs from the prepared DOT case")
        phases = z["phases"].astype("U8")
        if not saved["lift_command_started"]:
            # As in the native DOT loop, the probes kept squeezing and did not rise.
            phases[np.isin(phases, ["lift", "hold"])] = "squeeze"
        trace = {
            "time_s": z["time_s"],
            "phase": phases,
            "start_mode": "at_targets",
            "initial_object_pose_world": z["pose"],
            "dot_success": saved["success"],
            "physical_object_sha256": case.fingerprint,
            "object_position_world_m": z["position"][index],
            "object_rotation_world": z["rotation"][index],
            "probe_goal_world_m": z["goals"][index],
            "contact_force_on_object_world_n": z["forces"][index],
            "contact_moment_on_object_world_nm": z["torque"][index],
        }
    return dict(saved, timestep_s=summary["timestep_s"]), trace


def _linkage(root, expected):
    dest = root / "native_linkage_table.npz"
    if not dest.exists():
        src = ROOT / "runs/timestep_check/inputs" / dest.name
        if digest(src) != expected:
            raise ValueError("Robotiq linkage differs from the Stage 1 calibration")
        with dest.open("xb") as f:
            f.write(src.read_bytes())
    if digest(dest) != expected:
        raise ValueError("Changed Robotiq linkage in the replay inputs")


def prepare_replay(
    case: PilotCase, reference_dir: Path, *, backend: str, selected: int, trial_dir: Path, report: dict
) -> PilotCase:
    """Use identical fitted controls and reference forces for every hand backend."""
    if backend not in ("cpu", "gpu") or not 0 <= selected < len(case.loads):
        raise ValueError("Expected an identified DOT backend and a valid trial index")
    trial_dir = Path(trial_dir).resolve()
    reader = _cpu_reference if backend == "cpu" else _gpu_reference
    saved, trace = reader(case, trial_dir, selected)
    if saved["timestep_s"] != 0.002 or any(
        saved[key] != report[key] for key in ("success", "result", "lift_command_started")
    ):
        raise ValueError("Mismatched selected DOT outcome or physics clock")

    root = _output(case, reference_dir)
    folder = root / case.name / f"{case.n}f"
    folder.mkdir(parents=True, exist_ok=False)
    if case.n == 2:
        _linkage(root, case.report["linkage_sha256"])
    binding = get_hand(case.n, root)
    xml = copyfile(case.xml, folder / "scene.xml")
    model = mujoco.MjModel.from_xml_path(str(xml))
    if fingerprint(model) != case.fingerprint:
        raise ValueError("Changed physical object in the hand replay")
    targets = case.targets.copy()
    fit = {}
    fit_targets(folder, model, case.demo, binding, targets, fit)
    save_npz(folder / "targets.npz", targets)

    if not saved["lift_command_started"]:
        reference = "command_only_diagnostic"
    elif not saved["success"]:
        reference = "failed_dot_diagnostic"
    else:
        reference = "dot_success"
    dot = folder / "dot"
    for key in (
        "hand",
        "finger_names",
        "geometry_sha256",
        "model_sha256",
        "point_object",
        "normal_object",
        "trajectory_sha256",
        "triangle_id",
        "barycentric",
        "source_frame_ids_per_finger",
    ):
        trace[key] = targets[key]
    save_npz(dot / "episode.npz", trace)
    saved.update(
        reference=reference,
        reference_backend=backend,
        reference_trial=selected,
        reference_source=str(trial_dir),
        physical_object_sha256=case.fingerprint,
        initial_probe_outward_offsets_m=case.offsets.tolist(),
        scene=str(xml),
        case=str(folder),
        scene_sha256=digest(xml),
        targets_sha256=digest(folder / "targets.npz"),
        controller=dict(
            saved.get("controller", {}), mesh_normal_force_targets_n=case.loads[selected].tolist()
        ),
        fit_max_mm=fit["fit_max_mm"],
    )
    if "object_mass_kg" in case.report:
        saved.update(object_mass_kg=case.report["object_mass_kg"], weight_n=case.report["weight_n"])
    if "force_qp" in case.report:
        saved["force_qp"] = case.report["force_qp"]
    if "position_result_sha256" in case.report:
        # The hand targets include the fitted trajectory and have their own digest.
        saved.update(
            position_result_sha256=case.report["position_result_sha256"],
            reference_targets_sha256=digest(case.folder / "targets.npz"),
        )
    checkpoint(dot / "summary.json", saved)
    return replace(case, root=root, targets=targets, selected=selected, report=saved)
