"""Replay J's recorded DOT wrench and fitted hand with K tracking enabled."""

from functools import partial
from pathlib import Path
from xml.etree import ElementTree

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from experiments.contact_ik.metrics import measure
from video_grasps.compare.fit import Fit
from video_grasps.compare.full import checkpoint, read
from video_grasps.compare.torque import get_hand, prepare_motors
from video_grasps.compare.transfer import TIP_LIMIT_N, reference
from video_grasps.files import digest, save_npz
from video_grasps.initialization.settling import fingerprint
from video_grasps.stage05_lift import LiftCriteria
from video_grasps.stage05_lift.normal_lift import smooth
from video_grasps.stage06_robot_hand.dot_recording import limit_wrist_damping
from video_grasps.stage06_robot_hand.replay import run_native_hand_replay


def input_paths(source, row):
    """Resolve the J pair within its archive, independent of I and absolute paths in metadata."""
    source = Path(source).resolve()
    case, n, work = Path(row["case"]), row["fingers"], Path(row["work"])
    key = case / f"{n}f"
    if (
        n not in range(2, 6)
        or len(case.parts) != 2
        or case.is_absolute()
        or ".." in case.parts
        or len(work.parts) != 4
        or not work.parts[0].startswith("batch_")
        or work != Path(work.parts[0]) / key
    ):
        raise ValueError("Mismatched J hand recording path")
    folder = source / work / "reference" / key
    hand = source / work / "hand" / key / "x8/alpha_0.25"
    paths = {
        "fit": folder / "fit.npz",
        "targets": folder / "targets.npz",
        "scene": folder / "scene.xml",
        "summary": folder / "dot/summary.json",
        "episode": folder / "dot/episode.npz",
        "native": hand / "native.npz",
        "metrics": hand / "metrics.json",
    }
    if n == 2:
        paths["linkage"] = source / work / "reference/native_linkage_table.npz"
    if any(not p.resolve().is_relative_to(source) for p in paths.values()):
        raise ValueError("J recording points outside its archive")
    return paths


def _verify(source, row, paths):
    """Check the paired fit, DOT data, hand metadata and measured forces used in J."""
    source = Path(source).resolve()
    hashes = {str(paths[k].relative_to(source)): digest(paths[k]) for k in ("fit", "native")}
    summary, metrics = read(paths["summary"]), read(paths["metrics"])
    if (
        row["status"] != "evaluated"
        or row["J"]["success"] is not False
        or row["files"] != hashes
        or (metrics["case"], metrics["fingers"]) != (row["case"], row["fingers"])
        or any(metrics[k] != row["J"][k] for k in ("tip_clipped", "saturation_frames"))
        or metrics["physical_success"] != row["J"]["success"]
        or (metrics["mode"], metrics["alpha"], metrics["substeps"]) != ("impedance", 0.25, 8)
        or metrics["dot_sha256"] != digest(paths["episode"])
        or metrics["reference"] != "dot_success"
        or summary["reference"] != "dot_success"
        or summary["reference_backend"] != "gpu"
        or summary["reference_trial"] != 0
        or summary["success"] is not True
        or summary["lift_command_started"] is not True
        or summary["object_mass_kg"] != row["object_mass_kg"]
        or summary["timestep_s"] != 0.002
        or summary["controller"]["normal_damping"] != "lift"
        or summary["controller"]["mesh_normal_force_targets_n"] != summary["command_n"]
        or (summary["force_qp"]["arm"], summary["force_qp"]["preload_n"]) != ("I", 1.0)
    ):
        raise ValueError("Changed J fit, native trace, DOT recording or controller")

    with np.load(paths["targets"], allow_pickle=False) as z:
        targets = dict(z)
    with np.load(paths["episode"], allow_pickle=False) as dot:
        if (
            not dot["dot_success"].item()
            or str(dot["physical_object_sha256"]) != summary["physical_object_sha256"]
            or not np.array_equal(dot["initial_object_pose_world"], targets["reference_pose"])
            or any(not np.array_equal(dot[k], targets[k]) for k in dot.keys() & targets.keys())
        ):
            raise ValueError("J DOT recording and fitted targets differ")

    # reference also verifies scene, targets and trajectory hashes.
    mode, rec, index, moment = reference(
        paths["fit"].parent, targets, summary, np.array(summary["command_n"])
    )
    with np.load(paths["native"], allow_pickle=False) as z:
        # In J scenes object_free is the last joint. Compare in the actual J object
        # frame since the hand and DOT rollouts have different object trajectories.
        rot = Rotation.from_quat(z["qpos"][:, [-3, -2, -1, -4]]).as_matrix()
        if (
            str(z["reference"]) != mode
            or not np.array_equal(z["finger_names"], targets["finger_names"])
            or not np.array_equal(z["time_s"], rec.time)
            or not np.array_equal(z["phase"], rec.phases)
            or not np.array_equal(z["dot_sample"], index)
            or not np.allclose(
                z["target_world_n"], rec.force_object @ rot.transpose(0, 2, 1), rtol=0, atol=1e-8
            )
            or not np.allclose(
                z["target_moment_world_nm"], np.einsum("tij,tj->ti", rot, moment), rtol=0, atol=1e-8
            )
        ):
            raise ValueError("J DOT clock, force or moment differs from the recorded hand reference")
    return summary, targets, rec, index, moment


def _save(work, fit_path, weight, controller, rec, index):
    z = {k: np.asarray(v) for k, v in controller.trace.items()}
    request = z.pop("requested_tip_n")
    if (
        len(z["qpos"]) != len(rec.time)
        or not np.isfinite(z["qpos"]).all()
        or not np.array_equal(z["motor_enabled"][1:], ~np.isin(rec.phases[:-1], ["settle", "approach"]))
        or not np.isfinite(request).all()
        or any(
            len(v) != len(rec.time) or not np.isfinite(v).all() for k, v in z.items() if k.startswith("K_")
        )
    ):
        raise ValueError("Incomplete or invalid K hand replay")
    criteria = LiftCriteria()
    valid = (
        (rec.phases == "hold")
        & (z["table_n"] < criteria.support_threshold_n)
        & (z["hand_table_n"] < criteria.contact_threshold_n)
        & (z["hand_force_world_n"][:, 2] >= weight * criteria.min_upward_weight_fraction)
        & (np.minimum(z["rise_m"], z["clearance_m"]) >= criteria.success_height_m)
    )
    native = work / "native.npz"
    save_npz(
        native,
        dict(
            z,
            time_s=rec.time,
            phase=rec.phases,
            dot_sample=index,
            finger_names=controller.binding.finger_names,
            physical_hold_valid=valid,
            reference="dot_success",
        ),
    )
    measured = measure(fit_path, native, weight)
    saturation = np.abs(z["motor_request"] - z["motor_command"]) > 1e-10
    report = dict(
        measured,
        physical_success=measured["success"],
        reference="dot_success",
        started_on_support=bool(np.any(z["table_n"][rec.phases == "settle"] >= criteria.support_threshold_n)),
        tip_clipped=int(np.count_nonzero(request > TIP_LIMIT_N)),
        saturation_frames=int(saturation.any(axis=1).sum()),
    )
    checkpoint(work / "metrics.json", report)
    return report, native


def replay(source, row, work):
    """Run only the native hand, reusing J's saved fit, mesh, clock and measured DOT forces."""
    from .controller import TrackingController

    source, work = Path(source).resolve(), Path(work).resolve()
    if work.is_relative_to(source) or any(work.iterdir()):
        raise ValueError("Use an empty K hand trial directory outside the J archive")
    paths = input_paths(source, row)
    summary, targets, rec, index, moment = _verify(source, row, paths)
    with np.load(paths["fit"], allow_pickle=False) as z:
        fit = Fit(**dict(z))
    folder = paths["fit"].parent
    # Preserve J's height measurement in the original local mesh coordinates.
    mesh = ElementTree.parse(paths["scene"]).find("./asset/mesh[@name='object_surface']")
    vertices = np.fromstring(mesh.attrib["vertex"], sep=" ").reshape(-1, 3)
    model = mujoco.MjModel.from_xml_path(str(paths["scene"]))
    if (
        fingerprint(model) != summary["physical_object_sha256"]
        or model.opt.timestep != 0.002
        or model.joint("object_free").qposadr[0] != model.nq - 7
        or not np.isclose(model.body("object").mass[0], row["object_mass_kg"], rtol=1e-8, atol=0)
        or not np.isclose(-model.opt.gravity[2] * row["object_mass_kg"], summary["weight_n"])
    ):
        raise ValueError("J object, mass, geometry or scene clock changed")
    binding = get_hand(row["fingers"], folder.parents[2])
    try:
        hand = binding.hand
        if (
            str(targets["model_sha256"]) != hand.entry["source"]["model_sha256"]
            or not np.array_equal(targets["finger_names"], binding.finger_names)
            or str(targets["hand"]) != hand.name
        ):
            raise ValueError("J hand model changed")
        # Same 600 ms approach, nominal commands and replay settings as J's transfer().
        path = rec.hand_path(hand, fit, fit.opened)
        mix = smooth(rec.time - rec.time[rec.phases == "settle"][-1], 0.6)[0]
        path.wrist_world[:, :3, 3] += (1 - mix[:, None]) * (fit.start_wrist[:3, 3] - fit.wrist[:3, 3])
        config = dict(
            prepared=str(folder),
            embodiment=hand.name,
            **limit_wrist_damping(model, binding, fit.start_wrist, fit.opened),
        )
        controller = TrackingController(model, binding, rec, moment, vertices, targets=targets, fit=fit)
        controller.log_force_limit = True
        run_native_hand_replay(
            config,
            targets["reference_pose"],
            path=path,
            support_vertices=vertices,
            points_object=targets["point_object"],
            binding=binding,
            physical_object_sha256=summary["physical_object_sha256"],
            on_frame=controller.observe,
            control_filter=controller.control,
            wrist_filter=controller.wrist_filter,
            compensate_wrist_gravity=True,
            substeps=8,
            configure_actuation=partial(prepare_motors, leap_cap=0.52),
        )
        return _save(work, paths["fit"], summary["weight_n"], controller, rec, index)
    finally:
        get_hand.cache_clear()
