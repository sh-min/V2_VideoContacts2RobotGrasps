"""Native hand lift with a planned object-frame force, independent of any DOT trajectory."""

from functools import partial

import mujoco
import numpy as np

from experiments.dot_reachability.models import CALIBRATION
from experiments.surface_lift.hand import _fit
from experiments.surface_lift.prepare import load_prepared
from video_grasps.compare.full import checkpoint
from video_grasps.compare.torque import MotorController, get_hand, prepare_motors
from video_grasps.files import digest, save_npz
from video_grasps.initialization.settling import fingerprint
from video_grasps.stage05_lift import LiftCriteria
from video_grasps.stage05_lift.normal_lift import Settings, smooth
from video_grasps.stage06_robot_hand.dot_recording import (
    DotForceRecording,
    limit_wrist_damping,
)
from video_grasps.stage06_robot_hand.replay import run_native_hand_replay

DT = 0.002
APPROACH = 0.6
ALPHA = 0.25
SUBSTEPS = 8
REFERENCE = "planned_qp_3d"


def planned_targets(case, com):
    """Ramp all QP vectors in squeeze. The controller rotates them with the object."""
    s = Settings()
    phases = np.repeat(
        ["settle", "approach", "squeeze", "lift", "hold"],
        [
            1 + round(s.settle_s / DT),
            round(APPROACH / DT),
            round(s.squeeze_s / DT),
            round(s.lift_s / DT),
            round(s.hold_s / DT),
        ],
    )
    clock = DT * np.arange(len(phases))
    start = clock[phases == "approach"][-1]
    scale = smooth(clock - start, s.squeeze_s)[0]
    rise = s.commanded_lift_m * smooth(clock - clock[phases == "squeeze"][-1], s.lift_s)[0]
    forces = np.asarray(case.report["force_qp"]["predicted_forces_world_n"], dtype=float)
    if forces.shape != (case.n, 3) or not np.isfinite(forces).all():
        raise ValueError("Expected one finite 3D QP force per pad")
    # Forces use row vectors. R maps the object's local coordinates into world axes.
    local = forces @ case.pose[:3, :3]
    normal = -np.einsum("ij,ij->i", local, case.targets["normal_object"])
    if not np.allclose(normal, case.loads[0], rtol=1e-6, atol=1e-7):
        raise ValueError("QP force direction or finger order disagrees with planned normal loads")
    target = scale[:, None, None] * local
    moment = np.cross(case.targets["point_object"] - com, target).sum(axis=1)
    return DotForceRecording(clock, phases, target, rise, "from_approach"), moment


def verdict(z, weight, invalid):
    """Same physical and strict tests as compare.transfer, with no DOT success prerequisite."""
    criteria = LiftCriteria()
    phases = z["phase"]
    height = np.minimum(z["rise_m"], z["clearance_m"])
    force = z["hand_force_world_n"]
    lift = phases == "lift"
    start = int(np.flatnonzero(lift)[0])
    for field in (
        "qpos",
        "rise_m",
        "clearance_m",
        "hand_force_world_n",
        "hand_moment_world_nm",
        "tip_load_n",
        "table_n",
        "hand_table_n",
        "target_world_n",
        "hand_object_depth_m",
    ):
        if len(z[field]) != len(phases) or not np.isfinite(z[field]).all():
            raise ValueError(f"Incomplete hand trace: {field}")
    valid = (
        (phases == "hold")
        & (z["table_n"] < criteria.support_threshold_n)
        & (z["hand_table_n"] < criteria.contact_threshold_n)
        & (force[:, 2] >= weight * criteria.min_upward_weight_fraction)
        & (height >= criteria.success_height_m)
    )
    z["physical_hold_valid"] = valid
    frames = np.count_nonzero(np.cumprod(valid[::-1]))
    hold_s = max(0, int(frames) - 1) * DT
    supported = np.any(z["table_n"][phases == "settle"] >= criteria.support_threshold_n)
    success = bool(supported and hold_s + 1e-9 >= criteria.success_hold_s)
    overlap = 1000 * float(z["hand_object_depth_m"].max())
    peak_cm = 100 * float(height[start:].max())
    contact = z["tip_load_n"][:start] >= criteria.contact_threshold_n
    target = z["target_world_n"].sum(axis=1)
    t = slice(start + 50, start + 100)

    def rmse(delta):
        return float(np.sqrt(np.mean(np.sum(delta[lift] ** 2, axis=-1))))

    return {
        "hand_status": "evaluated",
        "hand_cpu": success,
        "hand_cpu_strict": success and invalid is None and overlap <= 0,
        "max_overlap_mm": overlap,
        "first_invalid_s": invalid,
        "hand_peak_cm": peak_cm,
        "hand_final_cm": 100 * float(height[-1]),
        "hand_cpu_hold_s": hold_s,
        "hand_reach_3": peak_cm >= 3,
        "hand_reach_5": peak_cm >= 5,
        "hand_reach_8": peak_cm >= 8,
        "pre_count": int(contact[-1].sum()),
        "missing_at_lift": not bool(contact[-1].all()),
        "missing_pre": not bool(contact.any(axis=0).all()),
        "target_up_n": float(target[t, 2].mean()),
        "hand_up_n": float(force[t, 2].mean()),
        "hand_up_ratio": float(force[t, 2].mean() / weight),
        "force_rmse_n": rmse(force - target),
        "moment_rmse_nm": rmse(z["hand_moment_world_nm"] - z["target_moment_world_nm"]),
    }


def replay(folder, job):
    """The prepared folder contains the static G targets, exact pose, scene and QP solution."""
    case = load_prepared(folder, job["case"], job["fingers"])
    report = case.report
    model = mujoco.MjModel.from_xml_path(str(case.xml))
    obj = model.body("object")
    if (
        model.opt.timestep != DT
        or fingerprint(model) != job["physical_sha"]
        or not np.isclose(obj.mass[0], job["mass_kg"], rtol=1e-8, atol=0)
        or report["position_result_sha256"] != job["result_sha"]
        or report["stage1_sha256"] != job["target_sha"]
        or report["pose_result_sha256"] != job["pose_sha"]
        or case.n == 2
        and digest(CALIBRATION / "native_linkage_table.npz") != report["linkage_sha256"]
    ):
        raise ValueError("Changed G placement, scene or calibration")
    binding = get_hand(case.n, CALIBRATION)
    with np.load(folder / "pose.npz", allow_pickle=False) as pose:
        fit = _fit(case, model, binding, dict(pose))
    if fit is None:
        return {"hand_status": "no_clear_start", "hand_cpu": False, "hand_cpu_strict": False}

    save_npz(folder / "fit.npz", vars(fit))
    recording, moment = planned_targets(case, obj.ipos)
    path = recording.hand_path(binding.hand, fit, fit.opened)
    mix = smooth(recording.time - recording.time[recording.phases == "settle"][-1], APPROACH)[0]
    path.wrist_world[:, :3, 3] += (1 - mix[:, None]) * (fit.start_wrist[:3, 3] - fit.wrist[:3, 3])
    config = dict(
        prepared=str(folder),
        embodiment=binding.hand.name,
        **limit_wrist_damping(model, binding, fit.start_wrist, fit.opened),
    )
    controller = MotorController(
        model, binding, recording, moment, case.vertices, mode="impedance", alpha=ALPHA
    )
    controller.log_force_limit = True
    native = run_native_hand_replay(
        config,
        case.pose,
        path=path,
        support_vertices=case.vertices,
        points_object=case.targets["point_object"],
        binding=binding,
        physical_object_sha256=case.fingerprint,
        on_frame=controller.observe,
        control_filter=controller.control,
        compensate_wrist_gravity=True,
        substeps=SUBSTEPS,
        configure_actuation=partial(prepare_motors, leap_cap=0.52),
    )
    z = {k: np.asarray(v) for k, v in controller.trace.items()}
    z.update(
        time_s=recording.time, phase=recording.phases, finger_names=binding.finger_names, reference=REFERENCE
    )
    row = verdict(z, report["weight_n"], native["first_invalid_time_s"])
    row.update(
        hand_reference=REFERENCE,
        tip_clipped=int((z.pop("requested_tip_n") > 2.5).sum()),
        saturation_frames=int((np.abs(z["motor_request"] - z["motor_command"]) > 1e-10).any(axis=1).sum()),
    )
    save_npz(folder / "native.npz", z)
    controller.posture.finish(z, row, folder, binding, case.targets["point_object"])
    checkpoint(folder / "native.json", dict(row, assigned_contact_evaluation=native))
    return row
