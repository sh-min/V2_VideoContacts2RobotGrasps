"""Execute one fitted wrist and native actuator path in a free-object tabletop scene."""
from pathlib import Path

import mujoco
import numpy as np
from grasp_retargeting.native_hands import NativeHand

from ..files import digest
from ..stage02_fingertips import bind_pads
from ..stage05_lift import LiftCriteria, LiftEvidence
from ..stage05_lift.contacts import collision_ids
from ..stage05_lift.episode import check_approach_phases, object_fingerprint
from ..kinematics import DotIKSettings, fit_dot_trajectory
from .measurements import (HINGE_TOLERANCE_RAD, PENETRATION_TOLERANCE_M, SLIDE_TOLERANCE_M,
                           _contacts, _equality_limits, _equality_residuals, _kinematic_limits,
                           _norm_limit, _pose, native_contact_layout, quat_wxyz, rotation_error)


def run_native_hand_replay(config, initial_object_pose, *, path, support_vertices, points_object,
                           binding, physical_object_sha256, criteria=LiftCriteria(), on_frame=None,
                           control_filter=None, start_mode="from_approach", target_at_time=None,
                           include_release=False, wrist_filter=None, reset_actuator_controls=None,
                           compensate_wrist_gravity=False, grasp_only=False, substeps=1,
                           configure_actuation=None):
    model = mujoco.MjModel.from_xml_path(str(Path(config["prepared"]) / "scene.xml"))
    if binding.hand.name != config["embodiment"] or path.joint_names != tuple(binding.hand.joint_names):
        raise ValueError("The trajectory and scene must use the same native hand")
    finger_names = binding.finger_names
    root, obj, collision, table, hands, pads = native_contact_layout(model, binding)
    parts = collision_ids(model, collision)
    if object_fingerprint(model, collision, table) != physical_object_sha256:
        raise ValueError("The native scene object or table differs from the measured dot lift")
    flags = mujoco.mjtDisableBit
    if (model.opt.disableflags & (flags.mjDSBL_CONTACT | flags.mjDSBL_ACTUATION | flags.mjDSBL_CONSTRAINT |
                                 flags.mjDSBL_LIMIT | flags.mjDSBL_EQUALITY | flags.mjDSBL_GRAVITY)
            or model.body_gravcomp[obj] or model.opt.gravity[2] >= 0 or not np.allclose(model.opt.gravity[:2], 0.)):
        raise ValueError("Native replay requires gravity, contact, actuators and native constraints")
    times, phases = np.asarray(path.time_s), tuple(path.phases)
    if grasp_only:
        sequence = tuple(p for i, p in enumerate(phases) if not i or p != phases[i - 1])
        if start_mode != "from_approach" or sequence != ("settle", "approach", "squeeze"):
            raise ValueError("Grasp-only replay ends after the squeeze phase")
    elif start_mode == "from_approach":
        motion = tuple(p for p in phases if p != "release") if include_release else phases
        check_approach_phases(motion)
        if include_release and "release" in phases and any(p != "release" for p in phases[phases.index("release"):]):
            raise ValueError("Release must follow the continuous grasp and lift")
    elif start_mode == "at_targets":
        sequence = tuple(p for i, p in enumerate(phases) if not i or p != phases[i - 1])
        if sequence not in (("squeeze", "lift", "hold"), ("settle", "squeeze", "lift", "hold")):
            raise ValueError("Expected an optional settle followed by squeeze, lift and hold from the contact pose")
    else:
        raise ValueError("Select at_targets or from_approach")
    sites, vertices = np.asarray(points_object), np.asarray(support_vertices)
    if (len(phases) != len(times) or not np.isfinite(times).all() or times[0] != 0. or np.any(np.diff(times) <= 0)
            or sites.shape != (len(finger_names), 3) or vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
            or not np.isfinite(sites).all() or not np.isfinite(vertices).all()):
        raise ValueError("Invalid measured trajectory or object-local geometry")
    jids = np.array([model.joint(name).id for name in path.joint_names])
    aids = np.array([model.actuator(name).id for name in path.control_names])
    free = {model.joint("robot_free").id, model.joint("object_free").id}
    if (len(jids) != model.njnt - 2 or set(jids) != set(range(model.njnt)) - free or len(aids) != model.nu
            or set(aids) != set(range(model.nu)) or any(model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE for j in free)
            or model.jnt_bodyid[model.joint("object_free").id] != obj or model.jnt_bodyid[model.joint("robot_free").id] != root):
        raise ValueError("The fitted commands must address exactly the native robot joints and actuators")
    # The scene clock is the command / observation clock. Integrate substeps with
    # a held command, keeping observations and hold criteria on the original clock.
    dt = float(model.opt.timestep)
    if type(substeps) is not int or substeps < 1:
        raise ValueError("Expected a positive number of physics substeps")
    if configure_actuation is not None:
        configure_actuation(model, binding, hands, collision, table)
    model.opt.timestep = dt / substeps
    data = mujoco.MjData(model)
    first = path.sample(0.)
    qadr = model.jnt_qposadr[jids]
    lo, hi = model.jnt_range[jids].T
    limited = model.jnt_limited[jids].astype(bool)
    tol = np.where(model.jnt_type[jids] == mujoco.mjtJoint.mjJNT_SLIDE, SLIDE_TOLERANCE_M, HINGE_TOLERANCE_RAD)
    lower, upper = model.actuator_ctrlrange[aids].T
    controls = np.asarray(path.controls)
    if (controls.shape != (len(times), len(aids)) or not np.isfinite(controls).all()
            or np.any(controls < lower - 1e-8) or np.any(controls > upper + 1e-8)):
        raise ValueError("Native controls exceed their actuator limits")
    for joint, value in (("robot_free", first.wrist_world), ("object_free", initial_object_pose)):
        pose = _pose(value)
        adr = int(model.joint(joint).qposadr[0])
        data.qpos[adr:adr + 3], data.qpos[adr + 3:adr + 7] = pose[:3, 3], quat_wxyz(pose[:3, :3])
    reset_controls = first.controls if reset_actuator_controls is None else np.asarray(reset_actuator_controls)
    if (reset_controls.shape != lower.shape or not np.isfinite(reset_controls).all()
            or np.any(reset_controls < lower - 1e-8) or np.any(reset_controls > upper + 1e-8)):
        raise ValueError("The actuator preload at reset exceeds the native bounds")
    data.qpos[qadr], data.ctrl[aids] = first.qpos, reset_controls
    mujoco.mj_forward(model, data)
    if not np.allclose(data.geom_xmat[table].reshape(3, 3)[:, 2], [0, 0, 1]):
        raise ValueError("Expected a horizontal support")
    weight = float(-model.body_subtreemass[obj] * model.opt.gravity[2])
    hand_bodies = np.flatnonzero(model.body_rootid == root)
    remaining_mass = model.body_mass[hand_bodies] * (1. - model.body_gravcomp[hand_bodies])
    residual_gravity = remaining_mass[:, None] * model.opt.gravity
    compensate_residual = compensate_wrist_gravity and bool(np.any(residual_gravity))
    hand_gravity = residual_gravity.sum(axis=0)
    hold = LiftEvidence(finger_names, weight, dt, start_mode=start_mode, criteria=criteria)
    limits = _equality_limits(model)
    dimensions = np.array([e["components"] for e in limits], dtype=int) * model.eq_active0
    eq_tol = np.array([e["tolerance"] for e in limits])
    table_z = data.geom_xpos[table, 2]
    initial_bottom = (vertices @ data.xmat[obj].reshape(3, 3)[2]).min() + data.xpos[obj, 2] - table_z
    previous = first.wrist_world
    velocity = np.empty(6)
    first_invalid = None
    steps = int(np.ceil(times[-1] / dt - 1e-8))
    for step in range(steps + 1):
        t = float(data.time)
        if abs(t - step * dt) > 1e-7 or not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise RuntimeError("Numerical instability during native hand replay")
        rot = data.xmat[obj].reshape(3, 3)
        frame_sites = sites if target_at_time is None else target_at_time(t)[0]
        anchors = frame_sites @ rot.T + data.xpos[obj]
        contacts = _contacts(model, data, collision, table, hands, pads, anchors, criteria.contact_tolerance_m,
                             parts=parts)
        bottom = float((vertices @ rot[2]).min() + data.xpos[obj, 2] - table_z)
        depths = np.array([contacts["table_depth"], contacts["self_depth"], contacts["object_depth"]])
        _, joint_ok = _kinematic_limits(data.qpos[qadr], lo, hi, limited, tol, depths)
        _, eq_ok = _equality_residuals(data, data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY, dimensions, eq_tol)
        if first_invalid is None and (not joint_ok or not eq_ok or depths.max() > PENETRATION_TOLERANCE_M
                                      or bottom < -PENETRATION_TOLERANCE_M):
            first_invalid = t
        phase = phases[np.searchsorted(times, min(t + 1e-9, times[-1]), side="right") - 1]
        hold.observe(time_s=t, phase=phase, table_force_n=contacts["table_n"], matched_loads_n=contacts["matched"],
                     matched_upward_n=contacts["matched_up"], rise_m=bottom - initial_bottom, bottom_clearance_m=bottom,
                     clean_contacts=first_invalid is None and contacts["hand_table_n"] < criteria.contact_threshold_n)
        if on_frame:
            on_frame(model, data, dict(time_s=t, phase=phase, matched_loads_n=contacts["matched"].tolist(),
                                        matched_upward_n=contacts["matched_up"], table_force_n=contacts["table_n"],
                                        rise_m=bottom-initial_bottom, final_hold_s=hold.final_hold_s))
        if step == steps:
            break
        cmd = path.sample(min(t, times[-1]))
        wrist = cmd.wrist_world
        if wrist_filter is not None:
            wrist = _pose(wrist_filter(model, data, wrist, t, phase))
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, root, velocity, 0)
        force = config["wrist_position_kp"] * (wrist[:3, 3] - data.xpos[root]) + config["wrist_position_kd"] * (
            (wrist[:3, 3] - previous[:3, 3]) / dt - velocity[3:])
        torque = config["wrist_rotation_kp"] * rotation_error(wrist[:3, :3], data.xmat[root].reshape(3, 3)) + (
            config["wrist_rotation_kd"] * (rotation_error(wrist[:3, :3], previous[:3, :3]) / dt - velocity[:3]))
        if compensate_residual:
            force -= hand_gravity
            torque -= np.cross(data.xipos[hand_bodies] - data.xipos[root], residual_gravity).sum(axis=0)
        data.xfrc_applied[root, :3] = _norm_limit(force, config["wrist_force_limit_n"])
        data.xfrc_applied[root, 3:] = _norm_limit(torque, config["wrist_torque_limit_nm"])
        if control_filter is None:
            data.ctrl[aids] = cmd.controls
        else:
            filtered = np.asarray(control_filter(model, data, cmd.controls), dtype=float)
            # A controller may switch from position to motor units after approach.
            if configure_actuation is not None:
                lower, upper = model.actuator_ctrlrange[aids].T
            if (filtered.shape != lower.shape or not np.isfinite(filtered).all()
                    or np.any(filtered < lower - 1e-8) or np.any(filtered > upper + 1e-8)):
                raise ValueError("Feedback control exceeds native actuator bounds")
            data.ctrl[aids] = filtered
        previous = wrist
        if substeps == 1:
            mujoco.mj_step(model, data)
        else:
            mujoco.mj_step(model, data, nstep=substeps)
        mujoco.mj_forward(model, data)
    return dict(hold.report(), physical_mode="native_hand", first_invalid_time_s=first_invalid)


def replay_episode(run, episode, config, *, ik_settings=DotIKSettings(), on_frame=None):
    """Transfer a Stage 5 handoff; the recorded initial wrist, digit order and object pose stay paired."""
    run = Path(run)
    with np.load(episode, allow_pickle=False) as record:
        if (not bool(record["dot_success"]) or str(record["start_mode"]) != "from_approach"
                or str(record["hand"]) != config["embodiment"]
                or str(record["geometry_sha256"]) != digest(run / "geometry.npz")
                or str(record["trajectory_sha256"]) != digest(run / "trajectory.npz")):
            raise ValueError("Native replay requires a matching successful continuous dot episode")
        check_approach_phases(record["phase"])
        hand = NativeHand(config["embodiment"])
        if hand.entry["source"]["model_sha256"] != str(record["model_sha256"]):
            raise ValueError("Native hand model differs from the video conversion")
        if hand.name == "robotiq_2f85":
            with np.load(run / "native_linkage_table.npz", allow_pickle=False) as table:
                values, q = table["controls"], table["qpos"]
                if (values.ndim != 1 or len(values) < 2 or q.shape != (len(values), hand.model.nq)
                        or not np.isfinite(q).all() or not np.isfinite(values).all() or np.any(np.diff(values) <= 0)
                        or not np.allclose(values[[0, -1]], hand.control_bounds[0])):
                    raise ValueError("Invalid native Robotiq actuator linkage table")
                hand.lookup = values, q
        binding = bind_pads(hand, record["finger_names"])
        path = fit_dot_trajectory(binding, record["initial_wrist_world"], record["initial_native_controls"],
                                  record["time_s"], record["fingertip_points_world_m"], record["phase"], settings=ik_settings)
        if path.fk_error_m[0].max() > ik_settings.tracking_tolerance_m:
            raise ValueError("The initial native posture does not reproduce the recorded proxy fingertip dots")
        criteria = LiftCriteria(**{k: float(record[k]) for k in LiftCriteria.__dataclass_fields__})
        outcome = run_native_hand_replay(config, record["initial_object_pose_world"], path=path,
                                         support_vertices=record["support_vertices_object_m"],
                                         points_object=record["point_object"], binding=binding,
                                         physical_object_sha256=str(record["physical_object_sha256"]),
                                         criteria=criteria, on_frame=on_frame)
    return dict(native_lift=outcome, trajectory_fit=path.summary())
