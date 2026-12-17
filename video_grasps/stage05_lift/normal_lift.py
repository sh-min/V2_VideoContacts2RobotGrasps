"""Evaluate dot lifts and record the forces transmitted to the object."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from tempfile import mkdtemp


import mujoco
import numpy as np
from grasp_retargeting.mesh_geometry import homogeneous
from scipy.interpolate import CubicSpline
from video_grasps.files import digest, save_npz

from video_grasps.stage05_lift import DotLiftObserver, DotScene
from .contacts import collision_ids



# Shared with the Warp servo. Modes apply only after lift starts.
NORMAL_DAMPING = {"absolute": 0, "off": 1, "lift": 2, "object": 3}


def damping_velocity(mode, velocity, goal_velocity, object_qvel, rotation, points):
    """Relative probe velocity for normal damping, expressed in world axes."""
    if mode == "absolute":
        return velocity
    if mode == "off":
        return np.zeros_like(velocity)
    if mode == "lift":
        return velocity - goal_velocity
    if mode == "object":
        # Free joint: world velocity at the body origin, local angular velocity.
        # The assigned points are relative to that same origin, not the COM.
        anchor_velocity = object_qvel[:3] + np.cross(object_qvel[3:6], points) @ rotation.T
        return velocity - anchor_velocity
    raise ValueError(f"Unknown normal damping mode: {mode}")


@dataclass(frozen=True)
class Settings:
    radius_m: float = .004
    probe_mass_kg: float = .035
    sliding_friction: float = .8
    stiffness_n_m: float = 900.
    damping_ns_m: float = 8.
    preload_n: float = 2.5
    force_limit_n: float = 5.
    settle_s: float = .30
    squeeze_s: float = .45
    lift_s: float = 1.
    hold_s: float = .85
    commanded_lift_m: float = .10


def smooth(progress, duration):
    u = np.clip(progress / duration, 0., 1.)
    return u*u*(3 - 2*u), 6*u*(1-u)/duration


def run_prepared(case, source, pose_path, output_root, check_inputs, inputs, output=None, *, target_path=None,
                 settings=Settings(), probe_alignment_m=0., normal_force_targets_n=None,
                 approach_pad_path=None, align_approach_endpoint=False, torsion_m=0., normal_damping="absolute"):
    """Evaluate already-verified probe sites on a pinned scene."""
    s = settings
    if normal_damping not in NORMAL_DAMPING or (normal_damping != "absolute" and normal_force_targets_n is None):
        raise ValueError("Expected a supported damping mode and mesh-normal force targets")
    xml, targets, vertices, fingerprint = inputs
    pose = homogeneous(np.load(pose_path, allow_pickle=False))
    normals = targets["normal_object"] @ pose[:3, :3].T
    surface = targets["point_object"] @ pose[:3, :3].T + pose[:3, 3]
    tangent_centers = surface + s.radius_m * normals
    scene = DotScene(xml, radius_m=s.radius_m, mass_kg=s.probe_mass_kg, force_limit_n=s.force_limit_n,
                     friction=[s.sliding_friction] * len(surface), torsion_m=torsion_m)
    if normal_force_targets_n is not None:
        normal_force_targets_n = np.asarray(normal_force_targets_n, dtype=float)
        if (normal_force_targets_n.shape != (scene.count,) or not np.isfinite(normal_force_targets_n).all()
                or np.any((normal_force_targets_n <= 0.) | (normal_force_targets_n > s.force_limit_n))):
            raise ValueError('Supply one positive mesh-normal force target per dot within the motor limit')
    m, d = scene.model, scene.data
    scene.reset(pose, tangent_centers)
    parts = collision_ids(m, m.geom("object_collision").id)
    tips = [m.geom(f"tip_{i}").id for i in range(scene.count)]

    def gap(slot):
        return min(mujoco.mj_geomDistance(m, d, geom, tips[slot], 1., None) for geom in parts)

    offsets = np.zeros(scene.count)
    if probe_alignment_m > 0.:
        # The measured surface point is fixed. Retract the sphere along its normal
        # only enough to clear the collision proxy, then start the usual squeeze.
        for slot in range(scene.count):
            if gap(slot) >= -1e-5:
                continue
            original = tangent_centers[slot].copy()
            lo, hi = 0., probe_alignment_m
            tangent_centers[slot] = original + hi * normals[slot]
            scene.reset(pose, tangent_centers)
            if gap(slot) < 0.:
                raise ValueError(f"Probe {slot} cannot clear the collision proxy within the surface alignment tolerance")
            for _ in range(12):
                mid = (lo + hi) / 2.
                tangent_centers[slot] = original + mid * normals[slot]
                scene.reset(pose, tangent_centers)
                if gap(slot) < 0.:
                    lo = mid
                else:
                    hi = mid
            offsets[slot] = hi
            tangent_centers[slot] = original + hi * normals[slot]
            scene.reset(pose, tangent_centers)
    approach = None
    reset_centers = lift_centers = tangent_centers
    if approach_pad_path is not None:
        times, pad_path = (np.asarray(value, dtype=float) for value in approach_pad_path)
        if (times.ndim != 1 or len(times) < 2 or times[0] != 0. or not np.isfinite(times).all()
                or np.any(np.diff(times) <= 0.) or pad_path.shape != (len(times), scene.count, 3)
                or not np.isfinite(pad_path).all()):
            raise ValueError('Expected chronological approach poses for each pad, starting at time zero')
        centers = pad_path + s.radius_m * normals
        if align_approach_endpoint:
            alpha, _ = smooth(times, times[-1])
            centers += alpha[:, None, None] * (tangent_centers - centers[-1])
        approach = CubicSpline(times, centers, axis=0, bc_type='clamped')
        reset_centers, lift_centers = centers[0], centers[-1]
        scene.reset(pose, reset_centers)
    start_mode = 'at_targets' if approach is None else 'from_approach'
    observer = DotLiftObserver(m, d, targets, vertices, start_mode=start_mode, pad_points_local_m=-s.radius_m*normals,
                               torsional=torsion_m > 0.)
    if fingerprint != observer.source["physical_object_sha256"]:
        raise ValueError("The probe scene differs from the prepared object's collision geometry, mass or support")
    initial_gaps = [gap(slot) for slot in range(scene.count)]
    frame_ids = targets.get("source_frame_ids_per_finger")
    frames = (dict(source_frame_id=int(targets["source_frame_id"])) if frame_ids is None
              else dict(source_frame_ids_per_finger=frame_ids.tolist()))
    if frame_ids is not None or approach is not None:
        table_gaps = [mujoco.mj_geomDistance(m, d, observer.table, probe, 1., None) for probe in tips]
        a, b = np.triu_indices(scene.count, k=1)
        probe_gaps = np.linalg.norm(reset_centers[a] - reset_centers[b], axis=1) - 2 * s.radius_m
        if min(min(initial_gaps), min(table_gaps), probe_gaps.min()) < -1e-5:
            raise ValueError('Probe reset overlaps the object, table or another probe')
        if approach is not None and min(initial_gaps) <= 0.:
            raise ValueError('Approach probes must start clear of the object')
    if check_inputs:
        print(f"{targets['hand']} {frames}, {start_mode}, ordered probe sites {targets['finger_names'].tolist()}")
        print("Initial sphere-to-collider signed distances (mm):", np.round(1000*np.array(initial_gaps), 4))
        if probe_alignment_m > 0.:
            print("Initial outward probe alignment (mm):", np.round(1000*offsets, 4))
        if approach is not None:
            terminal_error = np.linalg.norm(lift_centers - s.radius_m * normals - surface, axis=1)
            print('Approach end pad-to-dot distances (mm):', np.round(1000*terminal_error, 3))
        return

    if output is None:
        output_root.mkdir(parents=True, exist_ok=True)
        out = Path(mkdtemp(prefix="at_targets_", dir=output_root))
    else:
        out = output
        out.mkdir(parents=True, exist_ok=False)
    print(f"Output: {out.resolve()}", flush=True)
    dt = float(m.opt.timestep)
    vel = np.array([[m.joint(f"tip_{i}_{axis}").dofadr[0] for axis in "xyz"] for i in range(scene.count)])
    trace = {}
    def record(phase, goal):
        reading = observer.observe(phase)
        bottom = float((vertices @ d.xmat[observer.obj].reshape(3, 3)[2]).min() + d.xpos[observer.obj, 2]
                       - d.geom_xpos[observer.table, 2])
        values = dict(object_position_world_m=d.xpos[observer.obj], object_rotation_world=d.xmat[observer.obj].reshape(3,3),
                      probe_centers_world_m=d.qpos[scene.q], probe_goal_world_m=goal, motor_force_world_n=d.ctrl.reshape(-1,3),
                      contact_force_on_object_world_n=reading.forces, assigned_load_n=reading.precise_loads,
                      contact_moment_on_object_world_nm=reading.wrench[3:],
                      assigned_upward_n=reading.precise_upward, table_normal_n=reading.table_force,
                      probe_table_load_n=reading.tip_table, probe_probe_load_n=reading.tip_tip,
                      contact_error_m=reading.errors, normal_load_n=reading.loads, qpos=d.qpos, qvel=d.qvel,
                      object_bottom_clearance_m=bottom, object_bottom_rise_m=bottom-observer.bottom0)
        for k, value in values.items():
            trace.setdefault(k, []).append(np.array(value, copy=True))
        return reading

    reading = record("settle", reset_centers)
    lift_enabled = False
    lift_start_support = None
    # Hold the same squeeze on an unseated attempt so the trace covers the full time interval.
    depth = s.preload_n / s.stiffness_n_m
    phases = [("settle", s.settle_s), ("squeeze", s.squeeze_s), ("lift", s.lift_s), ("hold", s.hold_s)]
    if approach is not None:
        phases.insert(1, ('approach', float(approach.x[-1])))
    for phase, duration in phases:
        if phase == "lift":
            c = observer.criteria
            pre_lift_end = len(observer.times)
            lift_start_support = observer.evidence.support_source(reading.table_force, reading.precise_upward)
            lift_enabled = bool(observer.evidence.seated and lift_start_support
                                and (reading.precise_loads >= c.contact_threshold_n).all()
                                and max(reading.tip_table.max(), reading.tip_tip.max()) < c.contact_threshold_n)
        active_phase = "squeeze" if phase in ("lift", "hold") and not lift_enabled else phase
        nsteps = max(1, int(np.ceil(duration/dt - 1e-10)))
        for k in range(1, nsteps + 1):
            amount, rate = smooth(k*dt, nsteps*dt)
            squeeze, squeeze_rate = (0., 0.) if phase in ('settle', 'approach') else (1., 0.)
            if phase == "squeeze":
                squeeze, squeeze_rate = amount, rate
            goal = (reset_centers if phase == 'settle' else lift_centers).copy()
            goal_vel = np.zeros_like(goal)
            if phase == 'approach':
                path_time = duration * k / nsteps
                goal = approach(path_time)
                goal_vel = approach(path_time, 1) * (duration / (nsteps * dt))
            if normal_force_targets_n is None:
                goal -= squeeze * depth * normals
                goal_vel -= squeeze_rate * depth * normals
            if lift_enabled:
                goal[:, 2] += s.commanded_lift_m * (amount if phase == "lift" else 1.)
                goal_vel[:, 2] += s.commanded_lift_m * (rate if phase == "lift" else 0.)
            velocity = d.qvel[vel]
            servo = s.stiffness_n_m * (goal - d.qpos[scene.q]) + s.damping_ns_m * (goal_vel - velocity)
            if normal_force_targets_n is not None and active_phase not in ('settle', 'approach'):
                rotation = d.xmat[observer.obj].reshape(3, 3)
                inward = -targets['normal_object'] @ rotation.T
                # Track the lift trajectory tangentially. Only force feedback and damping act along the mesh normal.
                servo -= np.sum(servo * inward, axis=1, keepdims=True) * inward
                reference = squeeze * normal_force_targets_n
                measured = np.sum(reading.forces * inward, axis=1)
                correction = .30 * np.clip(reference - measured, -reference, reference)
                relative = damping_velocity(
                    normal_damping if lift_enabled else "absolute", velocity, goal_vel,
                    d.qvel[:6], rotation, targets["point_object"],
                )
                damping = s.damping_ns_m * np.sum(relative * inward, axis=1)
                servo += (reference + correction - damping)[:, None] * inward
            scene.step(servo - s.probe_mass_kg * m.opt.gravity)
            reading = record(active_phase, goal)

    report = observer.evidence.report()
    outcome = "held" if report["success"] else ("lost_or_insufficient_hold" if lift_enabled else "not_seated_at_lift")
    save_npz(out / "episode.npz", dict(trace, time_s=observer.times, phase=observer.phases,
             fingertip_points_world_m=observer.centers, initial_object_pose_world=pose, target_dot_world_m_at_reset=surface,
             start_mode=start_mode, dot_success=report["success"], **observer.source))
    contact_onset = {}
    for label, field in (('any_object_contact_s', 'normal_load_n'), ('assigned_contact_s', 'assigned_load_n')):
        loaded = np.asarray(trace[field][:pre_lift_end]) >= observer.criteria.contact_threshold_n
        onset = {}
        for finger, samples in zip(targets['finger_names'], loaded.T):
            rows = np.flatnonzero(samples)
            onset[str(finger)] = observer.times[int(rows[0])] if len(rows) else None
        contact_onset[label] = onset
    matched = np.asarray(trace['assigned_load_n'][:pre_lift_end])
    pre_lift = dict(contact_onset, peak_matched_count=int((matched >= observer.criteria.contact_threshold_n).sum(axis=1).max()),
                    final_matched_loads_n=matched[-1].tolist(),
                    peak_probe_table_load_n=float(np.max(trace['probe_table_load_n'][:pre_lift_end])),
                    peak_probe_probe_load_n=float(np.max(trace['probe_probe_load_n'][:pre_lift_end])))
    summary = dict(report, result=outcome, lift_command_started=lift_enabled, lift_start_support=lift_start_support,
                   pre_lift_contacts=pre_lift,
                   controller=asdict(s),
                   criteria=asdict(observer.criteria), scene_sha256=digest(xml), physical_object_sha256=fingerprint,
                   initial_sphere_to_object_signed_gap_m=initial_gaps, initial_bottom_clearance_m=observer.bottom0,
                   targets_sha256=digest(target_path if target_path is not None else case / "targets.npz"), **frames,
                   scene=str(xml.resolve()),
                   hand=str(targets["hand"]), timestep_s=dt, sample_count=len(observer.times), duration_s=float(d.time),
                   source=str(source.resolve()), case=str(case.resolve()), initial_pose=str(pose_path.resolve()),
                   initial_pose_sha256=digest(pose_path))
    if torsion_m:
        summary['controller']['torsion_m'] = torsion_m
    if normal_damping != "absolute":
        summary["controller"]["normal_damping"] = normal_damping
    if approach is not None:
        summary['approach'] = dict(duration_s=float(approach.x[-1]), endpoint_aligned=align_approach_endpoint,
                                   initial_probe_centers_world_m=reset_centers.tolist(),
                                   terminal_probe_centers_world_m=lift_centers.tolist(),
                                   nominal_pad_to_dot_m=np.linalg.norm(lift_centers - s.radius_m * normals - surface, axis=1).tolist())
    if normal_force_targets_n is not None:
        summary['controller'].pop('preload_n')
        summary['controller']['mesh_normal_force_targets_n'] = normal_force_targets_n.tolist()
    if probe_alignment_m > 0.:
        summary["initial_probe_outward_offsets_m"] = offsets.tolist()
    with (out / "summary.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"{outcome}; success={report['success']}, final hold={report['final_hold_s']:.3f} s")
