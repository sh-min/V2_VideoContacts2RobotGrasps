"""Settle the free object and plan closure from a mesh-clear wrist pose."""
from dataclasses import replace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ..stage05_lift import LiftCriteria
from ..stage06_robot_hand.dot_recording import set_free
from ..stage06_robot_hand.measurements import native_contact_layout
from ..stage06_robot_hand.surface_guard import SurfaceGuard
from .surface_fit import ContactGeometry, pad_centers


def body_pose(data, body):
    pose = np.eye(4)
    pose[:3, :3] = data.xmat[body].reshape(3, 3)
    pose[:3, 3] = data.xpos[body]
    return pose


def register_on_support(model, hand, object_pose, wrist, controls, *, duration=2.,
                        support_geoms=None, settled_for_s=0., speed_limits=None):
    """Let the free object settle without the hand, then keep the same object-relative grasp."""
    data = mujoco.MjData(model)
    remote_wrist = wrist.copy()
    remote_wrist[0, 3] += 1.
    set_free(model, data, "robot_free", remote_wrist)
    set_free(model, data, "object_free", object_pose)
    hand_joints = [int(model.joint(name).qposadr[0]) for name in hand.joint_names]
    data.qpos[hand_joints] = hand.controls_to_qpos(controls)
    data.ctrl[:] = controls
    mujoco.mj_forward(model, data)
    dt = float(model.opt.timestep)
    object_body = model.body("object").id
    joint = model.joint('object_free')
    object_qpos = slice(int(joint.qposadr[0]), int(joint.qposadr[0]) + 7)
    object_velocity = slice(int(joint.dofadr[0]), int(joint.dofadr[0]) + 6)
    required_steps = int(np.ceil(settled_for_s / dt))
    stable_steps = 0
    if required_steps and support_geoms is None:
        raise ValueError('Supply the object and table geoms when requesting stationary support')
    if speed_limits is not None and (not required_steps or len(speed_limits) != 2
                                     or not np.isfinite(speed_limits).all() or min(speed_limits) <= 0):
        raise ValueError('Expected positive linear and angular speed limits for stationary support')
    support_pair = frozenset(support_geoms) if support_geoms is not None else None
    radius = float(model.geom_rbound[support_geoms[0]]) if required_steps else 0.
    min_orientation_similarity = np.cos(np.deg2rad(.8) / 2.)
    wrench = np.empty(6)
    support_threshold = LiftCriteria().support_threshold_n
    pose_reference = best_pose = None
    best_speed = np.inf
    for _ in range(round(duration / dt)):
        mujoco.mj_step(model, data)
        if required_steps:
            load = 0.
            for i, contact in enumerate(data.contact[:data.ncon]):
                if {contact.geom1, contact.geom2} == support_pair:
                    mujoco.mj_contactForce(model, data, i, wrench)
                    load += max(0., float(wrench[0]))
            velocity = data.qvel[object_velocity]
            linear, angular = np.linalg.norm(velocity[:3]), np.linalg.norm(velocity[3:])
            if speed_limits is not None and not np.isfinite([load, linear, angular]).all():
                raise FloatingPointError('Non-finite support force or object velocity')
            too_fast = speed_limits is not None and (linear > speed_limits[0] or angular > speed_limits[1])
            if load < support_threshold or too_fast:
                pose_reference, stable_steps = None, 0
                continue
            current = data.qpos[object_qpos]
            if (pose_reference is None or np.linalg.norm(current[:3] - pose_reference[:3]) > .0005
                    or abs(current[3:] @ pose_reference[3:]) < min_orientation_similarity):
                pose_reference, stable_steps, best_speed = current.copy(), 0, np.inf
            stable_steps += 1
            speed = linear + radius * angular
            if speed < best_speed:
                best_pose, best_speed = current.copy(), speed
                best_rates = float(linear), float(angular)
            if stable_steps >= required_steps:
                data.qpos[object_qpos] = best_pose
                data.qvel[object_velocity] = 0.
                break
    mujoco.mj_forward(model, data)
    completed = stable_steps >= required_steps if required_steps else np.isclose(data.time, duration)
    if not completed or not np.isfinite(data.qpos).all():
        raise RuntimeError("Failed to settle the free object on the table")
    rested = body_pose(data, object_body)
    shift = rested @ np.linalg.inv(object_pose)
    rotation_deg = Rotation.from_matrix(shift[:3, :3]).magnitude() * (180. / np.pi)
    report = dict(
        settle_s=float(data.time), object_pose_world_before=object_pose.tolist(),
        translation_m=float(np.linalg.norm(rested[:3, 3] - object_pose[:3, 3])),
        rotation_deg=float(rotation_deg),
    )
    if speed_limits is not None:
        report.update(linear_m_s=best_rates[0], angular_rad_s=best_rates[1])
    return rested, shift @ wrist, report


def opening_command(binding, wrist, controls, normal_world):
    """Move each native digit a small amount outward from its own assigned surface."""
    hand = binding.hand
    lo, hi = hand.control_bounds.T
    opened = controls.copy()
    joint_ids = {name: i for i, name in enumerate(hand.joint_names)}
    groups = {group["id"]: group for group in hand.entry["finger_groups"]}
    for slot, finger in enumerate(binding.finger_names):
        joints = [joint_ids[j] for j in groups[finger]["joint_names"]]
        ids = np.flatnonzero(np.any(np.abs(hand.control_inverse[joints]) > 1e-8, axis=0))
        gradient = np.empty(len(ids))
        for k, actuator in enumerate(ids):
            low, high = controls.copy(), controls.copy()
            low[actuator] = max(lo[actuator], low[actuator] - .03)
            high[actuator] = min(hi[actuator], high[actuator] + .03)
            motion = pad_centers(binding, wrist, high)[slot] - pad_centers(binding, wrist, low)[slot]
            gradient[k] = motion @ normal_world[slot] / (high[actuator] - low[actuator])
        gradient[(controls[ids] <= lo[ids] + 1e-6) & (gradient < 0.)] = 0.
        gradient[(controls[ids] >= hi[ids] - 1e-6) & (gradient > 0.)] = 0.
        scale = max(np.linalg.norm(gradient), 1e-9)
        opened[ids] = np.clip(controls[ids] + .16 * gradient / scale, lo[ids], hi[ids])
    return opened


def plan_open_closure(grasp, initial, margin):
    """Check a local closing motion above the table with the assigned dots fixed on the object."""
    model, binding = grasp.model, grasp.binding
    _, _, object_geom, table, _, _ = native_contact_layout(model, binding)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    pose, wrist = grasp.object_pose.copy(), initial.wrist.copy()
    bottom = (grasp.vertices @ pose[2, :3]).min() + pose[2, 3]
    shift_z = float(data.geom_xpos[table, 2] - bottom)
    pose[2, 3] += shift_z
    wrist[2, 3] += shift_z
    pose, wrist, registration = register_on_support(model, binding.hand, pose, wrist, initial.controls, duration=8.,
                                                    support_geoms=(object_geom, table), settled_for_s=.60)
    print(f'물체 정착 {registration["settle_s"]:.3f} s · 이동 {1000. * registration["translation_m"]:.2f} mm · '
          f'회전 {registration["rotation_deg"]:.2f}°', flush=True)
    grasp = replace(grasp, object_pose=pose)
    initial = replace(initial, wrist=wrist)
    geometry = ContactGeometry(model, binding, pose, grasp.points, grasp.normals)
    closed = initial.controls
    opened = opening_command(binding, wrist, closed, geometry.normals)
    # The native force regulator accepts commands within eight degrees of the contact posture.
    delta = np.clip(opened - closed, -np.deg2rad(8.), np.deg2rad(8.))
    for scale in (1., .75, .5, .25):
        candidate = closed + scale * delta
        readings = [geometry.measure(wrist, control, allow_pad_contact=True, check_targets=False)
                    for control in np.linspace(candidate, closed, 21)]
        minimum = min(float(min(item.gaps.min(), item.pad_gaps.min())) for item in readings)
        geometry.measure(wrist, candidate, allow_pad_contact=True, check_targets=False)
        mujoco.mj_fwdPosition(model, geometry.data)
        probe = SurfaceGuard(binding, candidate, margin, 1., allow_pad_touch=True)
        start_gaps = probe.observe(model, geometry.data, measure_loads=False)['pad_gaps_m']
        if minimum >= 0. and np.all(start_gaps > margin):
            report = dict(start_pad_gaps_mm=(1000. * start_gaps).tolist(), table_registration_mm=1000. * shift_z,
                          support_registration=registration, minimum_closure_gap_mm=1000. * minimum)
            print(f'벌린 시작 자세에서 패드 간격 {np.round(1000. * start_gaps, 3).tolist()} mm', flush=True)
            return grasp, initial, (candidate, report)
    raise ValueError('Could not open every assigned finger along a mesh-clear closing path with the fixed wrist')
