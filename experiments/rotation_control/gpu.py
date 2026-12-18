"""Three GPU worlds with one shared launch state and no host feedback inside the loop."""

import mujoco_warp as mw
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from experiments.online_force import paired
from experiments.settle_first.isolated import poses
from video_grasps.gpu_lift import dot
from video_grasps.gpu_lift import kernels as k
from video_grasps.gpu_lift.force_qp import ForceSettings
from video_grasps.stage05_lift import LiftCriteria
from video_grasps.stage05_lift.normal_lift import NORMAL_DAMPING, Settings

from . import ARMS, MU, Gains, control


def rollout(case, initial, settled, lever):
    """Use the same absolute time, support history and original height reference across arms."""
    s, criteria = Settings(), LiftCriteria()
    scene, init, kinds = dot.prepare(case, s)
    mask = paired.set_contact_friction(scene, kinds, MU)
    m = scene.model
    obj = m.body("object").id
    dt = m.opt.timestep
    timeline, phases, gate = dot.schedule(s, dt)
    first = phases.index("squeeze") - 1
    if (first, gate) != (150, 375) or not np.isclose(dt, 0.002) or not np.isfinite(lever) or lever <= 0:
        raise ValueError("Invalid Q timeline or lever scale")
    limits = ForceSettings()
    gains = Gains()
    arms = ARMS
    if (
        initial.shape != (case.n,)
        or not np.isfinite(initial).all()
        or (initial < limits.min_normal_n - 1e-7).any()
        or (initial > limits.max_normal_n + 1e-7).any()
    ):
        raise ValueError("Invalid frozen Q loads")
    commands = np.repeat(initial[None], len(arms), axis=0)
    n, frames, worlds = case.n, len(timeline), len(arms)
    weight = float(-m.body_subtreemass[obj] * m.opt.gravity[2])
    table_z = float(scene.data.geom_xpos[m.geom("support_surface").id, 2])
    gpu = mw.put_model(m)
    if not np.array_equal(gpu.pair_friction.numpy().reshape(-1, 5), m.pair_friction.astype(np.float32)):
        raise ValueError("Changed friction on GPU")
    nc, nj = dot._contact_capacity(int(np.count_nonzero(kinds == -2)), n, m.opt.cone)
    dev = mw.put_data(m, scene.data, nworld=worlds, nconmax=nc, njmax=nj)
    c = dev.contact

    def replicate(x):
        return np.repeat(np.asarray(x)[None], worlds, axis=0).astype(np.float32)

    def vectors(x):
        return wp.array(replicate(x), dtype=wp.vec3)

    def flags():
        return wp.zeros(worlds, dtype=int)

    def history():
        return wp.zeros((worlds, frames, n), dtype=wp.vec3)

    state = scene.data.qpos.copy()
    velocity = scene.data.qvel.copy()
    warm = scene.data.qacc_warmstart.copy()
    history_free, accel = settled
    if len(history_free) != first + 1 or not np.allclose(
        poses(history_free[-1:])[0], case.pose, rtol=0, atol=1e-7
    ):
        raise ValueError("Unexpected settled state")
    state[:7] = history_free[-1, :7]
    velocity[:6] = history_free[-1, 7:13]
    warm[:6] = accel
    warm[6:] = 0.0
    dev.qpos.assign(replicate(state))
    dev.qvel.assign(replicate(velocity))
    dev.qacc_warmstart.assign(replicate(warm))
    dev.time.assign(np.full(worlds, first * dt, dtype=np.float32))
    tick = wp.full(1, first, dtype=int)
    start, launch, overflow = flags(), flags(), flags()
    trigger = wp.full(worlds, gate, dtype=int)
    forces, torque, patches, inward, actual, motor = [history() for _ in range(6)]
    loads = wp.zeros((worlds, frames, n), dtype=float)
    matched = wp.zeros_like(loads)
    conditions = wp.zeros((worlds, frames * (n + 1)), dtype=wp.vec3)
    positions = wp.zeros((worlds, frames), dtype=wp.vec3)
    rotations = wp.zeros((worlds, frames), dtype=wp.mat33)
    ids = wp.array(np.arange(dev.naconmax, dtype=np.int32), dtype=int)
    local = wp.empty(dev.naconmax, dtype=wp.spatial_vector)
    types = wp.array(kinds, dtype=int)
    anchors = vectors(case.targets["point_object"])
    normals = vectors(case.targets["normal_object"])
    reference = commands.astype(np.float32)
    targets = wp.array(reference, dtype=float)
    schedule = wp.array(timeline, dtype=wp.vec3)
    centers = vectors(init)
    servo = [
        tick,
        schedule,
        launch,
        trigger,
        gate,
        targets,
        centers,
        normals,
        anchors,
        NORMAL_DAMPING["lift"],
        obj,
        7,
        6,
        s.stiffness_n_m,
        s.damping_ns_m,
        s.force_limit_n,
        wp.vec3(*(-s.probe_mass_kg * m.opt.gravity)),
        dev.xmat,
        dev.qpos,
        dev.qvel,
        forces,
        dev.ctrl,
    ]
    # Reconstruct the actual prefix. No probe existed until "first".
    prefix = poses(history_free)
    positions[:, :first].assign(replicate(prefix[:first, :3, 3]))
    rotations[:, :first].assign(replicate(prefix[:first, :3, :3]))
    support = np.zeros((first, 3), dtype=np.float32)
    support[:, 0] = history_free[:first, 13]
    conditions[:, :first].assign(replicate(support))
    if (support[:, 0] >= criteria.support_threshold_n).any():
        start.fill_(1)

    observe = [
        tick,
        types,
        n,
        obj,
        anchors,
        criteria.contact_tolerance_m,
        dev.nacon,
        dev.ncollision,
        dev.nefc,
        dev.njmax,
        c.worldid,
        c.geom,
        c.pos,
        c.frame,
        local,
        dev.xpos,
        dev.xmat,
        dev.xipos,
        torque,
        positions,
        rotations,
        forces,
        loads,
        matched,
        conditions,
        overflow,
    ]
    seat = [
        tick,
        n,
        frames,
        conditions,
        matched,
        criteria.contact_threshold_n,
        criteria.support_threshold_n,
        max(weight - criteria.support_threshold_n, weight * criteria.min_upward_weight_fraction),
        gate,
        start,
        launch,
        gate,
        0,
        flags(),
        trigger,
    ]
    snapshot = [
        tick,
        types,
        dev.nacon,
        c.worldid,
        c.geom,
        c.pos,
        c.frame,
        local,
        dev.qpos,
        dev.ctrl,
        actual,
        motor,
        patches,
        inward,
    ]

    def measure():
        mw.forward(gpu, dev)
        mw.contact_force(gpu, dev, ids, False, local)
        wp.launch(k.observe, dim=(worlds, n), inputs=observe)
        wp.launch(k.summarize, dim=worlds, inputs=seat)
        wp.launch(paired.sample, dim=(worlds, n), inputs=snapshot)

    # Reconstruct the body inertia in object axes, including MuJoCo's
    # principal-axis quaternion. Scale gains using the actual object inertia.
    principal = Rotation.from_quat(m.body_iquat[obj][[1, 2, 3, 0]]).as_matrix()
    inertia = principal @ np.diag(m.body_inertia[obj]) @ principal.T
    mass = float(m.body_subtreemass[obj])
    period = gains.steps_per_plan
    ticks = np.arange(gate, frames - 1, period)
    elapsed = (ticks - gate) * dt
    accel = np.where(
        elapsed < s.lift_s, 6 * s.commanded_lift_m * (1 - 2 * elapsed / s.lift_s) / s.lift_s**2, 0.0
    )
    upward = weight + mass * accel
    solution = wp.zeros((worlds, len(ticks), n), dtype=wp.vec3)
    requested = wp.array(np.repeat(reference[:, None, :], len(ticks), axis=1), dtype=float)
    moments, omega, err_f, err_t = [wp.zeros((worlds, len(ticks)), dtype=wp.vec3) for _ in range(4)]
    corrections = history()
    planner = [
        tick,
        gate,
        period,
        n,
        gains.iterations,
        launch,
        weight,
        lever,
        dt,
        gains.normal_rate_n_s,
        limits.min_normal_n,
        limits.max_normal_n,
        limits.friction,
        criteria.contact_threshold_n,
        wp.vec3(*m.body_ipos[obj]),
        wp.mat33(*inertia.ravel()),
        wp.array(upward, dtype=float),
        positions,
        rotations,
        dev.qvel,
        forces,
        loads,
        patches,
        inward,
        wp.array(reference, dtype=float),
        targets,
        solution,
        requested,
        moments,
        omega,
        err_f,
        err_t,
    ]
    tangent = [
        tick,
        gate,
        period,
        launch,
        s.force_limit_n,
        dt * gains.tangent_rate_n_s,
        criteria.contact_threshold_n,
        loads,
        inward,
        forces,
        solution,
        dev.ctrl,
        corrections,
    ]
    measure()
    with wp.ScopedCapture() as graph:
        wp.launch(k.advance, dim=1, inputs=[tick])
        wp.launch(control.plan, dim=worlds - 1, inputs=planner)
        wp.launch(k.servo, dim=(worlds, n), inputs=servo)
        wp.launch(control.follow_tangent, dim=n, inputs=tangent)
        mw.step(gpu, dev)
        wp.launch(
            k.check_capacity,
            dim=worlds,
            inputs=[dev.nacon, dev.ncollision, dev.nefc, dev.naconmax, dev.njmax, overflow],
        )
        measure()
    for _ in range(first + 1, gate + 1):
        wp.capture_launch(graph.graph)
    # Numerical ordering can shift the squeeze. Branch at the last measured Q
    # observation, after the original support/contact gate and before feedback.
    for field in (
        dev.qpos,
        dev.qvel,
        dev.qacc_warmstart,
        dev.ctrl,
        dev.xmat,
        start,
        launch,
        trigger,
        forces,
        torque,
        patches,
        inward,
        actual,
        motor,
        positions,
        rotations,
        loads,
        matched,
        conditions,
    ):
        for w in range(1, worlds):
            wp.copy(field[w : w + 1], field[0:1])
    for _ in range(gate + 1, frames):
        wp.capture_launch(graph.graph)
    wp.synchronize_device()
    if (
        tick.numpy()[0] != frames - 1
        or overflow.numpy().any()
        or not np.allclose(dev.time.numpy(), (frames - 1) * dt, atol=0.0003)
    ):
        raise RuntimeError("Incomplete CUDA run or overflow")
    bottom = wp.full((worlds, frames), 1.0e20, dtype=float)
    wp.launch(
        k.clearance,
        dim=(worlds, frames, (len(case.vertices) + 63) // 64),
        inputs=[wp.array(case.vertices, dtype=wp.vec3), positions, rotations, table_z, bottom],
    )
    batch = {
        "arms": np.array(arms),
        "sample_index": ticks,
        "required_up_n": upward,
        "lever_scale_m": np.array(lever),
        "inertia_body": inertia,
        "com_body": m.body_ipos[obj].copy(),
        "desired_torque_nm": moments.numpy(),
        "omega_world_rad_s": omega.numpy(),
        "solution_n": solution.numpy(),
        "setpoint_n": requested.numpy(),
        "allocation_force_residual_n": err_f.numpy(),
        "allocation_torque_residual_nm": err_t.numpy(),
        "tangent_correction_n": corrections.numpy(),
        "time_s": np.arange(frames) * dt,
        "phases": np.array(phases),
        "weight_n": np.array(weight),
        "initial_loads_n": commands,
        "finger_names": case.targets["finger_names"],
        "lift": launch.numpy(),
        "bottom": bottom.numpy(),
        "conditions": conditions.numpy()[:, :frames],
        "position": positions.numpy(),
        "rotation": rotations.numpy(),
        "normal": loads.numpy(),
        "matched": matched.numpy(),
        "forces": forces.numpy(),
        "torque": torque.numpy().sum(axis=2),
        "probe_centers": actual.numpy(),
        "motor_world_n": motor.numpy(),
        "contact_centers": patches.numpy(),
        "contact_inward": inward.numpy(),
        "dot_present": np.broadcast_to(np.arange(frames) >= first, (worlds, frames)).copy(),
        "insert_index": np.full(worlds, first),
        "insert_qvel": replicate(velocity),
        "goal_at_insertion": replicate(init),
        "dot_object_mu": np.array(MU),
        "dot_object_pair_friction": m.pair_friction[mask],
    }
    if dot._invalid({name: value for name, value in batch.items() if value.dtype.kind not in "US"}):
        raise RuntimeError("Invalid trajectory")
    if (
        not np.allclose(batch["probe_centers"][:, first], init, atol=1e-6, rtol=0)
        or not np.allclose(batch["position"][:, first], case.pose[:3, 3], atol=1e-6, rtol=0)
        or not np.allclose(batch["rotation"][:, first], case.pose[:3, :3], atol=1e-6, rtol=0)
        or np.linalg.norm(batch["motor_world_n"], axis=-1).max() > s.force_limit_n + 1e-5
    ):
        raise RuntimeError("Changed pose, sites or motor limit")
    validate(batch, gate, dt, limits, gains)
    return batch


def validate(b, gate, dt, limits, gains):
    """Fail the trial instead of silently accepting different constraints."""
    idx = b["sample_index"]
    if not (b["lift"] == b["lift"][0]).all():
        raise ValueError("Unequal launch decision")
    for key in ("position", "rotation", "normal", "matched", "probe_centers", "forces"):
        if not (b[key][:, : gate + 1] == b[key][0, : gate + 1]).all():
            raise ValueError("Mismatched pre-lift evidence")
    cmd = b["setpoint_n"]
    ref = b["initial_loads_n"]
    extra = b["tangent_correction_n"]
    plan = b["solution_n"]
    tol = 1.0e-5
    moment_cap = gains.max_moment_ratio * b["weight_n"] * b["lever_scale_m"]
    if (
        extra[:2].any()
        or extra[:, : gate + 1].any()
        or plan[0].any()
        or b["desired_torque_nm"][0].any()
        or np.linalg.norm(b["desired_torque_nm"], axis=-1).max() > moment_cap + tol
        or not np.allclose(cmd[0], ref[0], rtol=0, atol=tol)
        or np.linalg.norm(extra, axis=-1).max() > gains.tangent_limit_n + tol
    ):
        raise ValueError("Wrong arm, timing, moment or tangential limit")
    if not b["lift"][0]:
        if plan.any() or extra.any() or b["desired_torque_nm"].any():
            raise ValueError("Feedback without launch")
        return
    step = np.diff(cmd, axis=1, prepend=ref[:, None, :])
    if (
        cmd.min() < limits.min_normal_n - tol
        or cmd.max() > limits.max_normal_n + tol
        or abs(step).max() > gains.normal_rate_n_s * gains.steps_per_plan * dt + tol
        or not np.allclose(cmd.sum(2), ref.sum(1)[:, None], atol=tol, rtol=0)
    ):
        raise ValueError("Normal force budget or slew rate exceeded")
    axes = b["contact_inward"][1:, idx]
    active = (b["normal"][1:, idx] >= LiftCriteria().contact_threshold_n) & (
        np.linalg.norm(axes, axis=-1) > 0.99
    )
    normal = np.sum(axes * plan[1:], axis=-1)
    tangential = np.linalg.norm(plan[1:] - normal[..., None] * axes, axis=-1)
    if (
        plan[1:][~active].any()
        or (np.abs(step[1:][~active]) > tol).any()
        or not np.allclose(normal[active], cmd[1:][active], rtol=0, atol=tol)
        or (tangential > limits.friction * normal + tol).any()
    ):
        raise ValueError("Invalid active set or friction cone")
    # S uses the prior sample's contact plane and immediately drops the
    # correction when the contact disappears, even between planning ticks.
    prev_axis = b["contact_inward"][2, :-1]
    prev_extra = extra[2, :-1]
    projected = prev_extra - (prev_extra * prev_axis).sum(-1, keepdims=True) * prev_axis
    current = extra[2, 1:]
    applied = np.linalg.norm(current, axis=-1) > 0
    if (
        (b["normal"][2, :-1][applied] < LiftCriteria().contact_threshold_n).any()
        or np.abs((current * prev_axis).sum(-1)).max() > tol
        or (np.linalg.norm((current - projected)[applied], axis=-1) > gains.tangent_rate_n_s * dt + tol).any()
    ):
        raise ValueError("Invalid tangential correction")
