"""Four synchronized GPU worlds. Only the pre-lift squeeze controller varies."""

import mujoco_warp as mw
import numpy as np
import warp as wp

from experiments.online_force import paired
from video_grasps.gpu_lift import dot
from video_grasps.gpu_lift import kernels as k
from video_grasps.stage05_lift import LiftCriteria
from video_grasps.stage05_lift.normal_lift import NORMAL_DAMPING, Settings

from . import ARMS, MU, SPEED_M_S


@wp.kernel
def approach(
    tick: wp.array(dtype=int),
    timeline: wp.array(dtype=wp.vec3),
    lift: wp.array(dtype=int),
    start: int,
    gate: int,
    threshold: float,
    step_m: float,
    cap: float,
    kp: float,
    local: wp.array2d(dtype=wp.vec3),
    normals: wp.array2d(dtype=wp.vec3),
    positions: wp.array2d(dtype=wp.vec3),
    rotations: wp.array2d(dtype=wp.mat33),
    actual: wp.array3d(dtype=wp.vec3),
    loads: wp.array3d(dtype=float),
    centers: wp.array2d(dtype=wp.vec3),
    goals: wp.array3d(dtype=wp.vec3),
    extra: wp.array3d(dtype=wp.vec3),
):
    w, i = wp.tid()
    t = tick[0]
    if t == 1:
        goals[w, 0, i] = centers[w, i]
    if start <= t <= gate and w != 0:
        # Use t-1 throughout. Retain the original radius and signed surface offsets.
        R = rotations[w, t - 1]
        target = positions[w, t - 1] + R * local[w, i]
        gain = wp.clamp(1.0 - loads[w, t - 1, i] / threshold, 0.0, 1.0)
        if w == 1 or w == 3:
            # During squeeze the G servo uses only the tangential part of this goal.
            step = target - centers[w, i]
            centers[w, i] = (
                centers[w, i] + gain * wp.min(1.0, step_m / wp.max(wp.length(step), 1.0e-12)) * step
            )
        if w == 2 or w == 3:
            # Restore the missing normal position term while unloaded. A signed
            # correction also opposes passing the intended point after a miss.
            axis = R * normals[w, i]
            error = wp.dot(target - actual[w, t - 1, i], axis)
            extra[w, t, i] = gain * wp.clamp(kp * error, -cap, cap) * axis
    # The adapted world reference freezes at the gate. No rotation following in lift.
    goals[w, t, i] = centers[w, i] + wp.vec3(0.0, 0.0, float(lift[w]) * timeline[t][1])


@wp.kernel
def apply_gap(
    tick: wp.array(dtype=int),
    extra: wp.array3d(dtype=wp.vec3),
    commands: wp.array2d(dtype=float),
    limit: float,
):
    w, i = wp.tid()
    addition = extra[w, tick[0], i]
    if wp.dot(addition, addition) == 0.0:
        return
    j = 3 * i
    v = wp.vec3(commands[w, j], commands[w, j + 1], commands[w, j + 2]) + addition
    v *= wp.min(1.0, limit / wp.max(wp.length(v), 1.0e-12))
    commands[w, j] = v[0]
    commands[w, j + 1] = v[1]
    commands[w, j + 2] = v[2]


def rollout(case):
    s, criteria = Settings(), LiftCriteria()
    scene, init, kinds = dot.prepare(case, s)
    mask = paired.set_contact_friction(scene, kinds, MU)
    m = scene.model
    obj = m.body("object").id
    dt = m.opt.timestep
    timeline, phases, gate = dot.schedule(s, dt)
    first = phases.index("squeeze")
    n, frames, worlds = case.n, len(timeline), len(ARMS)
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

    dev.qpos.assign(replicate(scene.data.qpos))
    dev.qacc_warmstart.assign(replicate(scene.data.qacc_warmstart))
    tick = wp.zeros(1, dtype=int)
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
    reference = replicate(case.loads[0])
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

    measure()
    goals = history()
    extra = history()
    local_targets = vectors(
        case.targets["point_object"] + (s.radius_m + case.offsets[:, None]) * case.targets["normal_object"]
    )
    control = [
        tick,
        schedule,
        launch,
        first,
        gate,
        criteria.contact_threshold_n,
        SPEED_M_S * dt,
        s.damping_ns_m * SPEED_M_S,
        s.stiffness_n_m,
        local_targets,
        normals,
        positions,
        rotations,
        actual,
        loads,
        centers,
        goals,
        extra,
    ]
    with wp.ScopedCapture() as graph:
        wp.launch(k.advance, dim=1, inputs=[tick])
        wp.launch(approach, dim=(worlds, n), inputs=control)
        wp.launch(k.servo, dim=(worlds, n), inputs=servo)
        wp.launch(apply_gap, dim=(worlds, n), inputs=[tick, extra, dev.ctrl, s.force_limit_n])
        mw.step(gpu, dev)
        wp.launch(
            k.check_capacity,
            dim=worlds,
            inputs=[dev.nacon, dev.ncollision, dev.nefc, dev.naconmax, dev.njmax, overflow],
        )
        measure()
    for t in range(1, frames):
        if t == first:
            # Identical measured state and support history before any correction.
            for array in (
                dev.qpos,
                dev.qvel,
                dev.qacc_warmstart,
                dev.xmat,
                dev.ctrl,
                start,
                launch,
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
                    wp.copy(array[w : w + 1], array[0:1])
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
        "arms": np.array(ARMS),
        "time_s": np.arange(frames) * dt,
        "phases": np.array(phases),
        "weight_n": np.array(weight),
        "initial_loads_n": case.loads[0],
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
        "goals": goals.numpy(),
        "gap_correction_n": extra.numpy(),
        "dot_object_mu": np.array(MU),
        "dot_object_pair_friction": m.pair_friction[mask],
    }
    check(batch, first, gate, timeline, init, s)
    return batch


def check(batch, first, gate, timeline, init, s):
    if dot._invalid({k: v for k, v in batch.items() if v.dtype.kind not in "US"}):
        raise RuntimeError("Invalid seating trajectory")
    for key in ("normal", "matched", "position", "rotation", "probe_centers"):
        if not (batch[key][:, :first] == batch[key][0, :first]).all():
            raise RuntimeError("Mismatched initial state")
    goals = batch["goals"]
    correction = batch["gap_correction_n"]
    if (
        correction[:2].any()
        or correction[:, :first].any()
        or correction[:, gate + 1 :].any()
        or np.linalg.norm(correction, axis=-1).max() > SPEED_M_S * s.damping_ns_m + 1e-5
        or np.linalg.norm(batch["motor_world_n"], axis=-1).max() > s.force_limit_n + 1e-5
    ):
        raise RuntimeError("Incorrect correction window or command limit")
    target = np.broadcast_to(goals[:, gate : gate + 1], goals[:, gate:].shape).copy()
    target[:, :, :, 2] += batch["lift"][:, None, None] * timeline[None, gate:, 1, None]
    if not np.allclose(goals[[0, 2], : gate + 1], init, atol=1e-6) or not np.allclose(
        goals[:, gate:], target, atol=1e-6
    ):
        raise RuntimeError("Changed baseline or lift motion")
