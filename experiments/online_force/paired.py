"""Shared G launch state for force and target tracking comparisons."""

import mujoco
import mujoco_warp as mw
import numpy as np
import warp as wp

from video_grasps.gpu_lift import dot
from video_grasps.gpu_lift import kernels as k
from video_grasps.stage05_lift import LiftCriteria
from video_grasps.stage05_lift.normal_lift import NORMAL_DAMPING, Settings

from .design import Tracking, design
from .planner import Control, redistribute

XY_ONLY = wp.constant(int(Tracking.XY))


@wp.kernel
def follow_goals(
    tick: wp.array(dtype=int),
    launch: wp.array(dtype=int),
    gate: int,
    follow: wp.array(dtype=int),
    initial: wp.array2d(dtype=wp.vec3),
    timeline: wp.array(dtype=wp.vec3),
    positions: wp.array2d(dtype=wp.vec3),
    rotations: wp.array2d(dtype=wp.mat33),
    centers: wp.array2d(dtype=wp.vec3),
    goals: wp.array3d(dtype=wp.vec3),
):
    """Apply XY displacement and optionally rotation, excluding vertical translation."""
    w, i = wp.tid()
    t = tick[0]
    base = initial[w, i]
    if t == 1:
        goals[w, 0, i] = base
    # Action t uses the observation at t-1. The first lift command is identical
    # across arms, even if the object has shifted during squeeze.
    if follow[w] != 0 and launch[w] != 0 and t > gate + 1:
        origin = positions[w, gate]
        delta = positions[w, t - 1] - origin
        horizontal = wp.vec3(delta[0], delta[1], 0.0)
        if follow[w] == XY_ONLY:
            # Common translation preserves every inter-DOT vector in world axes.
            base = base + horizontal
        else:
            local = wp.transpose(rotations[w, gate]) * (base - origin)
            rotated = rotations[w, t - 1] * local
            base = origin + horizontal + rotated
    centers[w, i] = base
    # The original servo adds this common vertical trajectory once.
    goals[w, t, i] = base + wp.vec3(0.0, 0.0, float(launch[w]) * timeline[t][1])


@wp.kernel
def sample(
    tick: wp.array(dtype=int),
    kinds: wp.array(dtype=int),
    count: wp.array(dtype=int),
    world: wp.array(dtype=int),
    geom: wp.array(dtype=wp.vec2i),
    pos: wp.array(dtype=wp.vec3),
    frame: wp.array(dtype=wp.mat33),
    local: wp.array(dtype=wp.spatial_vector),
    qpos: wp.array2d(dtype=float),
    ctrl: wp.array2d(dtype=float),
    centers: wp.array3d(dtype=wp.vec3),
    motor: wp.array3d(dtype=wp.vec3),
    patches: wp.array3d(dtype=wp.vec3),
    inward: wp.array3d(dtype=wp.vec3),
):
    w, i = wp.tid()
    t = tick[0]
    j = 7 + 3 * i
    centers[w, t, i] = wp.vec3(qpos[w, j], qpos[w, j + 1], qpos[w, j + 2])
    j = 3 * i
    motor[w, t, i] = wp.vec3(ctrl[w, j], ctrl[w, j + 1], ctrl[w, j + 2])
    weighted = wp.vec3()
    axis = wp.vec3()
    total = float(0.0)  # noqa: UP018 - Warp requires a mutable scalar in the loop.
    for idx in range(wp.min(count[0], local.shape[0])):
        if world[idx] != w:
            continue
        pair = geom[idx]
        a = kinds[pair[0]]
        b = kinds[pair[1]]
        if (a == i and b == -2) or (b == i and a == -2):
            load = wp.max(0.0, local[idx][0])
            weighted += load * pos[idx]
            axis += wp.where(b == -2, load, -load) * frame[idx][0]
            total += load
    if total > 0.0:
        patches[w, t, i] = weighted / total
        inward[w, t, i] = wp.normalize(axis)


@wp.kernel
def correct(
    tick: wp.array(dtype=int),
    lift: wp.array(dtype=int),
    use_qp: wp.array(dtype=int),
    gate: int,
    normals: wp.array2d(dtype=wp.vec3),
    rotation: wp.array2d(dtype=wp.mat33),
    planned: wp.array2d(dtype=wp.vec3),
    feedback: wp.array3d(dtype=wp.vec3),
    ctrl: wp.array2d(dtype=float),
    gain: float,
    cap: float,
    limit: float,
):
    # Existing G servo supplies the normal load and positional impedance.
    # Use only the component of the force error tangent to that servo's axis.
    w, i = wp.tid()
    t = tick[0]
    if use_qp[w] == 0 or t <= gate or lift[w] == 0:
        return
    j = 3 * i
    axis = rotation[w, t - 1] * normals[w, i]
    error = planned[w, i] - feedback[w, t - 1, i]
    df = gain * (error - wp.dot(error, axis) * axis)
    df *= wp.min(1.0, cap / wp.max(wp.length(df), 1.0e-12))
    force = wp.vec3(ctrl[w, j], ctrl[w, j + 1], ctrl[w, j + 2]) + df
    force *= wp.min(1.0, limit / wp.max(wp.length(force), 1.0e-12))
    ctrl[w, j] = force[0]
    ctrl[w, j + 1] = force[1]
    ctrl[w, j + 2] = force[2]


def update(case, model, obj, pose, points, inward, forces, loads, previous, required, control, *, conserve):
    p, r = pose
    # No contact means zero load in the wrench model. The geometric site defines
    # its reference frame while the probe is unloaded.
    active = np.linalg.norm(inward, axis=1) > 1.0e-6
    points = np.where(active[:, None], points, p + case.targets["point_object"] @ r.T)
    normals = np.where(active[:, None], inward, -case.targets["normal_object"] @ r.T)
    com = p + r @ model.body_ipos[obj]
    return redistribute(
        points,
        normals,
        com,
        forces,
        loads * active,
        case.loads[0],
        previous,
        required,
        control,
        conserve=conserve,
    )


def verify_goals(batch, arms, gate, init, rise):
    """Cross-check the commanded XYZ references from the stored pre-action poses."""
    for key in ("position", "rotation", "probe_centers", "forces", "motor_world_n"):
        history = batch[key][:, : gate + 1]
        if not np.all(history == history[0]):
            raise ValueError(f"Different pre-lift states for {key}")
    for w, arm in enumerate(arms):
        expected = np.broadcast_to(init, batch["goals"][w].shape).copy()
        if batch["lift"][w]:
            if arm.track == Tracking.XY:
                pos = batch["position"][w, :, :2].astype(float)
                expected[gate + 2 :, :, :2] += (pos[gate + 1 : -1] - pos[gate])[:, None, :]
            elif arm.track == Tracking.XY_ROTATION:
                pos = batch["position"][w].astype(float)
                rot = batch["rotation"][w].astype(float)
                local = (init - pos[gate]) @ rot[gate]
                # Reconstruct the command from the previous sample, before
                # adding the lift schedule. Never use the measured falling Z.
                origin = pos[gate + 1 : -1].copy()
                origin[:, 2] = pos[gate, 2]
                expected[gate + 2 :] = origin[:, None] + local @ rot[gate + 1 : -1].transpose(0, 2, 1)
            expected[:, :, 2] += rise[:, None]
        if not np.allclose(batch["goals"][w], expected, atol=2.0e-6, rtol=1.0e-6):
            raise ValueError(f"Inconsistent DOT reference trajectory in {arm.tag}")


def set_contact_friction(scene, kinds, mu):
    """Override only the two sliding axes of every explicit DOT-object pair."""
    m = scene.model
    if not np.isfinite(mu) or mu <= 0:
        raise ValueError("Expected positive finite DOT-object friction")
    a, b = m.pair_geom1, m.pair_geom2
    mask = ((kinds[a] == -2) & (kinds[b] >= 0)) | ((kinds[b] == -2) & (kinds[a] >= 0))
    expected = {(int(i), int(j)) for i in np.flatnonzero(kinds == -2) for j in np.flatnonzero(kinds >= 0)}
    pairs = {(int(i), int(j)) if kinds[i] == -2 else (int(j), int(i)) for i, j in zip(a[mask], b[mask])}
    if not expected or pairs != expected or mask.sum() != len(expected) or (m.pair_dim[mask] != 3).any():
        raise ValueError("Expected one sliding contact pair per DOT and object piece")
    m.pair_friction[mask, :2] = mu
    # Refresh the reset state before copying it to the GPU, including any contacts at t=0.
    mujoco.mj_forward(m, scene.data)
    return mask


def rollout(case, control=None, *, conserve=False, abcd=False, xy=False, ac=False, mu=None):
    if control is None:
        control = Control()
    s, criteria = Settings(), LiftCriteria()
    scene, init, kinds = dot.prepare(case, s)
    m = scene.model
    if mu is not None:
        pair_mask = set_contact_friction(scene, kinds, mu)
    obj = m.body("object").id
    dt = m.opt.timestep
    timeline, phases, gate = dot.schedule(s, dt)
    steps = round(control.period_s / dt)
    if steps < 1 or not np.isclose(steps * dt, control.period_s) or case.loads.shape != (1, case.n):
        raise ValueError("Expected a single frozen G load and an aligned QP clock")
    mass = float(m.body_subtreemass[obj])
    weight = -mass * float(m.opt.gravity[2])
    n = case.n
    frames = len(timeline)
    table_z = float(scene.data.geom_xpos[m.geom("support_surface").id, 2])
    nc, nj = dot._contact_capacity(int(np.count_nonzero(kinds == -2)), n, m.opt.cone)
    gpu = mw.put_model(m)
    if mu is not None:
        gpu_friction = gpu.pair_friction.numpy().reshape(-1, 5)
        if not np.array_equal(gpu_friction, m.pair_friction.astype(np.float32)):
            raise ValueError("GPU contact coefficients differ from the prepared model")
    arms = design(conserve=conserve, abcd=abcd, xy=xy, ac=ac)
    tracking = any(arm.track for arm in arms)
    worlds = len(arms)
    qp_worlds = [w for w, arm in enumerate(arms) if arm.qp]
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
    plan_vectors = np.zeros((worlds, n, 3), dtype=np.float32)
    planned = wp.zeros((worlds, n), dtype=wp.vec3)
    use_qp = wp.array([int(arm.qp) for arm in arms], dtype=int)
    schedule = wp.array(timeline, dtype=wp.vec3)
    centers = vectors(init)
    if tracking:
        tracked_goals = history()
        follow = wp.array([int(arm.track) for arm in arms], dtype=int)
        goal_inputs = [
            tick,
            launch,
            gate,
            follow,
            vectors(init),
            schedule,
            positions,
            rotations,
            centers,
            tracked_goals,
        ]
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
        wp.launch(sample, dim=(worlds, n), inputs=snapshot)

    measure()
    with wp.ScopedCapture() as cap:
        wp.launch(k.advance, dim=1, inputs=[tick])
        if tracking:
            wp.launch(follow_goals, dim=(worlds, n), inputs=goal_inputs)
        wp.launch(k.servo, dim=(worlds, n), inputs=servo)
        wp.launch(
            correct,
            dim=(worlds, n),
            inputs=[
                tick,
                launch,
                use_qp,
                gate,
                normals,
                rotations,
                planned,
                forces,
                dev.ctrl,
                control.tangent_gain,
                control.tangent_limit_n,
                s.force_limit_n,
            ],
        )
        mw.step(gpu, dev)
        wp.launch(
            k.check_capacity,
            dim=worlds,
            inputs=[dev.nacon, dev.ncollision, dev.nefc, dev.naconmax, dev.njmax, overflow],
        )
        measure()
    # Sample only the preceding state. Each plan controls the next 'steps' physics ticks.
    previous = [case.loads[0].copy() for _ in range(worlds)]
    plans = [[] for _ in range(worlds)]
    active = False
    for t in range(frames - 1):
        if t == gate:
            # Branch from one common pre-lift history. Solver reductions in two
            # independent worlds can diverge even during the initial squeeze.
            for field in (
                dev.qpos,
                dev.qvel,
                dev.qacc_warmstart,
                dev.ctrl,
                dev.xmat,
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
                    wp.copy(field[w : w + 1], field[0:1])
            active = bool(launch.numpy()[0])
        if active and (t - gate) % steps == 0:

            def current(array, w, t=t):
                return array[w : w + 1, t : t + 1].numpy()[0, 0].astype(float)

            elapsed = (t - gate) * dt
            accel = (
                6 * s.commanded_lift_m * (1 - 2 * elapsed / s.lift_s) / s.lift_s**2
                if elapsed < s.lift_s
                else 0.0
            )
            required = weight + mass * accel
            for w in qp_worlds:
                new, world, residual, usage = update(
                    case,
                    m,
                    obj,
                    (current(positions, w), current(rotations, w)),
                    current(patches, w),
                    current(inward, w),
                    current(forces, w),
                    current(loads, w),
                    previous[w],
                    required,
                    control,
                    conserve=arms[w].force == "conserved",
                )
                previous[w] = new
                reference[w] = new
                plan_vectors[w] = world
                plans[w].append((t + 1, new, world, residual, usage, required, reference[w].copy()))
            targets.assign(reference)
            planned.assign(plan_vectors)
        wp.capture_launch(cap.graph)
    wp.synchronize_device()
    if (
        tick.numpy()[0] != frames - 1
        or overflow.numpy().any()
        or not np.allclose(dev.time.numpy(), (frames - 1) * dt, atol=0.0003)
    ):
        raise RuntimeError("Incomplete paired rollout or exhausted CUDA buffers")
    bottom = wp.full((worlds, frames), 1.0e20, dtype=float)
    wp.launch(
        k.clearance,
        dim=(worlds, frames, (len(case.vertices) + 63) // 64),
        inputs=[wp.array(case.vertices, dtype=wp.vec3), positions, rotations, table_z, bottom],
    )
    if tracking:
        goals = tracked_goals.numpy()
    else:
        goals = np.broadcast_to(init, (worlds, frames, n, 3)).copy()
        goals[:, :, :, 2] += launch.numpy()[:, None, None] * timeline[None, :, 1, None]
    batch = {
        "arms": np.array([arm.tag for arm in arms]),
        "time_s": np.arange(frames) * dt,
        "phases": np.array(phases),
        "lift": launch.numpy(),
        "position": positions.numpy(),
        "rotation": rotations.numpy(),
        "bottom": bottom.numpy(),
        "normal": loads.numpy(),
        "matched": matched.numpy(),
        "forces": forces.numpy(),
        "torque": torque.numpy().sum(axis=2),
        "conditions": conditions.numpy()[:, :frames],
        "contact_centers": patches.numpy(),
        "contact_inward": inward.numpy(),
        "probe_centers": actual.numpy(),
        "motor_world_n": motor.numpy(),
        "goals": goals,
        "initial_loads_n": case.loads[0],
        "weight_n": np.array(weight),
        "finger_names": np.asarray(case.targets["finger_names"]),
    }
    if mu is not None:
        batch["dot_object_mu"] = np.array(mu)
        batch["dot_object_pair_friction"] = gpu_friction[pair_mask]
    if dot._invalid({key: x for key, x in batch.items() if x.dtype.kind not in "US"}):
        raise RuntimeError("Invalid measured trajectory")
    if tracking or ac:
        verify_goals(batch, arms, gate, init, timeline[:, 1])
    for w in qp_worlds:
        if not plans[w]:
            continue
        prefix = arms[w].prefix
        for name, values in zip(
            (
                "qp_first_tick",
                "qp_normal_n",
                "qp_world_n",
                "qp_residual",
                "qp_usage",
                "qp_required_up_n",
                "qp_setpoint_n",
            ),
            zip(*plans[w]),
            strict=True,
        ):
            batch[prefix + name] = np.asarray(values)
    return batch
