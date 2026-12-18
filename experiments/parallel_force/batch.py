"""One CUDA graph per placement, one independent A/C pair per pending friction level."""

from types import SimpleNamespace

import mujoco_warp as mw
import numpy as np
import warp as wp

from experiments.online_force import paired
from experiments.online_force.design import VERTICAL_AC
from experiments.online_force.planner import Control
from video_grasps.gpu_lift import dot
from video_grasps.gpu_lift import kernels as k
from video_grasps.gpu_lift.force_qp import PlanningError
from video_grasps.stage05_lift import LiftCriteria
from video_grasps.stage05_lift.normal_lift import NORMAL_DAMPING, Settings


@wp.kernel
def collect_qp(
    t: int,
    positions: wp.array2d(dtype=wp.vec3),
    rotations: wp.array2d(dtype=wp.mat33),
    patches: wp.array3d(dtype=wp.vec3),
    inward: wp.array3d(dtype=wp.vec3),
    forces: wp.array3d(dtype=wp.vec3),
    loads: wp.array3d(dtype=float),
    packet: wp.array2d(dtype=wp.vec3),
):
    # Only the C world (odd index) needs a force plan. Pack all observations
    # into a single device-to-host transfer per control tick.
    group, i = wp.tid()
    w = 2 * group + 1
    if i == 0:
        packet[group, 0] = positions[w, t]
        for j in range(3):
            packet[group, 1 + j] = rotations[w, t][j]
    b = 4 + 4 * i
    packet[group, b] = patches[w, t, i]
    packet[group, b + 1] = inward[w, t, i]
    packet[group, b + 2] = forces[w, t, i]
    packet[group, b + 3] = wp.vec3(loads[w, t, i], 0.0, 0.0)


def solve(inputs, observation, previous, required):
    # Send only the small numerical inputs to each CPU worker.
    case, model, control = inputs
    fingers = observation[4:].reshape(-1, 4, 3)
    return paired.update(
        case,
        model,
        0,
        (observation[0], observation[1:4]),
        fingers[:, 0],
        fingers[:, 1],
        fingers[:, 2],
        fingers[:, 3, 0],
        previous,
        required,
        control,
        conserve=True,
    )


def prepare_levels(case, settings, levels):
    scene, init, kinds = dot.prepare(case, settings)
    m = scene.model
    original = m.pair_friction.copy()
    frictions, warm = [], []
    for mu in levels:
        m.pair_friction[:] = original
        scene.reset(case.pose, init)
        mask = paired.set_contact_friction(scene, kinds, mu)
        frictions.append(m.pair_friction.copy())
        warm.append(scene.data.qacc_warmstart.copy())
    gpu = mw.put_model(m)
    # A and C of each level have the same coefficients. The original model
    # broadcasts its single row with stride 0, so allocate actual per-world rows.
    coefficients = np.repeat(np.asarray(frictions, dtype=np.float32), 2, axis=0)
    gpu.pair_friction = wp.array(coefficients, dtype=gpu.pair_friction.dtype)
    if gpu.pair_friction.shape != coefficients.shape[:2] or not np.array_equal(
        gpu.pair_friction.numpy(), coefficients
    ):
        raise ValueError("Incorrect GPU friction layout")
    return (
        scene,
        init,
        kinds,
        gpu,
        coefficients[::2, mask],
        np.repeat(np.asarray(warm, dtype=np.float32), 2, axis=0),
    )


def rollout(case, levels, pool):
    if not levels or len(levels) > 4 or len(set(levels)) != len(levels):
        raise ValueError("Expected 1 to 4 distinct friction levels")
    control, s, criteria = Control(), Settings(), LiftCriteria()
    scene, init, kinds, gpu, coefficients, warm = prepare_levels(case, s, levels)
    m = scene.model
    obj = m.body("object").id
    dt = m.opt.timestep
    timeline, phases, gate = dot.schedule(s, dt)
    steps = round(control.period_s / dt)
    if steps < 1 or not np.isclose(steps * dt, control.period_s) or case.loads.shape != (1, case.n):
        raise ValueError("Unexpected G input or QP clock")
    n, frames, worlds = case.n, len(timeline), 2 * len(levels)
    mass = float(m.body_subtreemass[obj])
    weight = -mass * float(m.opt.gravity[2])
    table_z = float(scene.data.geom_xpos[m.geom("support_surface").id, 2])
    nc, nj = dot._contact_capacity(int(np.count_nonzero(kinds == -2)), n, m.opt.cone)
    arms = VERTICAL_AC * len(levels)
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
    dev.qacc_warmstart.assign(warm)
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
    with wp.ScopedCapture() as cap:
        wp.launch(k.advance, dim=1, inputs=[tick])
        wp.launch(k.servo, dim=(worlds, n), inputs=servo)
        wp.launch(
            paired.correct,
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
    packet = wp.empty((len(levels), 4 + 4 * n), dtype=wp.vec3)
    inputs = (
        SimpleNamespace(
            loads=case.loads, targets={key: case.targets[key] for key in ("point_object", "normal_object")}
        ),
        SimpleNamespace(body_ipos=m.body_ipos[obj : obj + 1].copy()),
        control,
    )
    plans = [[] for _ in levels]
    previous = [case.loads[0].copy() for _ in levels]
    errors = {}
    active = []
    for t in range(frames - 1):
        if t == gate:
            # Clone only within each friction level. Different levels may
            # reach different squeeze states and make different launch decisions.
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
                for w in range(0, worlds, 2):
                    wp.copy(field[w + 1 : w + 2], field[w : w + 1])
            active = np.flatnonzero(launch.numpy()[::2]).tolist()
        if active and (t - gate) % steps == 0:
            wp.launch(
                collect_qp,
                dim=(len(levels), n),
                inputs=[t, positions, rotations, patches, inward, forces, loads, packet],
            )
            observations = packet.numpy().astype(float)
            elapsed = (t - gate) * dt
            accel = (
                6 * s.commanded_lift_m * (1 - 2 * elapsed / s.lift_s) / s.lift_s**2
                if elapsed < s.lift_s
                else 0.0
            )
            required = weight + mass * accel
            futures = [pool.submit(solve, inputs, observations[i], previous[i], required) for i in active]
            for i, future in zip(active, futures, strict=True):
                w = 2 * i + 1
                try:
                    new, world, residual, usage = future.result()
                except (ValueError, ArithmeticError, PlanningError) as exc:
                    errors[i] = exc
                    continue
                previous[i] = new
                reference[w] = new
                plan_vectors[w] = world
                plans[i].append((t + 1, new, world, residual, usage, required, reference[w].copy()))
            if errors:
                active = [i for i in active if i not in errors]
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
    goals = np.broadcast_to(init, (worlds, frames, n, 3)).copy()
    goals[:, :, :, 2] += launch.numpy()[:, None, None] * timeline[None, :, 1, None]
    shared = {
        "arms": np.array(["A", "C"]),
        "time_s": np.arange(frames) * dt,
        "phases": np.array(phases),
        "initial_loads_n": case.loads[0],
        "weight_n": np.array(weight),
        "finger_names": np.asarray(case.targets["finger_names"]),
    }
    history_arrays = {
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
    }
    keys = ("first_tick", "normal_n", "world_n", "residual", "usage", "required_up_n", "setpoint_n")
    results = []
    for i, mu in enumerate(levels):
        if i in errors:
            results.append(errors[i])
            continue
        batch = {name: arr[2 * i : 2 * i + 2] for name, arr in history_arrays.items()}
        batch.update(shared, dot_object_mu=np.array(mu), dot_object_pair_friction=coefficients[i])
        if plans[i]:
            for name, values in zip(keys, zip(*plans[i]), strict=True):
                batch["C_qp_" + name] = np.asarray(values)
        try:
            if dot._invalid({key: x for key, x in batch.items() if x.dtype.kind not in "US"}):
                raise RuntimeError("Invalid measured trajectory")
            paired.verify_goals(batch, VERTICAL_AC, gate, init, timeline[:, 1])
        except (RuntimeError, ValueError) as exc:
            results.append(exc)
        else:
            results.append(batch)
    return results
