"""Run three Q distances in one MuJoCo Warp graph.

The archived settle_first.gpu driver is hash-pinned. Keep its kernels intact,
using one schedule per world here and a shared step, observation and gate.
"""

import mujoco_warp as mw
import numpy as np
import warp as wp

from experiments.online_force import paired
from experiments.settle_first import MU
from experiments.settle_first.isolated import poses
from video_grasps.gpu_lift import dot
from video_grasps.gpu_lift import kernels as k
from video_grasps.stage05_lift import LiftCriteria
from video_grasps.stage05_lift.normal_lift import NORMAL_DAMPING, Settings

from . import ARMS, schedules


def rollout(case, initial, settled):
    """Use the same absolute time, support history and original height reference in both runs."""
    s, criteria = Settings(), LiftCriteria()
    scene, init, kinds = dot.prepare(case, s)
    mask = paired.set_contact_friction(scene, kinds, MU)
    m = scene.model
    obj = m.body("object").id
    dt = m.opt.timestep
    timeline, phases, gate = schedules(dt)
    first = int(np.flatnonzero(phases[0] == "squeeze")[0]) - 1
    arms = ARMS
    commands = np.stack([initial] * len(arms))
    if commands.shape != (len(arms), case.n) or not np.isfinite(commands).all() or (commands <= 0).any():
        raise ValueError("Expected positive normal loads for each arm")
    n, frames, worlds = case.n, timeline.shape[1], len(arms)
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
    centers = vectors(init)
    # Supply a length-one world view to the unchanged closed-loop controller.
    # All three launches are captured once, before a single batched dynamics step.
    servos = []
    for w in range(worlds):
        one = slice(w, w + 1)
        servos.append(
            [
                tick,
                wp.array(timeline[w], dtype=wp.vec3),
                launch[one],
                trigger[one],
                gate,
                targets[one],
                centers[one],
                normals[one],
                anchors[one],
                NORMAL_DAMPING["lift"],
                obj,
                7,
                6,
                s.stiffness_n_m,
                s.damping_ns_m,
                s.force_limit_n,
                wp.vec3(*(-s.probe_mass_kg * m.opt.gravity)),
                dev.xmat[one],
                dev.qpos[one],
                dev.qvel[one],
                forces[one],
                dev.ctrl[one],
            ]
        )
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

    measure()
    with wp.ScopedCapture() as graph:
        wp.launch(k.advance, dim=1, inputs=[tick])
        for inputs in servos:
            wp.launch(k.servo, dim=(1, n), inputs=inputs)
        mw.step(gpu, dev)
        wp.launch(
            k.check_capacity,
            dim=worlds,
            inputs=[dev.nacon, dev.ncollision, dev.nefc, dev.naconmax, dev.njmax, overflow],
        )
        measure()
    for _ in range(first + 1, frames):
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
        "time_s": np.arange(frames) * dt,
        "phases": phases,
        "command_z_m": timeline[:, :, 1],
        "command_vz_m_s": timeline[:, :, 2],
        "com_body": m.body("object").ipos.copy(),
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
    return batch


def top_heights(vertices, axes, origin_z):
    """Max world z for each sampled pose, using the original minimum kernel."""
    # max z(R v + p) = -min z(R (-v) - p)
    worlds, samples = origin_z.shape
    neg_pos = np.zeros((worlds, samples, 3), dtype=np.float32)
    neg_pos[:, :, 2] = -origin_z
    negative = wp.full((worlds, samples), 1e20, dtype=float)
    wp.launch(
        k.clearance,
        dim=(worlds, samples, (len(vertices) + 63) // 64),
        inputs=[
            wp.array(-vertices, dtype=wp.vec3),
            wp.array(neg_pos, dtype=wp.vec3),
            wp.array(axes, dtype=wp.mat33),
            0.0,
            negative,
        ],
    )
    return -negative.numpy().astype(float)
