"""Object and support only. Record the free state at each GPU physics step."""

import mujoco as mj
import mujoco_warp as mw
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from video_grasps.gpu_lift import dot
from video_grasps.gpu_lift import kernels as k
from video_grasps.initialization import settling
from video_grasps.stage05_lift.contacts import collision_ids
from video_grasps.stage05_lift.normal_lift import Settings
from video_grasps.stage06_robot_hand.dot_recording import set_free


@wp.kernel
def record(
    tick: wp.array(dtype=int),
    qpos: wp.array2d(dtype=float),
    qvel: wp.array2d(dtype=float),
    count: wp.array(dtype=int),
    forces: wp.array(dtype=wp.spatial_vector),
    state: wp.array2d(dtype=float),
):
    t = tick[0]
    for j in range(7):
        state[t, j] = qpos[0, j]
    for j in range(6):
        state[t, j + 7] = qvel[0, j]
    load = float(0.0)  # noqa: UP018 - Warp needs a mutable accumulator inside a dynamic loop.
    for j in range(wp.min(count[0], forces.shape[0])):
        load += wp.max(0.0, forces[j][0])
    state[t, 13] = load


def poses(history):
    result = np.repeat(np.eye(4)[None], len(history), axis=0)
    result[:, :3, 3] = history[:, :3]
    result[:, :3, :3] = Rotation.from_quat(history[:, [4, 5, 6, 3]]).as_matrix()
    return result


def run(case, full):
    m = settling.object_scene(case.xml, full)
    if m.nq != 7 or m.nv != 6 or m.nu or m.nbody != 2 or settling.fingerprint(m) != case.fingerprint:
        raise ValueError("Expected the original isolated free body and table")
    dt = float(m.opt.timestep)
    _, phases, _ = dot.schedule(Settings(), dt)
    steps = phases.index("squeeze") - 1
    if steps != 150 or not np.isclose(dt, 0.002):
        raise ValueError("Expected exactly 300 ms before squeeze")
    d = mj.MjData(m)
    set_free(m, d, "object_free", case.pose)
    mj.mj_forward(m, d)
    parts = collision_ids(m, m.geom("object_collision").id)
    nc, nj = dot._contact_capacity(len(parts), 0, m.opt.cone)
    gpu = mw.put_model(m)
    dev = mw.put_data(m, d, nworld=1, nconmax=nc, njmax=nj)
    dev.qpos.assign(d.qpos[None].astype(np.float32))
    dev.qacc_warmstart.assign(d.qacc_warmstart[None].astype(np.float32))
    tick = wp.zeros(1, dtype=int)
    overflow = wp.zeros(1, dtype=int)
    state = wp.zeros((steps + 1, 14), dtype=float)
    ids = wp.array(np.arange(dev.naconmax, dtype=np.int32), dtype=int)
    forces = wp.empty(dev.naconmax, dtype=wp.spatial_vector)
    capacity = [dev.nacon, dev.ncollision, dev.nefc, dev.naconmax, dev.njmax, overflow]

    def sample():
        mw.forward(gpu, dev)
        wp.launch(k.check_capacity, dim=1, inputs=capacity)
        mw.contact_force(gpu, dev, ids, False, forces)
        wp.launch(record, dim=1, inputs=[tick, dev.qpos, dev.qvel, dev.nacon, forces, state])

    sample()
    with wp.ScopedCapture() as capture:
        wp.launch(k.advance, dim=1, inputs=[tick])
        mw.step(gpu, dev)
        wp.launch(k.check_capacity, dim=1, inputs=capacity)
        sample()
    for _ in range(steps):
        wp.capture_launch(capture.graph)
    wp.synchronize_device()
    history = state.numpy()
    warm = dev.qacc_warmstart.numpy()[0]
    if (
        tick.numpy()[0] != steps
        or overflow.numpy().any()
        or not np.isfinite(history).all()
        or not np.isfinite(warm).all()
        or not np.allclose(dev.time.numpy(), steps * dt, atol=1e-5)
        or not np.allclose(poses(history[:1])[0], case.pose, atol=1e-6, rtol=0)
    ):
        raise RuntimeError("Incomplete or invalid isolated settling trajectory")
    return history, warm
