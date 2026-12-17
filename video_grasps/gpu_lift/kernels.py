"""Normal-load control and contact measurements on CUDA for the frozen DOT lift."""
# Warp codegen needs typed variables for assignments inside dynamic loops.
# ruff: noqa: UP018

import warp as wp

from ..stage05_lift.normal_lift import NORMAL_DAMPING

DAMP_OFF = wp.constant(NORMAL_DAMPING["off"])
DAMP_LIFT = wp.constant(NORMAL_DAMPING["lift"])
DAMP_OBJECT = wp.constant(NORMAL_DAMPING["object"])


@wp.kernel
def advance(index: wp.array(dtype=int)):
    index[0] += 1


@wp.kernel
def servo(
    index: wp.array(dtype=int),
    schedule: wp.array(dtype=wp.vec3),
    lift: wp.array(dtype=int),
    launch_frame: wp.array(dtype=int),
    pre_end: int,
    target: wp.array2d(dtype=float),
    centers: wp.array2d(dtype=wp.vec3),
    normals: wp.array2d(dtype=wp.vec3),
    anchors: wp.array2d(dtype=wp.vec3),
    damping_mode: int,
    body: int,
    q0: int,
    v0: int,
    kp: float,
    kd: float,
    limit: float,
    compensate: wp.vec3,
    rotation: wp.array2d(dtype=wp.mat33),
    q: wp.array2d(dtype=float),
    vel: wp.array2d(dtype=float),
    feedback: wp.array3d(dtype=wp.vec3),
    ctrl: wp.array2d(dtype=float),
):
    w, i = wp.tid()
    t = index[0]
    # Keep the original normal-load ramp even when the vertical motion starts early.
    s = schedule[t]
    vertical = schedule[wp.min(t + pre_end - launch_frame[w], schedule.shape[0] - 1)]
    j = 3 * i
    p = wp.vec3(q[w, q0 + j], q[w, q0 + j + 1], q[w, q0 + j + 2])
    v = wp.vec3(vel[w, v0 + j], vel[w, v0 + j + 1], vel[w, v0 + j + 2])
    dz = wp.vec3(0.0, 0.0, float(lift[w]))
    f = kp * (centers[w, i] + dz * vertical[1] - p) + kd * (dz * vertical[2] - v)
    if s[0] >= 0.0:
        axis = -(rotation[w, body] * normals[w, i])
        ref = s[0] * target[w, i]
        measured = wp.dot(feedback[w, t - 1, i], axis)
        correction = 0.30 * wp.clamp(ref - measured, -ref, ref)
        f = f - wp.dot(f, axis) * axis
        relative = v
        # Keep seating identical, including worlds that never launch.
        if lift[w] != 0:
            if damping_mode == DAMP_OFF:
                relative = wp.vec3()
            elif damping_mode == DAMP_LIFT:
                relative = v - dz * vertical[2]
            elif damping_mode == DAMP_OBJECT:
                # Angular velocity and assigned points are in the body frame.
                origin_v = wp.vec3(vel[w, 0], vel[w, 1], vel[w, 2])
                omega = wp.vec3(vel[w, 3], vel[w, 4], vel[w, 5])
                anchor_v = origin_v + rotation[w, body] * wp.cross(omega, anchors[w, i])
                relative = v - anchor_v
        f += (ref + correction - kd * wp.dot(relative, axis)) * axis
    f = f + compensate
    f = f * wp.min(1.0, limit / wp.max(wp.length(f), 1.0e-12))
    ctrl[w, j] = f[0]
    ctrl[w, j + 1] = f[1]
    ctrl[w, j + 2] = f[2]


@wp.kernel
def observe(
    tick: wp.array(dtype=int),
    kinds: wp.array(dtype=int),
    n: int,
    obj: int,
    anchors: wp.array2d(dtype=wp.vec3),
    tolerance: float,
    nacon: wp.array(dtype=int),
    ncollision: wp.array(dtype=int),
    nefc: wp.array(dtype=int),
    njmax: int,
    world: wp.array(dtype=int),
    geom: wp.array(dtype=wp.vec2i),
    pos: wp.array(dtype=wp.vec3),
    frame: wp.array(dtype=wp.mat33),
    local: wp.array(dtype=wp.spatial_vector),
    xpos: wp.array2d(dtype=wp.vec3),
    xmat: wp.array2d(dtype=wp.mat33),
    com: wp.array2d(dtype=wp.vec3),
    torques: wp.array3d(dtype=wp.vec3),
    positions: wp.array2d(dtype=wp.vec3),
    rotations: wp.array2d(dtype=wp.mat33),
    forces: wp.array3d(dtype=wp.vec3),
    loads: wp.array3d(dtype=float),
    matched: wp.array3d(dtype=float),
    conditions: wp.array2d(dtype=wp.vec3),
    overflow: wp.array(dtype=int),
):
    # One thread per world and digit. The contact array is shared among worlds.
    w, i = wp.tid()
    t = tick[0]
    if nefc[w] >= njmax or wp.max(nacon[0], ncollision[0]) >= local.shape[0]:
        overflow[w] = 1
    p = xpos[w, obj]
    r = xmat[w, obj]
    total = wp.vec3()
    moment = wp.vec3()
    torque = wp.vec3()
    normal = float(0.0)
    support = float(0.0)
    on_table = float(0.0)
    on_tip = float(0.0)
    for j in range(wp.min(nacon[0], local.shape[0])):
        if world[j] != w:
            continue
        pair = geom[j]
        a = kinds[pair[0]]
        b = kinds[pair[1]]
        l = local[j]
        load = wp.max(0.0, l[0])
        if load <= 0.0:
            continue
        # -2 identifies the object, -1 the table and 0..n-1 the probes.
        if (a == -2 and b == -1) or (a == -1 and b == -2):
            support += load
        if a != i and b != i:
            continue
        other = wp.where(a == i, b, a)
        if other == -2:
            sign = wp.where(b == -2, 1.0, -1.0)
            force = sign * (wp.transpose(frame[j]) * wp.vec3(l[0], l[1], l[2]))
            total += force
            torque += wp.cross(pos[j] - com[w, obj], force)
            moment += pos[j] * load
            normal += load
        elif other == -1:
            on_table += load
        elif other >= 0 and other < n and other != i:
            on_tip += load
    if i == 0:
        positions[w, t] = p
        rotations[w, t] = r
    forces[w, t, i] = total
    torques[w, t, i] = torque
    loads[w, t, i] = normal
    ok = bool(False)
    if normal > 0.0:
        ok = wp.length(moment / normal - (p + r * anchors[w, i])) <= tolerance
    matched[w, t, i] = wp.where(ok, normal, 0.0)
    # Layout: table force, matched upward force, largest probe interference.
    if i == 0:
        conditions[w, t] = wp.vec3(support, 0.0, 0.0)
    # Each thread owns a separate scratch entry following the summary.
    conditions[w, t + (i + 1) * positions.shape[1]] = wp.vec3(on_table, wp.where(ok, total[2], 0.0), on_tip)


@wp.kernel
def summarize(
    tick: wp.array(dtype=int),
    n: int,
    frames: int,
    conditions: wp.array2d(dtype=wp.vec3),
    matched: wp.array3d(dtype=float),
    contact_threshold: float,
    support_threshold: float,
    carry: float,
    pre_end: int,
    started: wp.array(dtype=int),
    lift: wp.array(dtype=int),
    first_check: int,
    dwell_steps: int,
    consecutive: wp.array(dtype=int),
    launch_frame: wp.array(dtype=int),
):
    w = wp.tid()
    t = tick[0]
    table = conditions[w, t][0]
    up = float(0.0)
    interference = float(0.0)
    minimum = float(1.0e20)
    for i in range(n):
        item = conditions[w, t + (i + 1) * frames]
        up += item[1]
        interference = wp.max(interference, wp.max(item[0], item[2]))
        minimum = wp.min(minimum, matched[w, t, i])
    conditions[w, t] = wp.vec3(table, up, interference)
    if t <= pre_end and table >= support_threshold:
        started[w] = 1
    if t >= first_check and t <= pre_end and lift[w] == 0:
        supported = table >= support_threshold or (started[w] == 1 and up >= carry)
        if supported and minimum >= contact_threshold and interference < contact_threshold:
            consecutive[w] = consecutive[w] + 1
            # N elapsed time intervals span N+1 observations.
            if consecutive[w] > dwell_steps:
                launch_frame[w] = t
                lift[w] = 1
        else:
            consecutive[w] = 0


@wp.kernel
def clearance(
    vertices: wp.array(dtype=wp.vec3),
    positions: wp.array2d(dtype=wp.vec3),
    rotations: wp.array2d(dtype=wp.mat33),
    table_z: float,
    bottom: wp.array2d(dtype=float),
):
    w, t, block = wp.tid()
    row = rotations[w, t][2]
    z = float(1.0e20)
    for i in range(block * 64, wp.min((block + 1) * 64, vertices.shape[0])):
        z = wp.min(z, wp.dot(vertices[i], row))
    wp.atomic_min(bottom, w, t, z + positions[w, t][2] - table_z)


@wp.kernel
def check_capacity(
    nacon: wp.array(dtype=int),
    ncollision: wp.array(dtype=int),
    nefc: wp.array(dtype=int),
    max_contacts: int,
    max_constraints: int,
    overflow: wp.array(dtype=int),
):
    w = wp.tid()
    if wp.max(nacon[0], ncollision[0]) >= max_contacts or nefc[w] >= max_constraints:
        overflow[w] = 1
