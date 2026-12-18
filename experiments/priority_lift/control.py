"""Warp kernels for cumulative force priorities with S's tangential feedback."""

from pathlib import Path

import warp as wp

from experiments.rotation_control.control import (
    GAIN,
    TANGENT_CAP,
    Digits,
    Rows,
    bounded,
    restoration,
)

from . import MAX_PIVOTS, SIDES

Record = wp.types.matrix(shape=(22, 4), dtype=wp.float32)
SOURCE = (
    Path(__file__)
    .with_name("hqp.cu")
    .read_text()
    .replace("@SIDES@", str(SIDES))
    .replace("@PIVOTS@", str(MAX_PIVOTS))
)


@wp.func_native(SOURCE)
def solve(
    axes: Rows,
    arms: Rows,
    prior: Rows,
    lo: Digits,
    hi: Digits,
    budget: float,
    up: float,
    moment: wp.vec3,
    mu: float,
    n: int,
    depth: int,
    logs: wp.array2d(dtype=Record),
    index: int,
): ...


@wp.kernel
def plan(
    tick: wp.array(dtype=int),
    gate: int,
    period: int,
    n: int,
    launch: wp.array(dtype=int),
    weight: float,
    length: float,
    dt: float,
    rate: float,
    lower: float,
    upper: float,
    mu: float,
    threshold: float,
    com_local: wp.vec3,
    inertia: wp.mat33,
    required_up: wp.array(dtype=float),
    positions: wp.array2d(dtype=wp.vec3),
    rotations: wp.array2d(dtype=wp.mat33),
    velocity: wp.array2d(dtype=float),
    measured: wp.array3d(dtype=wp.vec3),
    loads: wp.array3d(dtype=float),
    patches: wp.array3d(dtype=wp.vec3),
    inward: wp.array3d(dtype=wp.vec3),
    fixed: wp.array2d(dtype=float),
    target: wp.array2d(dtype=float),
    solution: wp.array3d(dtype=wp.vec3),
    commands: wp.array3d(dtype=float),
    moments: wp.array2d(dtype=wp.vec3),
    omega: wp.array2d(dtype=wp.vec3),
    force_error: wp.array2d(dtype=wp.vec3),
    torque_error: wp.array2d(dtype=wp.vec3),
    logs: wp.array2d(dtype=Record),
):
    slot = wp.tid()
    w = slot + 3
    t = tick[0] - 1
    if launch[w] == 0 or t < gate or (t - gate) % period != 0:
        return
    index = (t - gate) // period
    R = rotations[w, t]
    center = positions[w, t] + R * com_local
    angular = wp.vec3(velocity[w, 3], velocity[w, 4], velocity[w, 5])
    desired = restoration(R, rotations[w, gate], angular, inertia, weight * length)
    upward = wp.vec3(0.0, 0.0, required_up[index])
    moments[w, index] = desired
    omega[w, index] = R * angular
    budget = float(0.0)  # noqa: UP018
    axes = Rows()
    arms = Rows()
    prior = Rows()
    lo = Digits()
    hi = Digits()
    delta = rate * float(period) * dt
    for i in range(n):
        last = target[w, i]
        # A detached DOT retains its existing servo load. It contributes
        # no contact force, no torque and no available budget to the solver.
        budget += fixed[w, i]
        if loads[w, t, i] >= threshold and wp.length(inward[w, t, i]) > 0.99:
            axis = inward[w, t, i]
            axes[i] = axis
            arms[i] = (patches[w, t, i] - center) / length
            prev = measured[w, t, i]
            if index > 0 and wp.length(solution[w, index - 1, i]) > 0.0:
                prev = solution[w, index - 1, i]
            prior[i] = prev
            lo[i] = wp.max(lower, last - delta)
            hi[i] = wp.min(upper, last + delta)
        else:
            budget -= last
    solve(axes, arms, prior, lo, hi, budget, upward[2], desired / length, mu, n, slot + 1, logs, index)
    rec = logs[slot, index]
    err_f = -upward
    err_t = -desired
    for i in range(n):
        j = 5 * slot + i
        force = wp.vec3(rec[j, 0], rec[j, 1], rec[j, 2])
        if hi[i] > 0.0:
            target[w, i] = rec[j, 3]
        commands[w, index, i] = target[w, i]
        solution[w, index, i] = force
        err_f += force
        err_t += length * wp.cross(arms[i], force)
    force_error[w, index] = err_f
    torque_error[w, index] = err_t


@wp.kernel
def follow_tangent(
    tick: wp.array(dtype=int),
    gate: int,
    period: int,
    launch: wp.array(dtype=int),
    limit: float,
    step: float,
    threshold: float,
    loads: wp.array3d(dtype=float),
    inward: wp.array3d(dtype=wp.vec3),
    measured: wp.array3d(dtype=wp.vec3),
    solution: wp.array3d(dtype=wp.vec3),
    ctrl: wp.array2d(dtype=float),
    correction: wp.array3d(dtype=wp.vec3),
):
    # Apply the same S tangential correction to S and all four HQP worlds.
    slot, i = wp.tid()
    w = slot + 2
    t = tick[0]
    if t <= gate or launch[w] == 0 or loads[w, t - 1, i] < threshold:
        return
    commanded = solution[w, (t - 1 - gate) // period, i]
    axis = inward[w, t - 1, i]
    if wp.length(commanded) == 0.0 or wp.length(axis) < 0.99:
        return
    error = commanded - measured[w, t - 1, i]
    goal = bounded(GAIN * (error - wp.dot(error, axis) * axis), TANGENT_CAP)
    last = correction[w, t - 1, i]
    last = last - wp.dot(last, axis) * axis
    change = last + bounded(goal - last, step)
    correction[w, t, i] = change
    j = 3 * i
    motor = wp.vec3(ctrl[w, j], ctrl[w, j + 1], ctrl[w, j + 2])
    cmd = bounded(motor + change, limit)
    ctrl[w, j] = cmd[0]
    ctrl[w, j + 1] = cmd[1]
    ctrl[w, j + 2] = cmd[2]
