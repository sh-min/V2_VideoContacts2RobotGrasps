"""CUDA feedback and projected-gradient force allocation for two to five DOTs."""

# Warp requires typed mutable scalars in loops.
# ruff: noqa: UP018
import warp as wp

from . import Gains

Rows = wp.types.matrix(shape=(5, 3), dtype=wp.float32)
Digits = wp.types.vector(length=5, dtype=wp.float32)
# Constants are pinned by the experiment manifest.
CFG = Gains()
FREQ = wp.constant(CFG.frequency)
DAMP = wp.constant(2.0 * CFG.frequency * CFG.damping_ratio)
MOMENT_LIMIT = wp.constant(CFG.max_moment_ratio)
REG = wp.constant(CFG.smoothing)
GAIN = wp.constant(CFG.tangent_gain)
TANGENT_CAP = wp.constant(CFG.tangent_limit_n)


@wp.func
def bounded(v: wp.vec3, cap: float):
    return v * wp.min(1.0, cap / wp.max(wp.length(v), 1.0e-12))


@wp.func
def restoration(R: wp.mat33, reference: wp.mat33, omega_body: wp.vec3, inertia: wp.mat33, scale: float):
    # Shortest rotation from the gate to the current pose, in world axes.
    q = wp.quat_from_matrix(R * wp.transpose(reference))
    if q[3] < 0.0:
        q = -q
    v = wp.vec3(q[0], q[1], q[2])
    s = wp.length(v)
    e = v * (2.0 * wp.atan2(s, q[3]) / wp.max(s, 1.0e-12))
    alpha = -(FREQ * FREQ) * e - DAMP * (R * omega_body)
    return bounded(R * (inertia * (wp.transpose(R) * alpha)), MOMENT_LIMIT * scale)


@wp.func
def normal_projection(x: float, r: float, mu: float, lo: float, hi: float):
    # Euclidean projection onto a truncated circular friction cone.
    a = x
    if mu * x < r:
        a = (x + mu * r) / (1.0 + mu * mu)
    return wp.clamp(a, lo, hi)


@wp.func
def project(trial: Rows, axes: Rows, lo: Digits, hi: Digits, budget: float, mu: float, n: int):
    # Subtract one dual variable from all axial components. Their projected
    # sum is monotone, so a single bisection enforces the total load.
    z = Digits()
    radius = Digits()
    tangents = Rows()
    lower = float(1.0e20)
    upper = float(-1.0e20)
    for i in range(n):
        z[i] = wp.dot(trial[i], axes[i])
        tangent = trial[i] - z[i] * axes[i]
        radius[i] = wp.length(tangent)
        tangents[i] = tangent
        lower = wp.min(lower, z[i] - hi[i] + mu * wp.max(0.0, radius[i] - mu * hi[i]))
        upper = wp.max(upper, z[i] - lo[i] + mu * wp.max(0.0, radius[i] - mu * lo[i]))
    for j in range(22):
        mid = (lower + upper) * 0.5
        total = float(0.0)
        for i in range(n):
            total += normal_projection(z[i] - mid, radius[i], mu, lo[i], hi[i])
        if total > budget:
            lower = mid
        else:
            upper = mid
    result = Rows()
    levels = Digits()
    for i in range(n):
        level = normal_projection(z[i] - (lower + upper) * 0.5, radius[i], mu, lo[i], hi[i])
        result[i] = level * axes[i] + bounded(tangents[i], mu * level)
        levels[i] = level
    return result, levels


@wp.func
def allocate(
    axes: Rows,
    arms: Rows,
    prior: Rows,
    lo: Digits,
    hi: Digits,
    budget: float,
    force: wp.vec3,
    torque_scaled: wp.vec3,
    mu: float,
    n: int,
    iterations: int,
):
    # arms and torque are divided by the same characteristic length.
    # The sum below bounds the Hessian spectral norm including regularization.
    lip = float(n) + REG
    for i in range(n):
        lip += wp.dot(arms[i], arms[i])
    f = prior
    levels = Digits()
    for step in range(iterations):
        df = -force
        dm = -torque_scaled
        for i in range(n):
            df += f[i]
            dm += wp.cross(arms[i], f[i])
        proposal = Rows()
        for i in range(n):
            grad = df + wp.cross(dm, arms[i]) + REG * (f[i] - prior[i])
            proposal[i] = f[i] - grad / lip
        f, levels = project(proposal, axes, lo, hi, budget, mu, n)
    return f, levels


@wp.kernel
def plan(
    tick: wp.array(dtype=int),
    gate: int,
    period: int,
    n: int,
    iterations: int,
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
):
    w = wp.tid() + 1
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
    budget = float(0.0)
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
            prior[i] = last * axis + bounded(prev - wp.dot(prev, axis) * axis, mu * last)
            lo[i] = wp.max(lower, last - delta)
            hi[i] = wp.min(upper, last + delta)
        else:
            budget -= last
    forces, levels = allocate(axes, arms, prior, lo, hi, budget, upward, desired / length, mu, n, iterations)
    err_f = -upward
    err_t = -desired
    for i in range(n):
        if hi[i] > 0.0:
            target[w, i] = levels[i]
        commands[w, index, i] = target[w, i]
        solution[w, index, i] = forces[i]
        err_f += forces[i]
        err_t += length * wp.cross(arms[i], forces[i])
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
    # S alone adds measured tangential-force feedback to the existing servo.
    w = 2
    i = wp.tid()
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
