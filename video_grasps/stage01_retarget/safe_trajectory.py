"""Select collision-free postures after temporal filtering of native finger commands."""

import numpy as np


def safe_filtered_controls(raw, preferred, control_bounds, slew_rates, dt, is_safe):
    """Keep the Gaussian-filtered trajectory wherever joint and collision limits permit.

    Inputs are native actuator commands (frames × controls), per-control position
    bounds and slew rates, and actual elapsed seconds between consecutive frames.
    The caller's is_safe(control) checks a static pose at the precision used for
    rendering. Returned fractions give the share of the filtered command retained
    in each frame. The guarantee applies to the recorded poses.

    If filtering introduces a violation, evaluate five postures per frame, from
    the filtered to the original fitted posture. Dynamic programming minimizes
    squared displacement from the filtered commands in units of each control's
    range, admitting only slew-feasible transitions. All original postures are
    checked as a connected fallback, so local smoothing choices cannot block a
    later frame. Each candidate receives its own collision check.
    """
    raw = np.asarray(raw, dtype=float)
    preferred = np.asarray(preferred, dtype=float)
    bounds = np.asarray(control_bounds, dtype=float)
    rates = np.asarray(slew_rates, dtype=float)
    dt = np.asarray(dt, dtype=float)
    if raw.ndim != 2 or not raw.size or preferred.shape != raw.shape:
        raise ValueError('Expected nonempty matching raw and filtered control trajectories')
    frames, controls = raw.shape
    if bounds.shape != (controls, 2) or rates.shape != (controls,) or dt.shape != (frames - 1,):
        raise ValueError('Control bounds, slew rates and frame durations must match the trajectories')
    if not all(np.isfinite(a).all() for a in (raw, preferred, bounds, rates, dt)):
        raise ValueError('Nonfinite trajectory or control limits')
    lower, upper = bounds.T
    if np.any(upper <= lower) or np.any(rates <= 0) or np.any(dt <= 0):
        raise ValueError('Expected ordered control bounds, positive rates and positive frame durations')

    # Allow floating-point roundoff when reconstructing commands exactly at
    # a position or slew boundary from their normalized representation.
    tol = 32 * np.finfo(float).eps * np.maximum(1., np.max(np.abs(bounds), axis=1))
    step_limit = dt[:, None] * rates + tol
    if np.any(raw < lower - tol) or np.any(raw > upper + tol):
        raise ValueError('Raw fallback trajectory exceeds native control bounds')
    if np.any(np.abs(np.diff(raw, axis=0)) > step_limit):
        raise ValueError('Raw fallback trajectory exceeds native slew rates')
    for i, command in enumerate(raw):
        if not is_safe(command):
            raise ValueError(f'Raw fallback trajectory contains a colliding posture at row {i}')

    in_range = ((preferred >= lower - tol) & (preferred <= upper + tol)).all(axis=1)
    identical = (raw == preferred).all(axis=1)
    preferred_safe = np.array([ok and (same or is_safe(command)) for command, ok, same
                               in zip(preferred, in_range, identical)], dtype=bool)
    if preferred_safe.all() and np.all(np.abs(np.diff(preferred, axis=0)) <= step_limit):
        return preferred.copy(), np.ones(frames)

    fractions = np.array([1., .75, .5, .25, 0.])
    candidates = (1. - fractions[None, :, None]) * raw[:, None, :] + fractions[None, :, None] * preferred[:, None, :]
    candidates[identical] = raw[identical, None, :]
    allowed = ((candidates >= lower - tol) & (candidates <= upper + tol)).all(axis=2)
    allowed[:, 0] = preferred_safe
    for i in np.flatnonzero(~identical):
        for j in range(1, len(fractions) - 1):
            if allowed[i, j]:
                allowed[i, j] = is_safe(candidates[i, j])

    # Clipping the cost reference keeps even an out-of-range filtered command
    # meaningful as a desired position at the nearest native limit.
    reference = np.clip(preferred, lower, upper)
    error = (np.clip(candidates, lower, upper) - reference[:, None, :]) / (upper - lower)
    cost = np.sum(error**2, axis=2)
    cost[~allowed] = np.inf
    predecessor = np.zeros((frames, len(fractions)), dtype=int)
    rows = np.arange(len(fractions))
    for i, limit in enumerate(step_limit, 1):
        changes = candidates[i, :, None, :] - candidates[i - 1, None, :, :]
        reachable = (np.abs(changes) <= limit).all(axis=2)
        prior_cost = np.where(reachable, cost[i - 1], np.inf)
        predecessor[i] = np.argmin(prior_cost, axis=1)
        cost[i] += prior_cost[rows, predecessor[i]]

    path = np.empty(frames, dtype=int)
    path[-1] = np.argmin(cost[-1])
    if not np.isfinite(cost[-1, path[-1]]):
        raise RuntimeError('Collision-free raw fallback became unreachable')
    for i in range(frames - 1, 0, -1):
        path[i - 1] = predecessor[i, path[i]]
    return candidates[np.arange(frames), path], fractions[path]
