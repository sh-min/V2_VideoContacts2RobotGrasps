"""Paired hand diagnostics on the recorded I clock, without running MuJoCo."""

import numpy as np

from video_grasps.stage05_lift import LiftCriteria

_DT = 0.002
# The initial observation at t=0 belongs to settle. The 600 ms approach is
# inserted before squeeze in video_grasps.compare.transfer.reference.
_PHASES = np.repeat(["settle", "approach", "squeeze", "lift", "hold"], [151, 300, 225, 500, 425])
_FINGERS = {
    2: ("right", "left"),
    3: ("index", "middle", "thumb"),
    4: ("if", "mf", "rf", "th"),
    5: ("ff", "mf", "rf", "lf", "th"),
}


def _numeric(archive, key, shape):
    if key not in archive:
        raise ValueError(f"Missing {key} in hand archive")
    values = archive[key]
    if values.shape != shape or values.dtype.kind not in "fiu" or not np.isfinite(values).all():
        raise ValueError(f"Invalid {key} in hand archive")
    return values


def _rmse(vectors):
    return float(np.sqrt(np.mean(np.sum(vectors**2, axis=1))))


def measure(fit_path, native_path, weight_n):
    """Measure one DOT-success hand replay. Pad coverage never gates physical success."""
    if not np.isfinite(weight_n) or weight_n <= 0:
        raise ValueError("Expected a positive weight in newtons")
    size = len(_PHASES)
    with np.load(native_path, allow_pickle=False) as trace:
        if not np.array_equal(trace.get("reference"), "dot_success"):
            raise ValueError("Expected a measured DOT-success trial")
        times = _numeric(trace, "time_s", (size,))
        if not np.allclose(times, _DT * np.arange(size), rtol=0, atol=1e-9) or not np.array_equal(
            trace.get("phase"), _PHASES
        ):
            raise ValueError("Changed native phase or clock")
        fingers = trace.get("finger_names", np.empty(0))
        n = fingers.size
        if n not in _FINGERS or not np.array_equal(fingers, _FINGERS[n]):
            raise ValueError("Unexpected finger labels or pad order")
        loads = _numeric(trace, "tip_load_n", (size, n))
        hand = _numeric(trace, "hand_force_world_n", (size, 3))
        target = _numeric(trace, "target_world_n", (size, n, 3)).sum(axis=1)
        moment = _numeric(trace, "hand_moment_world_nm", (size, 3))
        target_moment = _numeric(trace, "target_moment_world_nm", (size, 3))
        table = _numeric(trace, "table_n", (size,))
        hand_table = _numeric(trace, "hand_table_n", (size,))
        height = np.minimum(_numeric(trace, "rise_m", (size,)), _numeric(trace, "clearance_m", (size,)))
        recorded = trace.get("physical_hold_valid")

    with np.load(fit_path, allow_pickle=False) as fit:
        error = 1000 * _numeric(fit, "error", (n,))
        gap = 1000 * _numeric(fit, "gap", (n,))
    if np.any(error < 0):
        raise ValueError("Expected nonnegative IK distances")

    criteria = LiftCriteria()
    lift = _PHASES == "lift"
    start = int(np.flatnonzero(lift)[0])
    # [100, 200) ms from the first lift sample. This window is for diagnosis only.
    window = slice(start + 50, start + 100)
    up = float(hand[window, 2].mean() / weight_n)
    contact = loads[:start] >= criteria.contact_threshold_n
    last = contact[-1]
    # Same physical verdict as compare.transfer, independent of contact completeness.
    valid = (
        (_PHASES == "hold")
        & (table < criteria.support_threshold_n)
        & (hand_table < criteria.contact_threshold_n)
        & (hand[:, 2] >= criteria.min_upward_weight_fraction * weight_n)
        & (height >= criteria.success_height_m)
    )
    if not np.array_equal(valid, recorded):
        raise ValueError("Changed physical hold mask or weight")
    count = int(np.count_nonzero(np.cumprod(valid[::-1])))
    final_s = max(0, count - 1) * _DT
    supported = np.any(table[_PHASES == "settle"] >= criteria.support_threshold_n)
    peak_cm = float(100 * height[start:].max())
    return {
        "fit_max_mm": float(error.max()),
        "fit_mean_mm": float(error.mean()),
        "gap_abs_mm": float(np.abs(gap).max()),
        "penetration_mm": max(0.0, float(-gap.min())),
        "gap_mm": max(0.0, float(gap.max())),
        "pre_count": int(last.sum()),
        "missing_pre": bool(not contact.any(axis=0).all()),
        "pre_pair": bool(last[-1] and last[:-1].any()),
        "up_ratio": up,
        "target_ratio": float(target[window, 2].mean() / weight_n),
        "table_ratio": float(table[window].mean() / weight_n),
        "weak_up": up < criteria.min_upward_weight_fraction,
        "peak_cm": peak_cm,
        "reach_3": peak_cm >= 3,
        "reach_5": peak_cm >= 5,
        "reach_8": peak_cm >= 8,
        "success": bool(supported and final_s + 1e-9 >= criteria.success_hold_s),
        "final_hold_s": final_s,
        "force_rmse_n": _rmse(hand[lift] - target[lift]),
        "moment_rmse_nm": _rmse(moment[lift] - target_moment[lift]),
    }
