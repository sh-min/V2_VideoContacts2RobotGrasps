"""Cumulative height and contact criteria for selected GPU DOT trials."""

import json

import numpy as np

LEVELS = (3, 5, 8)


def measure(batch, trial, weight):
    """Follow the original selected trial, including a possible early launch."""
    if not batch["lift"][trial]:
        return {"status": "no_start"}
    phases = batch["phases"]
    if phases.ndim == 2:
        phases = phases[trial]
    start = int(np.flatnonzero(phases == "lift")[0]) - 1
    end = int(np.flatnonzero(phases == "hold")[-1]) + 1
    times = batch["time_s"][:end]
    first = int(np.searchsorted(times, times[-1] - 0.4 - 1e-9))
    if start < 0 or not np.all(phases[first:end] == "hold") or times[-1] - times[first] < 0.4 - 1e-9:
        raise ValueError("Expected a lift followed by at least 0.4 s of recorded hold")

    bottom = batch["bottom"][trial, :end].astype(float)
    height = np.minimum(bottom, bottom - bottom[0])
    table, upward, interference = batch["conditions"][trial, :end].astype(float).T
    matched = batch["matched"][trial, first:end]
    supported = bool(
        (table[first:] < 0.1).all() and (upward[first:] >= 0.5 * weight).all()
        and (interference[first:] < 0.05).all() and (matched >= 0.05).all()
    )
    peak = start + int(np.argmax(height[start:]))
    maximum = float(height[peak])
    minimum = float(height[first:].min())
    result = dict(
        status="started", peak_cm=100 * maximum, final_min_cm=100 * minimum,
        peak_ms=round(1000 * (times[peak] - times[start]), 3),
        table_return=bool(table[peak] == 0 and (table[peak + 1:] > 0).any()),
    )
    for cm in LEVELS:
        result[f"reach_{cm}"] = maximum + 1e-9 >= cm / 100
        result[f"hold_{cm}"] = minimum + 1e-9 >= cm / 100
        result[f"strict_{cm}"] = result[f"hold_{cm}"] and supported
    result["status"] = next(
        (f"strict_{cm}" for cm in reversed(LEVELS) if result[f"strict_{cm}"]),
        "failed_hold_or_contact" if result["reach_3"] else "below_3",
    )
    return result


def score_trace(root, arm, key, row, mode):
    folder = root / arm / row["traces"] / "dot/gpu"
    if json.loads((folder / "summary.json").read_text()).get("normal_damping", "absolute") != mode:
        raise ValueError(f"Wrong controller trace for {arm} {key}")
    with np.load(folder / "batch.npz", allow_pickle=False) as trace:
        if (
            row["gpu_selected"] != 0 or len(trace["lift"]) != 1
            or bool(trace["lift"][0]) != row["lift_started"]
            or not np.allclose(trace["loads"][0], row["normal_loads_n"], rtol=0, atol=1e-8)
        ):
            raise ValueError(f"Unpaired damping trace for {arm} {key}")
        scores = measure(trace, 0, row["weight_n"])
    if scores.get("strict_8", False) != row["dot_gpu"]:
        raise ValueError(f"8 cm criterion disagrees with saved verdict for {arm} {key}")
    row["height_status"] = scores.pop("status")
    row.update(scores)
