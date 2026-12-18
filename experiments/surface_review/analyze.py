"""Analyze archived G trials without re-stepping simulation or changing source files."""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "runs/surface_lift_G"
OUT = ROOT / "runs/surface_lift_G_review"


def get_case(row):
    trace = SOURCE / row["traces"] / "dot/gpu"
    with np.load(trace / "batch.npz", allow_pickle=False) as f:
        data = {
            k: f[k][0]
            for k in ("position", "rotation", "matched", "normal", "bottom", "conditions", "goals", "forces")
        }
        data.update(time=f["time_s"], phases=f["phases"], lift=bool(f["lift"][0]))
    summary = json.loads((trace / "summary.json").read_text())
    data.update(weight=summary["weight_n"], names=summary["trials"][0]["finger_names"])
    data["height"] = 100 * np.minimum(data["bottom"], data["bottom"] - data["bottom"][0])
    return data


def first(mask, offset, length=1):
    """Start of first run of length observations, or None."""
    window = np.convolve(mask[offset:].astype(int), np.ones(length, dtype=int), mode="valid")
    ids = np.flatnonzero(window == length)
    return int(offset + ids[0]) if len(ids) else None


def analyze(row, data):
    t = data["time"]
    gate = int(np.flatnonzero(data["phases"] == "squeeze")[-1])
    h = data["height"]
    table, up, overlap = data["conditions"].T
    weight = data["weight"]
    matched, normal = data["matched"], data["normal"]
    supported = (table >= 0.1) | (np.maximum.accumulate(table >= 0.1) & (up >= max(weight - 0.1, weight / 2)))
    all_touch = (matched >= 0.05).all(axis=1)
    ready = supported & all_touch & (overlap < 0.05)
    assert t[gate] == 0.75 and data["lift"] == bool(ready[gate]) == (row["lift_started"] == "True")
    zero = normal[gate] == 0
    weak = (normal[gate] > 0) & (normal[gate] < 0.05)
    off = (normal[gate] >= 0.05) & (matched[gate] == 0)
    issues = [
        label
        for label, value in (
            ("absent", zero.any()),
            ("weak", weak.any()),
            ("outside", off.any()),
            ("interference", overlap[gate] >= 0.05),
            ("support", not supported[gate]),
        )
        if value
    ]
    missing = [data["names"][i] for i in np.flatnonzero(matched[gate] < 0.05)]
    squeeze = data["phases"] == "squeeze"
    delta = data["position"] - data["position"][gate]
    cos = (np.einsum("tij,ij->t", data["rotation"], data["rotation"][gate]) - 1) / 2
    tilt = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    a = {
        "case": row["case"],
        "fingers": row["fingers"],
        "balanced": row["balanced"],
        "stage": row["stage"],
        "traces": row["traces"],
        "started": data["lift"],
        "gate_issues": "|".join(issues),
        "missing_tips": "|".join(missing),
        "missing_count": len(missing),
        "earlier_ready": bool((ready & squeeze)[:gate].any()),
        "ready_next_100ms": bool(ready[gate + 1 : gate + 51].any()) if not data["lift"] else None,
        "gate_support": bool(supported[gate]),
        "gate_interference_n": float(overlap[gate]),
        "gate_min_matched_n": float(matched[gate].min()),
        "gate_min_normal_n": float(normal[gate].min()),
        "weight_n": weight,
    }
    if not data["lift"]:
        a["diagnosis"] = "no_start"
        return a
    peak = gate + int(h[gate:].argmax())
    end = t >= t[-1] - 0.4 - 1e-8
    final = float(h[-1])

    def ms(k):
        return round((t[k] - t[gate]) * 1000) if k is not None else None

    def lost(ok):
        return ms(first(~ok, gate + 1, 11))

    def turn(k):
        return float(tilt[k])

    peak_h = float(h[peak])
    a.update(
        peak_cm=peak_h,
        peak_ms=ms(peak),
        final_cm=final,
        fall_cm=peak_h - final,
        peak_angle_deg=turn(peak),
        max_angle_deg=float(tilt[gate:].max()),
        xy_max_mm=float(np.linalg.norm(delta[gate:, :2], axis=1).max() * 1000),
        lost_matched_ms=lost(all_touch),
        lost_normal_ms=lost((normal >= 0.05).all(axis=1)),
        first_drift_ms=ms(first(((normal >= 0.05) & (matched == 0)).any(axis=1), gate + 1, 11)),
        returned_ms=ms(first(table >= 0.1, peak, 11)) if peak_h >= 3 else None,
        initial_up_ratio=float(up[gate + 51 : gate + 101].mean() / weight),
        initial_total_up_ratio=float(
            data["forces"][gate + 51 : gate + 101, :, 2].sum(axis=1).mean() / weight
        ),
        initial_raw_ratio=float((normal[gate + 51 : gate + 101] >= 0.05).all(axis=1).mean()),
        initial_matched_ratio=float(all_touch[gate + 51 : gate + 101].mean()),
        initial_slip_mm=float(np.linalg.norm(delta[gate + 100, :2]) * 1000),
        initial_angle_deg=turn(gate + 100),
        end_min_cm=float(h[end].min()),
        end_min_up_ratio=float(up[end].min() / weight),
        end_min_total_up_ratio=float(data["forces"][end, :, 2].sum(axis=1).min() / weight),
        end_min_matched_n=float(matched[end].min()),
        end_min_normal_n=float(normal[end].min()),
        end_max_table_n=float(table[end].max()),
        end_max_interference_n=float(overlap[end].max()),
    )
    # Keep the archived success verdict. Separate returned objects from height-only holds.
    if row["dot_gpu"] == "True":
        diagnosis = "success"
    elif peak_h < 0.1:
        diagnosis = "below_1mm"
    elif peak_h < 3:
        diagnosis = "1mm_to_below_3cm"
    elif a["returned_ms"] is not None and final < 1:
        diagnosis = "back_on_table"
    elif a["end_min_cm"] >= 8:
        diagnosis = "height_held_failed_contact"
    else:
        diagnosis = "reached_3cm_no_8cm_hold"
    a["diagnosis"] = diagnosis
    a["physical_hold_diagnostic"] = (
        a["end_min_cm"] >= 8
        and a["end_max_table_n"] < 0.1
        and a["end_max_interference_n"] < 0.05
        and a["end_min_total_up_ratio"] >= 0.5
    )
    # A sustained loss may change type over time. Report conditions at its first sample.
    loss = first(~all_touch, gate + 1, 11)
    if loss is not None:
        bad = matched[loss] < 0.05
        a["loss_weak_tips"] = "|".join(data["names"][i] for i in np.flatnonzero(bad & (normal[loss] < 0.05)))
        a["loss_outside_tips"] = "|".join(
            data["names"][i] for i in np.flatnonzero(bad & (normal[loss] >= 0.05))
        )
        a["loss_height_cm"] = float(h[loss])
        if a["returned_ms"] is not None:
            a["loss_to_return_ms"] = a["returned_ms"] - ms(loss)
    return a


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (SOURCE / "comparison.csv").open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["dot_gpu"] in ("True", "False")]
    results = [analyze(row, get_case(row)) for row in rows]
    with (OUT / "diagnostics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in results for k in r)))
        writer.writeheader()
        writer.writerows(results)
    print("Archived traces checked", len(results))


if __name__ == "__main__":
    main()
