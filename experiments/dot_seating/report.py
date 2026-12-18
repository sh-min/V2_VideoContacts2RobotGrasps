"""Distinguish raw contact, load, spatial match, launch and strict lift."""

import numpy as np

from experiments.online_force.report import metrics, write_report
from experiments.online_force.study import key
from video_grasps.gpu_lift.heights import measure
from video_grasps.stage05_lift import LiftCriteria

from . import ARMS
from .cohort import gate_index


def evaluate(job, batch):
    g = gate_index(batch)
    if tuple(batch["arms"]) != ARMS:
        raise ValueError("Wrong arm order")
    result = {"status": "ok"}
    weight = float(batch["weight_n"])
    missing = np.zeros(job["fingers"], dtype=bool)
    missing[job["missing"]] = True
    threshold = LiftCriteria().contact_threshold_n
    for w, tag in enumerate(ARMS):
        raw = batch["normal"][w, g]
        matched = batch["matched"][w, g]
        zero = raw == 0
        if (raw < 0).any():
            raise ValueError("Negative gate normal force")
        row = metrics(batch, w, weight)
        height = measure(batch, w, weight)
        row.update(
            zero_tips=int(zero.sum()),
            new_zero=int((~missing & zero).sum()),
            same_missing=bool(np.array_equal(zero, missing)),
            recovered=int((missing & (raw >= threshold)).sum()),
            recovered_at_site=int((missing & (matched >= threshold)).sum()),
            zero_free=bool((raw > 0).all()),
            normal_ok=bool((raw >= threshold).all()),
            matched_ok=bool((matched >= threshold).all()),
            matched_20ms=bool((batch["matched"][w, g - 10 : g + 1] >= threshold).all()),
            min_normal_n=float(raw.min()),
            min_matched_n=float(matched.min()),
            interference_n=float(batch["conditions"][w, g, 2]),
            normal_n=" ".join(f"{x:.6g}" for x in raw),
            matched_n=" ".join(f"{x:.6g}" for x in matched),
            strict_3=bool(height.get("strict_3", False)),
            strict_5=bool(height.get("strict_5", False)),
        )
        result.update({tag + "_" + k: v for k, v in row.items()})
    return result


def summarize(root, jobs, done, write=False):
    rows = []
    for j in jobs:
        row = done.get(key(j), {"status": "pending"})
        rows.append(
            dict(
                case=j["case"],
                fingers=j["fingers"],
                missing=len(j["missing"]),
                missing_indices=" ".join(map(str, j["missing"])),
                never=len(j["never"]),
                **row,
            )
        )
    ok = [r for r in rows if r["status"] == "ok"]
    errors = sum(r["status"] == "error" for r in rows)
    missing = sum(r["missing"] for r in ok)
    lines = [
        "# G DOT seating at μ = 1.4",
        "",
        "Archived A achieved strict 8 cm in 554/1336 cases. Of 1280 valid trials, 185 never launched.",
        "This diagnostic covers only 86 no-starts with exactly zero raw normal force on at least one DOT.",
        f"Completed {len(ok)}/{len(rows)}. Errors {errors}. Original missing DOTs in completed cases {missing}/139.",
        f"Rerun A reproduced the exact missing DOT set in {sum(r['A_same_missing'] for r in ok)}/{len(ok)} cases."
        if ok
        else "No paired results yet.",
        "",
        "Counts use completed cases. The first two columns after the arm count individual DOTs.",
        "Recovered requires ≥0.05 N at the assigned site. New zeros refer to originally nonzero DOTs.",
        "",
        "| Arm | Recovered / missing | New zeros | No zero | All ≥0.05 N | All at site | At site 20 ms | Launch | Strict 3 cm | Strict 5 cm | Strict 8 cm |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag in ARMS:

        def count(field, arm=tag):
            return sum(r[arm + "_" + field] for r in ok)

        fields = (
            "zero_free",
            "normal_ok",
            "matched_ok",
            "matched_20ms",
            "started",
            "strict_3",
            "strict_5",
            "strict_8",
        )
        rates = " | ".join(f"{count(k)}/{len(ok)}" if ok else "–" for k in fields)
        lines.append(f"| {tag} | {count('recovered_at_site')}/{missing} | {count('new_zero')} | {rates} |")
    lines += [
        "",
        "## Paired changes against rerun A",
        "",
        "Each cell gives gains / losses on the same cases.",
        "",
        "| Arm | No zero | At site | Launch | Strict 8 cm |",
        "|---|---:|---:|---:|---:|",
    ]
    for tag in ARMS[1:]:
        changes = []
        for field in ("zero_free", "matched_ok", "started", "strict_8"):
            a, b = "A_" + field, tag + "_" + field
            changes.append(f"{sum(r[b] and not r[a] for r in ok)} / {sum(r[a] and not r[b] for r in ok)}")
        lines.append("| " + tag + " | " + " | ".join(changes) + " |")
    lines += [
        "",
        "## By hand",
        "",
        "| Fingers | Arm | Done / selected | No zero | At site | Launch | Strict 8 cm |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for n in sorted({r["fingers"] for r in rows}):
        group = [r for r in ok if r["fingers"] == n]
        total = sum(r["fingers"] == n for r in rows)
        for tag in ARMS:
            counts = " | ".join(
                str(sum(r[tag + "_" + k] for r in group))
                for k in ("zero_free", "matched_ok", "started", "strict_8")
            )
            lines.append(f"| {n} | {tag} | {len(group)}/{total} | {counts} |")
    if write:
        write_report(root, rows, lines)
    print("\n".join(lines[:15]))
