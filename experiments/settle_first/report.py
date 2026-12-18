"""Keep table exclusions, transferred-hand checks and DOT lifts separate."""

import numpy as np

from experiments.dot_seating.cohort import gate_index
from experiments.online_force.report import metrics, write_report
from experiments.online_force.study import key
from video_grasps.gpu_lift.heights import measure
from video_grasps.stage05_lift import LiftCriteria

from . import ARMS

FIELDS = ("zero_free", "matched_ok", "started", "strict_3", "strict_5", "strict_8", "hand_and_strict_8")


def evaluate(job, batch, info):
    gate = gate_index(batch)
    expected = ARMS if info["table_clear"] else ARMS[:1]
    if tuple(batch["arms"]) != expected:
        raise ValueError("Inconsistent DOT presence or table result")
    result = {k: v for k, v in info.items() if k not in ("hand", "qp")}
    check = info["hand"]
    result.update(
        status="ok",
        hand_ok=check["passed"],
        hand_fail=" ".join(check["failed"]),
        hand_table_mm=check["table_mm"],
        hand_max_pad_mm=check["max_pad_mm"],
    )
    weight = float(batch["weight_n"])
    threshold = LiftCriteria().contact_threshold_n
    missing = np.zeros(job["fingers"], dtype=bool)
    missing[job["missing"]] = True
    for i, tag in enumerate(ARMS):
        if tag not in expected:
            result.update({tag + "_" + k: False for k in FIELDS})
            result[tag + "_status"] = "table_blocked"
            result[tag + "_recovered"] = 0
            continue
        row = metrics(batch, i, weight)
        height = measure(batch, i, weight)
        raw = batch["normal"][i, gate]
        match = batch["matched"][i, gate]
        row.update(
            status="evaluated",
            zero_free=bool((raw > 0).all()),
            zero_tips=int((raw == 0).sum()),
            matched_ok=bool((match >= threshold).all()),
            matched_20ms=bool((batch["matched"][i, gate - 10 : gate + 1] >= threshold).all()),
            recovered=int((missing & (match >= threshold)).sum()),
            new_zero=int(((~missing) & (raw == 0)).sum()),
            min_normal_n=float(raw.min()),
            normal_n=" ".join(f"{x:.6g}" for x in raw),
            matched_n=" ".join(f"{x:.6g}" for x in match),
            strict_3=bool(height.get("strict_3", False)),
            strict_5=bool(height.get("strict_5", False)),
            hand_and_strict_8=bool(row["strict_8"] and (tag == "A" or check["passed"])),
        )
        result.update({tag + "_" + k: v for k, v in row.items()})
    return result


def summarize(root, jobs, done, write=False):
    rows = []
    for job in jobs:
        rows.append(
            {
                "case": job["case"],
                "fingers": job["fingers"],
                "old_success": job["old_success"],
                "old_started": job["old_started"],
                "missing": len(job["missing"]),
                **done.get(key(job), {"status": "pending"}),
            }
        )
    ok = [r for r in rows if r["status"] == "ok"]
    n = len(ok)
    errors = sum(r["status"] == "error" for r in rows)
    missing = sum(r["missing"] for r in ok)
    lines = [
        "# G object-first placement at μ = 1.4",
        "",
        "Archived A achieved strict 8 cm in 554/1336 cases. 1280 trials were valid. 86 had a missing contact at launch time.",
        f"Completed {n}/{len(rows)}. Errors {errors}. Table blocked {sum(not r['table_clear'] for r in ok)}. Transferred hand failed {sum(not r['hand_ok'] for r in ok)}.",
        "A reruns the original order. P uses object-first placement and frozen loads. Q replans loads at that same pose.",
        "Table-blocked trials count as placement failures. Hand checks use the closed pose only. The last column requires both hand feasibility and a strict 8 cm DOT lift.",
        "",
        "| Arm | Recovered DOTs | No zero | All at site | Launch | Strict 3 cm | Strict 5 cm | Strict 8 cm | Hand + 8 cm |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag in ARMS:
        rates = [f"{sum(r[tag + '_' + k] for r in ok)}/{n}" if n else "–" for k in FIELDS]
        rec = f"{sum(r[tag + '_recovered'] for r in ok)}/{missing}" if missing else "–"
        lines.append("| " + " | ".join([tag, rec, *rates]) + " |")
    print("\n".join(lines))
    lines += [
        "",
        "## Paired results",
        "",
        "All counts are on the same completed cases. Recovered DOTs require ≥0.05 N within 8 mm of the assigned site.",
        "",
        "| Comparison | Metric | Both pass | Gained | Lost | Both fail |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for left, right in (("A", "P"), ("A", "Q"), ("P", "Q")):
        for metric in ("matched_ok", "started", "strict_8", "hand_and_strict_8"):
            pairs = [(r[left + "_" + metric], r[right + "_" + metric]) for r in ok]
            lines.append(
                f"| {left} → {right} | {metric} | {pairs.count((True, True))} | {pairs.count((False, True))} | {pairs.count((True, False))} | {pairs.count((False, False))} |"
            )
    lines += [
        "",
        "## Per hand",
        "",
        "| Fingers | Arm | Done / selected | Launch | Strict 8 cm | Hand + 8 cm |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for fingers in sorted({r["fingers"] for r in rows}):
        sub = [r for r in ok if r["fingers"] == fingers]
        total = sum(r["fingers"] == fingers for r in rows)
        for tag in ARMS:
            counts = " | ".join(
                str(sum(r[tag + "_" + k] for r in sub)) for k in ("started", "strict_8", "hand_and_strict_8")
            )
            lines.append(f"| {fingers} | {tag} | {len(sub)}/{total} | {counts} |")
    if write:
        write_report(root, rows, lines)
