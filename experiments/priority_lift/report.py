"""Paired gate, orientation, torque, contact-loss and height diagnostics."""

import numpy as np

from experiments.dot_seating.cohort import gate_index
from experiments.online_force.report import metrics, write_report
from experiments.online_force.study import key
from video_grasps.gpu_lift.force_qp import ForceSettings
from video_grasps.gpu_lift.heights import measure

from . import ARMS, BASE

COUNTS = ("started", "reach_1", "reach_3", "reach_8", "strict_3", "strict_5", "strict_8")


def evaluate(batch):
    gate = gate_index(batch)
    if tuple(batch["arms"]) != ARMS:
        raise ValueError("Wrong priority lift order")
    result = {"status": "ok"}
    weight = float(batch["weight_n"])
    initial = batch["initial_loads_n"][0].astype(float)
    bounds = ForceSettings()
    spare = min((bounds.max_normal_n - initial).sum(), (initial - bounds.min_normal_n).sum())
    result["normal_budget_slack_n"] = float(max(0.0, spare))
    for w, tag in enumerate(ARMS):
        row = metrics(batch, w, weight)
        h = measure(batch, w, weight)
        row.update(reach_1=bool(h.get("peak_cm", 0) >= 1.0), **{k: bool(h.get(k, False)) for k in COUNTS[2:]})
        if row["started"]:
            # Use the entire common 1 s lift, including cases that fall early.
            window = slice(gate, gate + 501)
            R = batch["rotation"][w, window].astype(float)
            theta = np.degrees(np.arccos(np.clip((np.trace(R @ R[0].T, axis1=1, axis2=2) - 1) / 2, -1, 1)))
            xyz = batch["position"][w, window] + R @ batch["com_body"]
            early = slice(gate + 50, gate + 101)
            fz = batch["forces"][w, early, :, 2].sum(axis=1)
            torque = batch["torque"][w, early, :2].mean(axis=0)
            row.update(
                rotation_peak_lift_deg=float(theta.max()),
                rotation_200ms_deg=float(theta[100]),
                rotation_hold_end_deg=float(
                    np.rad2deg(
                        np.arccos(np.clip((np.trace(batch["rotation"][w, -1] @ R[0].T) - 1) / 2, -1, 1))
                    )
                ),
                com_peak_lift_mm=float((xyz[:, 2].max() - xyz[0, 2]) * 1000),
                early_fz_over_weight=float(fz.mean() / weight),
                early_tilt_moment_over_weight_mm=float(1000 * np.linalg.norm(torque) / weight),
                max_setpoint_change_n=float(abs(batch["setpoint_n"][w] - batch["initial_loads_n"][w]).max()),
                peak_tangent_correction_n=float(
                    np.linalg.norm(batch["tangent_correction_n"][w], axis=-1).max()
                ),
                peak_desired_torque_nm=float(np.linalg.norm(batch["desired_torque_nm"][w], axis=-1).max()),
            )
            t = batch["sample_index"]
            mask = (t >= gate + 50) & (t <= gate + 100)
            actual = batch["forces"][w, early].sum(axis=1)
            row.update(
                hold_3=bool(h["hold_3"]),
                hold_5=bool(h["hold_5"]),
                hold_8=bool(h["hold_8"]),
                early_target_over_weight=float(np.mean(batch["required_up_n"][mask]) / weight),
                early_table_over_weight=float(np.mean(batch["conditions"][w, early, 0]) / weight),
                early_horizontal_over_weight=float(np.linalg.norm(actual[:, :2], axis=1).mean() / weight),
            )
            if w:
                planned = batch["solution_n"][w]
                total = planned[mask].sum(axis=1)
                row.update(
                    early_plan_over_weight=float(total[:, 2].mean() / weight),
                    early_plan_xy_over_weight=float(np.linalg.norm(total[:, :2], axis=1).mean() / weight),
                    early_plan_torque_error_nm=float(
                        np.linalg.norm(batch["allocation_torque_residual_nm"][w, mask], axis=-1).mean()
                    ),
                    mean_force_step_n=float(np.linalg.norm(np.diff(planned, axis=0), axis=2).mean()),
                    mean_allocation_torque_error_nm=float(
                        np.linalg.norm(batch["allocation_torque_residual_nm"][w], axis=1).mean()
                    ),
                    mean_allocation_force_error_n=float(
                        np.linalg.norm(batch["allocation_force_residual_n"][w], axis=1).mean()
                    ),
                )
            if w >= len(BASE):
                slot = w - len(BASE)
                low, high = batch["vertical_range_n"][slot].T
                req = batch["required_up_n"]
                feasible = (req >= low - 1e-5) & (req <= high + 1e-5)
                row.update(
                    early_feasible_share=float(feasible[mask].mean()),
                    all_feasible_share=float(feasible.mean()),
                    max_pivots=int(batch["qp_pivots"][slot].max()),
                    max_fz_lock_error_n=float(
                        np.max(np.abs(planned[:, :, 2].sum(axis=1) - np.clip(req, low, high)))
                    ),
                )
        result.update({tag + "_" + k: v for k, v in row.items()})
    return result


def summarize(root, jobs, done, write=False):
    rows = [
        {
            "case": j["case"],
            "fingers": j["fingers"],
            "old_q_peak_cm": j["old_q_peak_cm"],
            "archived_hand_pose_ok": j["hand_ok"],
            **done.get(key(j), {"status": "pending"}),
        }
        for j in jobs
    ]
    ok = [r for r in rows if r["status"] == "ok"]
    launched = [r for r in ok if r["Q_started"]]
    errors = sum(r["status"] == "error" for r in rows)
    lines = [
        "# DOT force priorities",
        "",
        "Source Q achieved strict 8 cm in 664/1336 total cases. Of 1280 valid trials, 1239 started and 195 peaked under 1 cm.",
        "Q fixed, R/S weighted. H1 vertical, H2 adds horizontal, H3 adds restoring moment, H4 adds force continuity.",
        f"Completed {len(ok)}/{len(jobs)}. Errors {errors}. Shared no-starts {len(ok) - len(launched)}.",
        "Counts include completed no-starts. Diagnostics use the shared launches only. The rerun Q is the paired control.",
        "",
        "| Arm | Launch | Reach 1 cm | Reach 3 cm | Reach 8 cm | Strict 3 cm | Strict 5 cm | Strict 8 cm |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag in ARMS:
        cells = [f"{sum(r[tag + '_' + k] for r in ok)}/{len(ok)}" if ok else "–" for k in COUNTS]
        lines.append("| " + " | ".join([tag, *cells]) + " |")
    lines += [
        "",
        "## Medians for shared launches",
        "",
        "| Arm | Peak height in cm | Peak rotation during lift in degrees | Rotation at 200 ms | Early upward force / weight | Early tilting moment / weight in mm |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for tag in ARMS:
        fields = (
            "peak_cm",
            "rotation_peak_lift_deg",
            "rotation_200ms_deg",
            "early_fz_over_weight",
            "early_tilt_moment_over_weight_mm",
        )
        values = [
            f"{np.median([r[tag + '_' + k] for r in launched]):.3f}" if launched else "–" for k in fields
        ]
        lines.append("| " + " | ".join([tag, *values]) + " |")
    lines += [
        "",
        "## Force allocation and tracking (100–200 ms, medians across shared launches)",
        "",
        "| Arm | Target Fz/mg | Plan Fz/mg | DOT Fz/mg | Table/mg | Plan Fxy norm/mg | DOT Fxy norm/mg | Plan moment error (Nm) | Mean step per DOT (N, all times) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag in ARMS:
        data = []
        for metric in (
            "early_target_over_weight",
            "early_plan_over_weight",
            "early_fz_over_weight",
            "early_table_over_weight",
            "early_plan_xy_over_weight",
            "early_horizontal_over_weight",
            "early_plan_torque_error_nm",
            "mean_force_step_n",
        ):
            col = tag + "_" + metric
            data.append(
                f"{np.median([r[col] for r in launched]):.4f}" if launched and col in launched[0] else "–"
            )
        lines.append("| " + " | ".join([tag, *data]) + " |")
    print("\n".join(lines))
    lines += [
        "",
        "Early measurements use 100–200 ms after launch. Peak rotation covers the 1 s lift.",
        "",
        "## Paired changes",
        "",
        "| Pair | Event | Both | Gained | Lost | Neither |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for x, y in (("Q", "H4"), ("S", "H4"), ("S", "H1"), ("H1", "H2"), ("H2", "H3"), ("H3", "H4")):
        for event in ("reach_1", "reach_3", "strict_3", "strict_5", "strict_8"):
            pairs = [(r[x + "_" + event], r[y + "_" + event]) for r in ok]
            cells = [
                str(pairs.count(pair))
                for pair in ((True, True), (False, True), (True, False), (False, False))
            ]
            lines.append("| " + " | ".join([x + " → " + y, event, *cells]) + " |")
    lines += [
        "",
        "## Breakdown by hand and archived Q height",
        "",
        "| Group | Arm | Done / selected | Reach 1 cm | Strict 3 cm | Strict 8 cm |",
        "|---|---|---:|---:|---:|---:|",
    ]
    groups = {f"{n} fingers": [r for r in rows if r["fingers"] == n] for n in range(2, 6)}
    groups["under 1 mm"] = [r for r in rows if r["old_q_peak_cm"] < 0.1]
    groups["1 to <10 mm"] = [r for r in rows if r["old_q_peak_cm"] >= 0.1]
    groups["fixed total at a bound (completed)"] = [r for r in ok if r["normal_budget_slack_n"] < 1e-5]
    groups["room for redistribution (completed)"] = [r for r in ok if r["normal_budget_slack_n"] >= 1e-5]
    for title, group in groups.items():
        sub = [r for r in group if r["status"] == "ok"]
        for tag in ARMS:
            cells = [str(sum(r[tag + "_" + k] for r in sub)) for k in ("reach_1", "strict_3", "strict_8")]
            lines.append("| " + " | ".join([title, tag, f"{len(sub)}/{len(group)}", *cells]) + " |")
    if write:
        write_report(root, rows, lines)
