"""Height and paired outcomes. The post-hold padding must never enter a score."""

import numpy as np

from experiments.online_force.report import write_report
from experiments.online_force.study import key
from experiments.settle_first import MU
from video_grasps.gpu_lift.heights import measure

from . import ARCHIVE, ARMS, SETTINGS

TAGS = (ARCHIVE, *ARMS)
FLAGS = ("started", "strict_3", "strict_5", "strict_8", "top8_air", "top8_air_strict", "top8_gap3")


def samples(batch, world, setting):
    phase = batch["phases"]
    if phase.ndim == 2:
        phase = phase[world]
    gate = int(np.flatnonzero(phase == "lift")[0]) - 1
    hold = np.flatnonzero(phase == "hold")
    end = int(hold[-1])
    times = batch["time_s"]
    if (
        gate != 375
        or len(hold) != 425
        or end != 800 + round(setting.lift_s / 0.002)
        or not np.all(phase[gate + 1 : end - 424] == "lift")
        or not np.all(phase[end - 424 : end + 1] == "hold")
        or not np.all(phase[end + 1 :] == "padding")
        or not np.allclose(times, np.arange(len(phase)) * 0.002, rtol=0, atol=1e-9)
    ):
        raise ValueError("Unexpected lift or hold timing")
    return np.r_[gate, end - 200 : end + 1]


def score(batch, w, ix, top, com):
    weight = float(batch["weight_n"])
    result = {flag: False for flag in FLAGS}
    result.update(measure(batch, w, weight))
    if not batch["lift"][w]:
        return result
    last = ix[1:]
    table, upward, overlap = batch["conditions"][w, last].astype(float).T
    contact = float(batch["matched"][w, last].min())
    gap = float(batch["bottom"][w, last].min())
    rise = float(top[1:].min() - top[0])
    air = gap > 0 and table.max() == 0
    supported = upward.min() >= 0.5 * weight and overlap.max() < 0.05 and contact >= 0.05
    ok = bool(air and rise + 1e-9 >= 0.08)
    result.update(
        started=True,
        top8_air=ok,
        top8_air_strict=bool(ok and supported),
        top8_gap3=bool(ok and gap + 1e-9 >= 0.03),
        min_top_rise_cm=100 * rise,
        min_clearance_cm=100 * gap,
        min_com_rise_cm=float(100 * (com[1:].min() - com[0])),
        min_matched_n=contact,
        min_upward_ratio=float(upward.min() / weight),
        max_table_n=float(table.max()),
        max_interference_n=float(overlap.max()),
    )
    return result


def evaluate(job, case, initial, reference, batch):
    from .gpu import top_heights

    if (
        tuple(batch["arms"]) != ARMS
        or not np.all(batch["initial_loads_n"] == initial)
        or float(batch["dot_object_mu"]) != MU
        or not np.isclose(float(reference["weight_n"]), float(batch["weight_n"]), rtol=1e-8, atol=0)
    ):
        raise ValueError("Changed world order, Q loads, friction or object weight")
    trials = [(reference, 0, SETTINGS[0])] + [(batch, w, s) for w, s in enumerate(SETTINGS)]
    windows = [samples(b, w, s) for b, w, s in trials]
    rot = np.stack([b["rotation"][w, ix] for (b, w, _), ix in zip(trials, windows)])
    pos = np.stack([b["position"][w, ix] for (b, w, _), ix in zip(trials, windows)])
    top = top_heights(case.vertices, rot, pos[:, :, 2])
    com = pos[:, :, 2] + rot[:, :, 2] @ batch["com_body"]
    row = {"status": "ok"}
    for i, (tag, (b, w, _), ix) in enumerate(zip(TAGS, trials, windows)):
        metrics = score(b, w, ix, top[i], com[i])
        if tag == ARCHIVE and any(metrics[k] != value for k, value in job["baseline"].items()):
            raise ValueError("Archived Q10 score mismatch")
        row.update({f"{tag}_{k}": v for k, v in metrics.items()})
    row["gate_position_delta_mm"] = float(1000 * np.linalg.norm(pos[1:, 0] - pos[1, 0], axis=1).max())
    row["gate_launch_disagreement"] = bool(np.ptp(batch["lift"]))
    batch["eval_indices"] = np.stack(windows[1:])
    batch["eval_top_z_m"] = top[1:]
    return row


def make_rows(cfg, done):
    rows = []
    for j in cfg["jobs"]:
        rec = done.get(key(j), {"status": "pending"})
        row = {"case": j["case"], "fingers": j["fingers"], "archive_work": j["work"]}
        row.update({ARCHIVE + "_" + k: v for k, v in j["baseline"].items()})
        rows.append({**row, **rec})
    fixed = {tag + "_" + k: False for tag in TAGS for k in FLAGS}
    rows.extend({**j, **fixed} for j in cfg["fixed"])
    return sorted(rows, key=key)


def rate(count, total):
    return f"{count}/{total} ({100 * count / total:.1f}%)" if total else "—"


def summarize(root, cfg, done, write=False):
    rows = make_rows(cfg, done)
    ok = [r for r in rows if r["status"] == "ok"]
    n = len(cfg["jobs"])
    errors = sum(r["status"] == "error" for r in rows)
    finished = len(ok) == n
    scored = rows if finished else ok
    lines = [
        "# DOT lift distance at 10 cm/s mean command speed",
        "",
        (
            f"Paired results {len(ok)}/{n}. Errors {errors}. Population {len(rows)}. "
            f"Fixed pre-lift failures {len(cfg['fixed'])}."
        ),
        (
            f"Archived strict 8 cm baseline {rate(sum(r[ARCHIVE + '_strict_8'] for r in rows), len(rows))}. "
            f"New launch disagreements {sum(r['gate_launch_disagreement'] for r in ok)}."
        ),
        "Full population, including pre-lift failures."
        if finished
        else "Partial results below cover completed runs only. Pending trials and errors are unscored.",
        "",
        (
            "Each arm uses its own last 0.4 s of the 0.85 s hold. Strict scores use bottom height, "
            "contact matching, support and interference. Top rise is relative to the lift gate. "
            "Air requires positive clearance and zero table force."
        ),
        "",
        "| Fingers | Command | Strict 3 cm | Strict 5 cm | Strict 8 cm | Top 8 + air | Top 8 + air + contacts | Top 8 + air + 3 cm gap |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label in ("All", 2, 3, 4, 5):
        group = [r for r in scored if label == "All" or r["fingers"] == label]
        for tag in TAGS:
            cells = [rate(sum(r[tag + "_" + k] for r in group), len(group)) for k in FLAGS[1:]]
            lines.append(f"| {label} | {tag} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Strict 8 cm transitions",
        "",
        "| Pair | Both pass | Gained | Lost | Neither | Net |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a, b in [(ARCHIVE, "Q10"), ("Q10", "Q15"), ("Q10", "Q20"), ("Q15", "Q20")]:
        pairs = [(r[a + "_strict_8"], r[b + "_strict_8"]) for r in scored]
        both, gained, lost, neither = [pairs.count(p) for p in [(1, 1), (0, 1), (1, 0), (0, 0)]]
        lines.append(f"| {a} → {b} | {both} | {gained} | {lost} | {neither} | {gained - lost:+d} |")
    near = [r for r in ok if r["archived10_strict_5"] and not r["archived10_strict_8"]]
    lines += [
        "",
        "## Archived 5 cm passes below the 8 cm requirement",
        "",
        " · ".join(
            f"{tag} strict 8 cm {rate(sum(r[tag + '_strict_8'] for r in near), len(near))}" for tag in ARMS
        ),
    ]
    if write:
        write_report(root, rows, lines)
    print("\n".join(lines[:12] if write and not finished else lines))
