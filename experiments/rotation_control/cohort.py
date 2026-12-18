"""Use only the frozen Q placement, object-only history and initial setpoints."""

from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from experiments.dot_seating.cohort import gate_index, prepared
from experiments.online_force.study import ROOT, entry, key
from experiments.settle_first import __main__ as source
from experiments.settle_first.placement import local_centers, moved_case
from video_grasps.compare.full import read
from video_grasps.files import digest
from video_grasps.gpu_lift.__main__ import hardware
from video_grasps.gpu_lift.force_qp import ForceSettings
from video_grasps.stage05_lift import LiftCriteria
from video_grasps.stage05_lift.normal_lift import Settings

from . import ARMS, MU, Gains

METHOD = "G_Q_rotation_feedback_1cm_v1"


def selected(row):
    return row["status"] == "ok" and row["Q_started"] and row["Q_peak_cm"] < 1.0


def plan(args):
    root = source.FULL
    cfg, done = source.restore(root, False)
    if (
        not cfg["all"]
        or cfg["mu"] != MU
        or len(done) != 1280
        or len(cfg["jobs"]) != 1280
        or any(r["status"] != "ok" for r in done.values())
        or sum(r["Q_started"] for r in done.values()) != 1239
        or sum(r["Q_strict_8"] for r in done.values()) != 664
    ):
        raise ValueError("Expected the complete Q all-cohort archive")
    jobs = []
    for j in cfg["jobs"]:
        row = done[key(j)]
        if not selected(row):
            continue
        rec = read(entry(root, j))
        jobs.append(
            {
                **j,
                "work": row["work"],
                "trace_sha": rec["trace_sha"],
                "placement_sha": rec["placement_sha"],
                "old_q_peak_cm": row["Q_peak_cm"],
                "hand_ok": row["hand_ok"],
            }
        )
    if (
        Counter(j["fingers"] for j in jobs) != {2: 84, 3: 51, 4: 31, 5: 29}
        or sum(j["old_q_peak_cm"] < 0.1 for j in jobs) != 172
    ):
        raise ValueError("Different under-1 cm Q sample")
    code = dict(cfg["code"])
    for name, sha in code.items():
        if digest(ROOT / name) != sha:
            raise ValueError(f"Changed frozen dependency {name}")
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        code[str(path.relative_to(ROOT))] = digest(path)
    return {
        "method": METHOD,
        "source_sha": digest(root / "config.json"),
        "jobs": jobs,
        "arms": list(ARMS),
        "mu": MU,
        "control": asdict(Gains()),
        "bounds": asdict(ForceSettings()),
        "lift": asdict(Settings()),
        "criteria": asdict(LiftCriteria()),
        "code": code,
        "hardware": hardware(args),
    }


def inputs(job):
    """Check the selected trajectory in addition to the original G scene hashes."""
    folder = source.FULL / job["work"]
    path = folder / "batch.npz"
    if digest(path) != job["trace_sha"] or digest(folder / "placement.json") != job["placement_sha"]:
        raise ValueError(f"Modified Q evidence for {key(job)}")
    info = read(folder / "placement.json")
    case = prepared(job)
    with np.load(path, allow_pickle=False) as b:
        gate = gate_index(b)
        bottom = b["bottom"][2].astype(float)
        peak = 100 * float(np.minimum(bottom[gate:], bottom[gate:] - bottom[0]).max())
        if (
            b["arms"].tolist() != ["A", "P", "Q"]
            or not b["lift"][2]
            or not (peak < 1)
            or not np.isclose(peak, job["old_q_peak_cm"], atol=1e-8, rtol=0)
            or not info["table_clear"]
            or info["hand"]["passed"] != job["hand_ok"]
            or not np.isclose(float(b["dot_object_mu"]), MU)
            or not np.isclose(float(b["weight_n"]), case.report["weight_n"], rtol=1e-8, atol=0)
            or not np.array_equal(b["original_pose"], case.pose)
            or not np.array_equal(b["center_object"], local_centers(case))
            or any(
                not np.array_equal(b[k], case.targets[k])
                for k in ("point_object", "normal_object", "finger_names")
            )
        ):
            raise ValueError("Q archive and original G input disagree")
        case = moved_case(case, b["settled_pose"])
        return (
            case,
            b["initial_loads_n"][2],
            (b["free_state"], b["free_warmstart"]),
            info["qp"]["lever_scale_m"],
        )
