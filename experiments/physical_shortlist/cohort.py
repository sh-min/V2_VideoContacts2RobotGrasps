"""Freeze matched failures and exact settled prefixes from arm D of the completed pilot."""

import csv
import hashlib
from argparse import Namespace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.approach_dots import ARMS, ROOT, RUNS, cohort, study
from experiments.approach_dots.cohort import key
from video_grasps.compare.full import read
from video_grasps.files import digest

from . import METHOD

PILOT = RUNS / "approach_dots_pilot_ABCD"


def _pilot():
    """Require the exact original source roster, D settings, hashes and a complete A-D report."""
    manifest = read(PILOT / "completed.json")
    if (
        digest(PILOT / "config.json") != manifest["config"]
        or digest(PILOT / "comparison.csv") != manifest["comparison"]
    ):
        raise ValueError("Changed pilot config or comparison")
    spec = read(PILOT / "config.json")
    hardware = spec.pop("hardware")
    expected = cohort.plan(Namespace(cohort="pilot", arms=list(ARMS), cases=None, fingers=None))
    if spec != expected:
        raise ValueError("Pilot source, roster, code or settings changed")
    spec["pilot_hardware"] = hardware
    with (PILOT / "comparison.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    expected_pairs = {(arm, key(job)) for arm in ARMS for job in spec["jobs"]}
    if (
        len(rows) != manifest["pairs"]
        or len(rows) != len(expected_pairs)
        or {(r["arm"], key(r)) for r in rows if r["state"] == "done"} != expected_pairs
    ):
        raise ValueError("Expected one completed pilot row per recording, hand and arm")
    return spec, manifest["config"], {key(r): r for r in rows if r["arm"] == "D"}


def _prefix(source, job, selection):
    """Find the same prefix by fingerprint and initial pose, even if no DOT was published."""
    original = read(source / "I/pairs" / f"{key(job)}.json")
    batch = Path(original["traces"]).parts[0]
    reference = source / "I" / batch / "_prepared" / job["case"] / "reference_pose.npy"
    fingerprint = original["physical_sha256"]
    if fingerprint != selection["collision"]["physical_object_sha256"] or (
        digest(reference) != original["pose_sha256"]
    ):
        raise ValueError(f"Changed physical input for {key(job)}")
    pose = np.load(reference, allow_pickle=False)
    token = hashlib.sha256(fingerprint.encode() + pose.tobytes()).hexdigest()
    folder = PILOT / "settled" / job["case"] / token
    info = read(folder / "result.json")
    study._check(folder, info, {"state.npz"})
    path = folder / "state.npz"
    with np.load(path, allow_pickle=False) as f:
        history, warm = f["free_state"], f["free_warmstart"]
        if (
            not np.array_equal(f["original_pose"], pose)
            or history.shape != (151, 14)
            or warm.shape != (6,)
            or not np.isfinite(history).all()
            or not np.isfinite(warm).all()
        ):
            raise ValueError(f"Invalid pilot prefix for {key(job)}")
    settled = np.eye(4)
    settled[:3, 3] = history[-1, :3]
    settled[:3, :3] = Rotation.from_quat(history[-1, [4, 5, 6, 3]]).as_matrix()
    if not np.allclose(settled, selection["settled_pose"], atol=1e-10, rtol=0):
        raise ValueError(f"Settled pose mismatch for {key(job)}")
    if selection["status"] == "placed":
        with np.load(PILOT / "D/pairs" / key(job) / "lift/batch.npz", allow_pickle=False) as batch_data:
            if not np.array_equal(history, batch_data["free_state"]) or not np.array_equal(
                warm, batch_data["free_warmstart"]
            ):
                raise ValueError(f"Different Q15 prefix for {key(job)}")
    return dict(job, prefix=str(path), prefix_sha256=info["files"]["state.npz"])


def _baseline(row, selection):
    ranked = selection["candidates"].get("initial_order", [])
    verified = [
        t["predicted"]["offset_mm"]
        for t in selection.get("trials", [])
        if any(s["passed"] for s in t["starts"])
    ]
    fields = ("status", "peak_cm", "offset_mm", "up_ratio", "torque_mm", "min_offset_mm", "video_cost")
    prior = {name: row.get(name) for name in fields}
    prior.update({name: row.get(name, False) for name in ("placed", "started", "reach_8", "strict_8")})
    prior.update(
        kp_offset_mm=min((q["offset_mm"] for q in ranked), default=None),
        ik_offset_mm=min((q["offset_mm"] for q in ranked[:3]), default=None),
        verified_offset_mm=min(verified, default=None),
    )
    return prior


def _eligible(row, group):
    if group == "under8":
        return row.get("started") is True and row["reach_8"] is False
    if group == "failed":
        return not row.get("strict_8", False)
    raise ValueError(f"Unknown failure cohort {group}")


def plan(args):
    spec, config_sha, rows = _pilot()
    jobs, baseline, available = [], {}, 0
    for job in spec["jobs"]:
        name = key(job)
        row = study.cached(PILOT, job, "D", config_sha)
        if row is None or any(rows[name].get(k) != ("" if v is None else str(v)) for k, v in row.items()):
            raise ValueError(f"Missing or inconsistent pilot D result for {name}")
        if not _eligible(row, args.cohort):
            continue
        available += 1
        if (args.cases and job["case"] not in args.cases) or (
            args.fingers and job["fingers"] not in args.fingers
        ):
            continue
        selection = read(PILOT / "D/pairs" / name / "selection.json")
        if (
            selection["arm"] != "D"
            or selection["item"]["case"] != job["case"]
            or selection["fingers"] != job["fingers"]
            or selection["status"] != row["status"]
        ):
            raise ValueError(f"Different pilot D selection for {name}")
        jobs.append(_prefix(Path(spec["source"]), job, selection))
        baseline[name] = _baseline(row, selection)
    if not jobs or set(args.cases or ()) - {j["case"] for j in jobs}:
        raise ValueError("No matching D failure for the requested recording and hand selection")
    spec.pop("arms")
    spec.update(
        method=METHOD,
        cohort=args.cohort,
        cohort_available=available,
        pilot_pairs=len(spec["jobs"]),
        pilot=str(PILOT),
        pilot_sha256=digest(PILOT / "completed.json"),
        jobs=jobs,
        baseline=baseline,
    )
    for path in sorted(Path(__file__).parent.iterdir()):
        if path.suffix in (".py", ".cu"):
            spec["code"][str(path.relative_to(ROOT))] = digest(path)
    return spec
