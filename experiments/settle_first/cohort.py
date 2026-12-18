"""Pair object-first results against the archived A population and a fresh A run."""

from pathlib import Path

from experiments.dot_reachability.models import CALIBRATION, URDF
from experiments.dot_seating.cohort import cohort
from experiments.online_force import study as baseline
from video_grasps.compare.full import read
from video_grasps.files import digest

from . import ARMS, MU

METHOD = "G_settle_first_v1"


def plan(args):
    selected, sha = cohort()
    failed = {baseline.key(j): j for j in selected}
    jobs = []
    if args.all:
        for job in read(baseline.FULL_OUTPUT / "config.json")["jobs"]:
            if job["mu"] != MU:
                continue
            record = read(baseline.trial_path(baseline.FULL_OUTPUT, job))
            if record["config"] != sha or baseline.trial_key(record) != baseline.trial_key(job):
                raise ValueError("Archive changed during cohort selection")
            r = record["result"]
            if r["status"] == "ok":
                row = failed.get(baseline.key(job), {**job, "missing": []})
                jobs.append({**row, "old_success": r["A_strict_8"], "old_started": r["A_started"]})
        if len(jobs) != 1280 or sum(j["old_success"] for j in jobs) != 554:
            raise ValueError("Incomplete archived A cohort")
    else:
        jobs = [{**j, "old_success": False, "old_started": False} for j in selected]
    code = {}
    for directory in (
        Path(__file__).resolve().parent,
        baseline.ROOT / "experiments/dot_seating",
        baseline.ROOT / "experiments/online_force",
        baseline.ROOT / "experiments/surface_lift",
        baseline.ROOT / "experiments/reachable_dots",
        baseline.ROOT / "experiments/dot_reachability",
        baseline.ROOT / "experiments/contact_ik",
        baseline.ROOT / "video_grasps/gpu_lift",
        baseline.ROOT / "video_grasps/stage05_lift",
        baseline.ROOT / "video_grasps/initialization",
    ):
        for path in sorted(directory.glob("*.py")):
            code[str(path.relative_to(baseline.ROOT))] = digest(path)
    return {
        "method": METHOD,
        "arms": list(ARMS),
        "source_sha": sha,
        "jobs": jobs,
        "mu": MU,
        "all": args.all,
        "hardware": baseline.hardware(args),
        "code": code,
        "linkage": digest(CALIBRATION / "native_linkage_table.npz"),
        "wonik": digest(URDF),
    }
