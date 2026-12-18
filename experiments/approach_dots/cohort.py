"""Freeze the scene list before searching. Labels only enter sampling and reports."""

import argparse
import csv
import hashlib
from pathlib import Path

from experiments.reachable_dots import study as base
from video_grasps.files import digest

from . import ARMS, BRANCHES, METHOD, ROOT, RUNS, STEPS

ARCHIVE = RUNS / "lift_distance_Q/comparison.csv"
SETTLE = RUNS / "settle_first_G_all/comparison.csv"


def key(job):
    return f"{job['case']}/{job['fingers']}f"


def _index(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    result = {key(row): row for row in rows}
    if len(rows) != len(result):
        raise ValueError(f"Duplicate keys in {path}")
    return result


def labels(jobs, archive, settle):
    if set(archive) != {key(j) for j in jobs} or not settle.keys() <= archive.keys():
        raise ValueError("Expected one archived Q15 row per original recording and hand")
    result = {}
    for j in jobs:
        name = key(j)
        r = archive[name]
        if r["Q15_strict_8"] not in ("True", "False") or r["Q15_started"] not in ("True", "False"):
            raise ValueError(f"Invalid Q15 outcome for {name}")
        success = r["Q15_strict_8"] == "True"
        started = r["Q15_started"] == "True"
        if (started and r["Q15_reach_8"] not in ("True", "False")) or (
            success and (not started or r["Q15_reach_8"] != "True" or name not in settle)
        ):
            raise ValueError(f"Incomplete Q15 outcome for {name}")
        result[name] = {
            "archived_strict_8": success,
            "archived_hand_strict_8": success and settle[name]["hand_ok"] == "True",
            "archived_below_8": started and r["Q15_reach_8"] == "False",
        }
    return result


def select(jobs, baseline, cohort, cases, fingers):
    def group(j):
        return j["case"].split("/")[0], j["fingers"]

    failed = {group(j) for j in jobs if baseline[key(j)]["archived_below_8"]}
    selected = []
    for j in jobs:
        old = baseline[key(j)]
        if cohort == "pilot" and not (
            old["archived_below_8"] or (old["archived_strict_8"] and group(j) in failed)
        ):
            continue
        if (cases and j["case"] not in cases) or (fingers and j["fingers"] not in fingers):
            continue
        selected.append(j)
    if not selected or set(cases or ()) - {j["case"] for j in selected}:
        raise ValueError("No recording for this cohort and hand selection")
    return selected


def plan(args):
    spec = base.plan(
        argparse.Namespace(input=base.SOURCE, cases=None, fingers=None, branches=BRANCHES, steps=STEPS)
    )
    old = labels(spec["jobs"], _index(ARCHIVE), _index(SETTLE))
    jobs = select(spec["jobs"], old, args.cohort, args.cases, args.fingers)
    spec.update(
        method=METHOD,
        cohort=args.cohort,
        arms={a: ARMS[a] for a in args.arms},
        jobs=jobs,
        baseline={key(j): old[key(j)] for j in jobs},
        archives={str(p.relative_to(ROOT)): digest(p) for p in (ARCHIVE, SETTLE)},
    )
    for root, folders in (
        (
            "experiments",
            (
                "approach_dots",
                "workspace_dots",
                "surface_workspace",
                "projected_dots",
                "settle_first",
                "online_force",
                "lift_distance",
                "dot_seating",
                "rotation_control",
            ),
        ),
        ("video_grasps", ("gpu_lift", "stage05_lift", "initialization", "stage06_robot_hand")),
    ):
        for folder in folders:
            for p in sorted((ROOT / root / folder).iterdir()):
                if p.suffix in (".py", ".cu"):
                    spec["code"][str(p.relative_to(ROOT))] = digest(p)
    return spec


def output(args):
    suffix = ""
    if args.cases or args.fingers:
        selected = (sorted(args.cases or []), sorted(args.fingers or []))
        suffix = "_" + hashlib.sha256(repr(selected).encode()).hexdigest()[:10]
    default = RUNS / f"approach_dots_{args.cohort}_{''.join(args.arms)}{suffix}"
    path = Path(args.output or default).resolve()
    for source in (base.SOURCE, ARCHIVE.parent, SETTLE.parent):
        if path.is_relative_to(source) or source.is_relative_to(path):
            raise ValueError("Use a separate experiment output folder")
    return path
