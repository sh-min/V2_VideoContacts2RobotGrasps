"""Bind contact tracking to J hand failures with a frozen successful DOT reference."""

import csv
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from experiments.contact_ik.metrics import measure
from experiments.contact_ik.plan import (
    ROOT,
    SOURCE_SETTINGS,
    code_hashes,
    entry,
    key,
    read,
)
from video_grasps.files import digest
from video_grasps.stage05_lift import LiftCriteria

DEFAULT_INPUT = ROOT / "runs/contact_ik_J"


def select(args, cfg):
    """Only fully measured J failures are eligible, in the original recording order."""
    with (args.input / "comparison.csv").open(encoding="utf-8-sig", newline="") as stream:
        table = list(csv.DictReader(stream))
    by_key = {(r["case"], int(r["fingers"])): r for r in table}
    order = [key(j) for j in cfg["jobs"]]
    if len(set(order)) != len(order) or set(order) != by_key.keys() or len(table) != len(order):
        raise ValueError("Missing or duplicate J records")
    selected = []
    failed = 0
    for job in cfg["jobs"]:
        name, n = key(job)
        path = Path(name)
        if (
            n not in (2, 3, 4, 5)
            or path.is_absolute()
            or len(path.parts) != 2
            or ".." in path.parts
            or str(path) != name
        ):
            raise ValueError("Invalid recording or finger count")
        summary = by_key[name, n]
        if summary["status"] != "evaluated":
            raise ValueError(f"Expected completed J trials, check {name} {n}f")
        row = read(entry(args.input, job))
        if (
            any(row[k] != v for k, v in job.items())
            or row["status"] != "evaluated"
            or not isinstance(row["J"]["success"], bool)
            or not isinstance(row["J"]["missing_pre"], bool)
            or any(str(row["J"][field]) != summary[f"J_{field}"] for field in ("success", "missing_pre"))
        ):
            raise ValueError(f"J trial differs from its roster or comparison at {key(job)}")
        if row["J"]["success"]:
            continue
        failed += 1
        if args.scope == "missing" and not row["J"]["missing_pre"]:
            continue
        if (args.cases and name not in args.cases) or (args.fingers and n not in args.fingers):
            continue
        selected.append(row)
    absent = set(args.cases or ()) - {r["case"] for r in selected}
    if absent or not selected:
        raise ValueError(f"No matching J hand failures for {sorted(absent) or 'this scope'}")
    return selected, failed


def measured(fit_path, native_path, weight_n):
    result = measure(fit_path, native_path, weight_n)
    with np.load(native_path, allow_pickle=False) as trace:
        table = trace["table_n"][trace["phase"] == "settle"]
    result["started_on_support"] = bool(np.any(table >= LiftCriteria().support_threshold_n))
    return result


def fingerprints(source, row, paths):
    """Freeze all per-trial inputs without taking a dependency on I's data tree."""
    if any(not path.resolve().is_relative_to(source) for path in paths.values()):
        raise ValueError(f"Expected all inputs within J for {key(row)}")
    hashes = {k: digest(v) for k, v in paths.items()}
    if {str(paths[k].relative_to(source)): hashes[k] for k in ("fit", "native")} != row["files"]:
        raise ValueError(f"Changed J fit or native trace at {key(row)}")
    hashes["J_pair"] = digest(entry(source, row))
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def identify(source, row):
    from .replay import input_paths

    paths = input_paths(source, row)
    sha = fingerprints(source, row, paths)
    saved = read(paths["summary"])
    weight = float(saved["weight_n"])
    if (
        saved["success"] is not True
        or saved["reference"] != "dot_success"
        or saved["object_mass_kg"] != row["object_mass_kg"]
        or not np.isfinite(weight)
        or weight <= 0
    ):
        raise ValueError(f"Expected the original successful DOT reference for {key(row)}")
    old = measured(paths["fit"], paths["native"], weight)
    if old["success"] or any(v != row["J"][k] for k, v in old.items() if k != "started_on_support"):
        raise ValueError(f"Unverified J failure for {key(row)}")
    return {
        "case": row["case"],
        "fingers": row["fingers"],
        "object_mass_kg": row["object_mass_kg"],
        "weight_n": weight,
        "source_sha256": sha,
        "J": dict(row["J"], started_on_support=old["started_on_support"]),
    }


def plan(args):
    from .controller import Settings

    source = args.input
    if args.output.is_relative_to(source) or source.is_relative_to(args.output):
        raise ValueError("Use a separate K directory outside the J archive")
    cfg = read(source / "config.json")
    if cfg["arm"] != "J" or cfg["baseline"] != SOURCE_SETTINGS:
        raise ValueError("Expected a J archive with the original force and posture settings")
    if cfg["dot_total"] != len(cfg["jobs"]) or sum(cfg["by_hand"].values()) != cfg["planned"]:
        raise ValueError("Supply the complete J roster, then select the K subset with --cases or --fingers")
    native, reference = code_hashes(ROOT / "video_grasps"), code_hashes(ROOT / "experiments/contact_ik")
    packages = {k: version(k) for k in ("numpy", "scipy", "mujoco")}
    if native != cfg["native_code"] or reference != cfg["code"] or packages != cfg["packages"]:
        raise ValueError("Expected the native code, J metrics and package versions used by J")
    rows, failed = select(args, cfg)
    print(
        f"J · DOT {cfg['dot_total']}/{cfg['planned']} | hand failures {failed}/{len(cfg['jobs'])} | "
        f"selected {len(rows)} | missing pre-lift contact {sum(r['J']['missing_pre'] for r in rows)}"
    )
    print(f"Checking J recordings and physical verdicts | K output {args.output}", flush=True)
    with ThreadPoolExecutor(max_workers=min(args.workers, 4)) as pool:
        jobs = list(pool.map(lambda row: identify(source, row), rows))
    return {
        "arm": "K",
        "source": str(source),
        "scope": args.scope,
        "jobs": jobs,
        "planned": cfg["planned"],
        "dot_total": cfg["dot_total"],
        "failed": failed,
        "by_hand": cfg["by_hand"],
        "baseline": cfg["baseline"],
        "settings": asdict(Settings()),
        "source_files": {name: digest(source / name) for name in ("config.json", "comparison.csv")},
        "native_code": native,
        "reference_code": reference,
        "code": code_hashes(Path(__file__).parent),
        "packages": packages,
        "python": list(sys.version_info[:3]),
    }
