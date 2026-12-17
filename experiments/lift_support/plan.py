"""Validate the frozen J inputs and pair optional K outcomes by recording and hand."""

import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from experiments.contact_ik.plan import (
    ROOT,
    SOURCE_SETTINGS,
    code_hashes,
    entry,
    key,
    read,
)
from experiments.contact_tracking import plan as tracking
from experiments.contact_tracking.study import completed as verified_k
from video_grasps.files import digest
from video_grasps.stage05_lift import LiftCriteria

from .controller import Settings
from .replay import input_paths, load_reference


def diagnostics(native):
    """Same [100,200) ms window and pad ordering as the J force diagnostic."""
    with np.load(native) as z:
        start = np.flatnonzero(z["phase"] == "lift")[0]
        window = slice(start + 50, start + 100)
        pads = z["tip_load_n"][window] >= LiftCriteria().contact_threshold_n
        pair = pads[:, -1] & pads[:, :-1].any(axis=1)
        result = {
            "pair_fraction": float(pair.mean()),
            "pair_full": bool(pair.all()),
            "pair_none": not pair.any(),
        }
        if "L_support_z_n" in z:
            result["support_mean_n"] = float(z["L_support_z_n"][window].sum(axis=1).mean())
    return result


def select(args, cfg, comparison):
    jobs = cfg["jobs"]
    if len(jobs) != cfg["dot_total"] or len({key(j) for j in jobs}) != len(jobs):
        raise ValueError("Supply the complete J archive")
    selected = []
    failed = set()
    for job in jobs:
        name, n = key(job)
        case = Path(name)
        if (
            n not in range(2, 6)
            or len(case.parts) != 2
            or case.is_absolute()
            or ".." in case.parts
            or str(case) != name
        ):
            raise ValueError("Invalid J recording")
        row = read(entry(args.input, job))
        if (
            row["status"] != "evaluated"
            or any(row[k] != v for k, v in job.items())
            or not isinstance(row["J"]["success"], bool)
        ):
            raise ValueError(f"Unverified J result {key(job)}")
        if not row["J"]["success"]:
            failed.add(key(job))
        elif args.scope != "all":
            continue
        if args.scope == "remaining":
            if key(job) not in comparison:
                raise ValueError(f"Missing K comparison for {key(job)}")
            if comparison[key(job)]["K"]["success"]:
                continue
        if (args.cases and name not in args.cases) or (args.fingers and n not in args.fingers):
            continue
        selected.append(row)
    if comparison and set(comparison) != failed:
        raise ValueError("Expected the full K comparison on J hand failures")
    if not selected or set(args.cases or ()) - {r["case"] for r in selected}:
        raise ValueError("No matching recording for this scope")
    return selected, len(failed)


def identify(source, row, k_root, k_pair):
    paths = input_paths(source, row)
    sha = tracking.fingerprints(source, row, paths)
    summary, *_ = load_reference(paths, row)
    weight = summary["weight_n"]
    check = tracking.measured(paths["fit"], paths["native"], weight)
    if any(row["J"][k] != v for k, v in check.items() if k != "started_on_support"):
        raise ValueError(f"Changed J hand verdict {key(row)}")
    original = dict(row["J"], **check)
    other = None
    k_sha = None
    if k_pair:
        if k_pair["source_sha256"] != sha or original != k_pair["J"] or weight != k_pair["weight_n"]:
            raise ValueError(f"Different J inputs in K {key(row)}")
        native = k_root / k_pair["work"] / "native.npz"
        metrics = tracking.measured(paths["fit"], native, weight)
        if not metrics.items() <= k_pair["K"].items():
            raise ValueError(f"Changed K hand verdict {key(row)}")
        other = dict(k_pair["K"], **diagnostics(native))
        k_sha = k_pair["record_sha256"]
    return {
        "case": row["case"],
        "fingers": row["fingers"],
        "object_mass_kg": row["object_mass_kg"],
        "weight_n": weight,
        "source_sha256": sha,
        "comparison_sha256": k_sha,
        "J": dict(original, **diagnostics(paths["native"])),
        "K": other,
    }


def plan(args):
    source, k_root = args.input, args.comparison
    for root in (source, k_root):
        if root and (args.output.is_relative_to(root) or root.is_relative_to(args.output)):
            raise ValueError("Keep L outputs separate from J and K archives")
    cfg = read(source / "config.json")
    versions = {p: version(p) for p in ("numpy", "scipy", "mujoco")}
    if (
        cfg["arm"] != "J"
        or cfg["baseline"] != SOURCE_SETTINGS
        or sum(cfg["by_hand"].values()) != cfg["planned"]
        or cfg["native_code"] != code_hashes(ROOT / "video_grasps")
        or cfg["code"] != code_hashes(ROOT / "experiments/contact_ik")
        or cfg["packages"] != versions
    ):
        raise ValueError("J code, inputs or packages are inconsistent")
    k_code = code_hashes(ROOT / "experiments/contact_tracking")
    k_records = {}
    if k_root:
        k_cfg = read(k_root / "config.json")
        if (
            k_cfg["arm"] != "K"
            or k_cfg["code"] != k_code
            or k_cfg["scope"] != "failures"
            or k_cfg["source_files"]["config.json"] != digest(source / "config.json")
        ):
            raise ValueError("Expected K on the same J archive")
        k_records = verified_k(k_root, k_cfg)
        if not k_records or len(k_records) != k_cfg["failed"]:
            raise ValueError("Incomplete K study")
    elif args.scope == "remaining":
        raise ValueError("Selecting K failures requires the K comparison")
    rows, n_failed = select(args, cfg, k_records)
    print(
        f"DOT {cfg['dot_total']}/{cfg['planned']} | J successes {cfg['dot_total'] - n_failed}/{cfg['dot_total']} "
        f"| selected {len(rows)} | L output {args.output}",
        flush=True,
    )

    def validate(row):
        return identify(source, row, k_root, k_records.get(key(row)))

    with ThreadPoolExecutor(max_workers=min(4, args.workers)) as pool:
        jobs = list(pool.map(validate, rows))
    wins = sum(bool(j["K"] and j["K"]["success"]) for j in jobs)
    paired = sum(j["K"] is not None for j in jobs)
    print(f"Selected J successes {sum(j['J']['success'] for j in jobs)} | K successes {wins}/{paired} paired")
    return {
        "arm": "L",
        "source": str(source),
        "comparison": str(k_root) if k_root else None,
        "scope": args.scope,
        "planned": cfg["planned"],
        "dot_total": cfg["dot_total"],
        "failed": n_failed,
        "by_hand": cfg["by_hand"],
        "jobs": jobs,
        "settings": asdict(Settings()),
        "baseline": SOURCE_SETTINGS,
        "source_config": digest(source / "config.json"),
        "native_code": cfg["native_code"],
        "j_code": cfg["code"],
        "k_code": k_code,
        "code": code_hashes(Path(__file__).parent),
        "packages": versions,
        "python": list(sys.version_info[:3]),
    }
