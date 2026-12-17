"""Regenerate DOTs with the original D evidence and a simultaneous native-hand reach test."""

import argparse
import csv
import fcntl
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from experiments.dot_reachability.models import CALIBRATION, URDF
from experiments.dot_reachability.solver import ANGLE, GAP, INTERFERENCE, TARGET
from video_grasps.compare.full import checkpoint, read
from video_grasps.compare.prepare import ROOT
from video_grasps.compare.recovery import reference_data
from video_grasps.compare.torque import get_hand
from video_grasps.files import digest, save_npz

from .generate import generate
from .prior import Prior
from .scene import load_scene

SOURCE = ROOT / "runs/gpu_mesh_G"
OUTPUT = ROOT / "runs/reachable_dots_B"


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cases", nargs="+", help="Recording IDs, e.g. apple/0 lemon_squeezer/2")
    parser.add_argument("--fingers", type=int, choices=range(2, 6), nargs="+")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--branches", type=int, default=3, help="Number of shortlisted sets to fit and refine"
    )
    parser.add_argument("--steps", type=int, default=40, help="Maximum IK function evaluations per seed")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--plan", action="store_true", help="Verify the run manifest without generating DOTs")
    mode.add_argument("--status", action="store_true")
    args = parser.parse_args(argv)
    if min(args.workers, args.steps, args.branches) < 1:
        parser.error("workers, branches and steps must be positive")
    if (args.cases or args.fingers) and not (args.output or args.plan):
        parser.error("Use a separate --output for a subset")
    args.input = args.input.resolve()
    args.output = (args.output or OUTPUT).resolve()
    if args.output.is_relative_to(args.input) or args.input.is_relative_to(args.output):
        parser.error("Keep the output separate from the source run")
    return args


def plan(args):
    src = args.input
    config = read(src / "sites/config.json")
    manifest = read(src / "sites/completed.json")
    if (
        config["mode"] != "contact_position"
        or config["selector"] != "KP"
        or manifest["config"] != digest(src / "sites/config.json")
        or config["methods"]["D"] != ["mesh", "mesh", "fine"]
        or args.branches > config["budget"]
    ):
        raise ValueError("Expected completed D + Position inputs and branches within the KP budget")
    ref, _, _ = reference_data(Path(config["reference"]), "contact_position")
    if any(config[k] != ref[k] for k in ("reference_manifest", "object_folds", "weight", "linkage_sha256")):
        raise ValueError("Changed frozen KP reference")
    if digest(CALIBRATION / "native_linkage_table.npz") != config["linkage_sha256"]:
        raise ValueError("Changed 2F linkage calibration")
    available = [(j["item"]["case"], n) for j in config["jobs"] for n in j["hands"]]
    if len(set(available)) != len(available) or set(manifest["pairs"]) != {
        f"{name}/{n}f" for name, n in available
    }:
        raise ValueError("Repeated or incomplete D recording roster")
    jobs = []
    for name, n in available:
        if (
            n not in range(2, 6)
            or len(Path(name).parts) != 2
            or Path(name).is_absolute()
            or ".." in Path(name).parts
            or str(Path(name)) != name
        ):
            raise ValueError("Invalid recording or finger count")
        if (args.cases and name not in args.cases) or (args.fingers and n not in args.fingers):
            continue
        path = src / "I/pairs" / name / f"{n}f.json"
        jobs.append({"case": name, "fingers": n, "record": digest(path)})
    if not jobs or set(args.cases or ()) - {j["case"] for j in jobs}:
        raise ValueError("No matching recording for the requested hands")
    folders = ("reachable_dots", "dot_reachability", "contact_ik")
    modules = [p for folder in folders for p in (ROOT / "experiments" / folder).glob("*.py")]
    modules.extend(ROOT / "video_grasps" / p for p in config["code"])
    modules.append(ROOT / "video_grasps/gpu_lift/mass.py")
    return {
        "method": "reachable_dots_B",
        "source": str(src),
        "jobs": jobs,
        "total_available": len(available),
        "source_config": manifest["config"],
        "source_manifest": digest(src / "sites/completed.json"),
        "branches": args.branches,
        "steps": args.steps,
        "thresholds": {
            "target_mm": 1000 * TARGET,
            "angle_deg": ANGLE,
            "gap_mm": 1000 * GAP,
            "interference_mm": 1000 * INTERFERENCE,
        },
        "code": {str(p.relative_to(ROOT)): digest(p) for p in sorted(modules)},
        "wonik_urdf": digest(URDF) if any(j["fingers"] == 3 for j in jobs) else None,
    }


def folder(root, job):
    return root / "pairs" / job["case"] / f"{job['fingers']}f"


@lru_cache(maxsize=4)
def prior_for(n, path):
    return Prior(get_hand(n, CALIBRATION), path)


def publish(directory, job, config_sha, report, targets):
    """Commit named outputs only after independent checks. Failed sets have no target file."""
    passed = report["status"] == "placed"
    if passed != (targets is not None) or (passed and not report["pose"]["passed"]):
        raise ValueError("Missing or unverified final contact set")
    row = {
        "case": job["case"],
        "fingers": job["fingers"],
        "status": report["status"],
        "mass_kg": report["collision"]["object_mass_kg"],
        "placed": passed,
        "balanced": report.get("support", {}).get("balanced"),
        "stage": report.get("stage"),
        "fits": report.get("fits", 0),
        "reasons": "|".join(report.get("closest_failed", [])),
    }
    if passed:
        row.update(residual=report["support"]["residual"], max_move_mm=max(report["displacement_mm"]))
    metrics = report.get("pose", report.get("closest_metrics"))
    if metrics is not None:
        row.update(
            {k: metrics[k] for k in ("max_pad_mm", "max_local_gap_mm", "max_abs_gap_mm", "max_angle_deg")}
        )
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as tmp:
        staging = Path(tmp)
        checkpoint(staging / "selection.json", report)
        files = {"selection.json": digest(staging / "selection.json")}
        if passed:
            save_npz(staging / "after.npz", dict(targets, selection_sha256=files["selection.json"]))
            files["after.npz"] = digest(staging / "after.npz")
            pose = report["pose"]
            save_npz(
                staging / "pose.npz",
                {
                    "wrist": pose["wrist"],
                    "controls": pose["controls"],
                    "joint_names": pose["joint_names"],
                    "joint_positions": pose["joint_positions"],
                    "reference_pose": targets["reference_pose"],
                    "finger_names": targets["finger_names"],
                    "targets_sha256": files["after.npz"],
                    "pad_point_world_m": pose["pad_point_world_m"],
                    "object_point_world_m": pose["object_point_world_m"],
                    "pad_normal_world": pose["pad_normal_world"],
                    "object_normal_world": pose["object_normal_world"],
                },
            )
            files["pose.npz"] = digest(staging / "pose.npz")
        checkpoint(
            staging / "result.json", {"job": job, "row": row, "files": files, "config_sha256": config_sha}
        )
        staging.rename(directory)
    return row


def cached(root, job, config_sha):
    path = folder(root, job)
    if not path.exists():
        return None
    saved = read(path / "result.json")
    row = saved["row"]
    expected = {"selection.json", "after.npz", "pose.npz"} if row["placed"] else {"selection.json"}
    if (
        saved["job"] != job
        or saved["config_sha256"] != config_sha
        or (row["case"], row["fingers"]) != (job["case"], job["fingers"])
        or row["placed"] != (row["status"] == "placed")
        or set(saved["files"]) != expected
        or {p.name for p in path.iterdir()} != expected | {"result.json"}
        or any(digest(path / k) != h for k, h in saved["files"].items())
    ):
        raise ValueError(f"Changed DOT checkpoint {path}")
    return row


def trial(root, job, config_sha, source, source_sha, branches, steps):
    start = perf_counter()
    try:
        n = job["fingers"]
        path = source / "sites/config.json"
        if (
            digest(path) != source_sha
            or digest(source / "I/pairs" / job["case"] / f"{n}f.json") != job["record"]
        ):
            raise ValueError("Changed recording or source settings during generation")
        config = read(path)
        scene = load_scene(source, job["case"], n, config)
        prior = prior_for(n, Path(config["reference"]) / "models" / f"fingerprints_{n}.npz")
        report, targets = generate(scene, prior, config, branches=branches, steps=steps)
        row = publish(folder(root, job), job, config_sha, report, targets)
    except Exception:  # noqa: BLE001 - preserve failed pair tracebacks for --resume
        return None, traceback.format_exc(), perf_counter() - start
    return row, None, perf_counter() - start


def summary(root, spec, results, errors):
    ready = list(results.values())

    def label(rows, total):
        placed = sum(r["placed"] for r in rows)
        balanced = sum(bool(r["balanced"]) for r in rows)
        return f"{placed}/{total} | {balanced}/{total}"

    print(f"Processed {len(ready)}/{len(spec['jobs'])} | errors {len(errors)}")
    print("Hand | verified DOTs | verified and balanced")
    for n, count in sorted(Counter(j["fingers"] for j in spec["jobs"]).items()):
        print(f"{n}F | {label([r for r in ready if r['fingers'] == n], count)}")
    print(f"All | {label(ready, len(spec['jobs']))}")
    if errors:
        print(f"Error logs in {root / 'errors'}")


def finalize(root, spec, results):
    rows = [results[folder(root, j)] for j in spec["jobs"]]
    tmp = root / "summary.csv.tmp"
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(root / "summary.csv")
    checkpoint(
        root / "completed.json",
        {
            "config": digest(root / "config.json"),
            "summary": digest(root / "summary.csv"),
            "pairs": {str(p.relative_to(root)): digest(p / "result.json") for p in results},
        },
    )


def run(args):
    root = args.output
    if args.status:
        spec = read(root / "config.json")
        records = {p.parent: read(p)["row"] for p in (root / "pairs").glob("*/*/*f/result.json")}
        return summary(root, spec, records, list((root / "errors").glob("*/*/*f.log")))
    spec = plan(args)
    jobs = spec["jobs"]
    print(
        f"Selected {len(jobs)}/{spec['total_available']} | hands {dict(Counter(j['fingers'] for j in jobs))}"
    )
    print(f"Output {root}")
    if args.plan:
        return
    config = root / "config.json"
    if args.resume and not config.is_file():
        raise ValueError("Cannot resume without an existing config.json")
    root.mkdir(parents=True, exist_ok=args.resume)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            if read(config) != spec:
                raise ValueError("Changed cohort, inputs, code or settings. Use a new output.")
        else:
            checkpoint(config, spec)
        config_sha = digest(config)
        records, todo, errors = {}, [], []
        for job in jobs:
            row = cached(root, job, config_sha)
            if row is None:
                todo.append(job)
            else:
                records[folder(root, job)] = row
        if (root / "completed.json").exists():
            done = read(root / "completed.json")
            if (
                todo
                or done["config"] != config_sha
                or done["summary"] != digest(root / "summary.csv")
                or done["pairs"] != {str(p.relative_to(root)): digest(p / "result.json") for p in records}
            ):
                raise ValueError("Changed completed experiment")
            return summary(root, spec, records, errors)
        if todo:
            with ProcessPoolExecutor(
                max_workers=min(args.workers, len(todo)), mp_context=get_context("spawn")
            ) as pool:
                futures = {
                    pool.submit(
                        trial,
                        root,
                        j,
                        config_sha,
                        args.input,
                        spec["source_config"],
                        spec["branches"],
                        spec["steps"],
                    ): j
                    for j in todo
                }
                for future in as_completed(futures):
                    job = futures[future]
                    row, error, seconds = future.result()
                    log = root / "errors" / job["case"] / f"{job['fingers']}f.log"
                    if error:
                        log.parent.mkdir(parents=True, exist_ok=True)
                        log.write_text(error)
                        errors.append(log)
                        status = f"error {log}"
                    else:
                        log.unlink(missing_ok=True)
                        records[folder(root, job)] = row
                        status = row["status"]
                    print(
                        f"[{len(records) + len(errors)}/{len(jobs)}] {job['case']} "
                        f"{job['fingers']}f {status} {seconds:.1f}s"
                    )
        summary(root, spec, records, errors)
        if errors:
            raise SystemExit("Correct the errors, then resume with --resume")
        finalize(root, spec, records)
