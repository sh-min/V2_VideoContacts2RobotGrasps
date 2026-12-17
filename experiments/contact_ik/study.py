"""Run J once per I DOT success. No controller or DOT simulation is selected by hand outcome."""

import argparse
import fcntl
import json
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

from video_grasps.files import digest

from .plan import DEFAULT_INPUT, ROOT, baseline_row, entry, input_hash, key, plan, read
from .report import publish

NO_START = "No clear near-grasp start for this hand and demonstration"


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Parent of I/ and comparison.csv")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=6, help="Parallel native CPU processes")
    parser.add_argument("--scope", choices=["all", "failures", "regressions"], default="all")
    parser.add_argument("--cases", nargs="+", help="Recording name(s), e.g. apple/0")
    parser.add_argument("--fingers", type=int, choices=range(2, 6), nargs="+")
    parser.add_argument("--resume", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true", help="Check inputs without IK or simulation")
    modes.add_argument("--status", action="store_true", help="Read the saved counts only")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("Give a positive number of workers")
    if (args.cases or args.fingers) and not args.output:
        parser.error("Choose a separate --output for a custom subset")
    suffix = "" if args.scope == "all" else "_" + args.scope
    args.input = args.input.resolve()
    args.output = (args.output or ROOT / "runs" / ("contact_ik_J" + suffix)).resolve()
    return args


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def trial(source, output, attempt, job):
    from .metrics import measure
    from .replay import replay, source_paths

    started = perf_counter()
    work = attempt / job["case"] / f"{job['fingers']}f"
    work.mkdir(parents=True)
    result = dict(job, work=str(work.relative_to(output)), status="error")
    try:
        row = baseline_row(source, job)
        if input_hash(source, row) != job["source_sha256"]:
            raise ValueError("I inputs changed after scheduling")
        old = measure(*source_paths(source, row), row["weight_n"])
        if old["success"] != job["I_success"]:
            raise ValueError("I native trace and physical verdict disagree")
        old.update(tip_clipped=row["tip_clipped"], saturation_frames=row["saturation_frames"])
        result["I"] = old
        try:
            report, fit_path, native_path = replay(source, row, work)
        except ValueError as exc:
            if str(exc) != NO_START:
                raise
            result["status"] = "no_clear_start"
        else:
            new = measure(fit_path, native_path, row["weight_n"])
            if new["success"] != report["physical_success"] or report["reference"] != "dot_success":
                raise ValueError("J native trace or reference mismatch")
            new.update(tip_clipped=report["tip_clipped"], saturation_frames=report["saturation_frames"])
            files = {str(p.relative_to(output)): digest(p) for p in (fit_path, native_path)}
            result.update(status="evaluated", J=new, files=files)
    except Exception as exc:  # noqa: BLE001 - record the failed pair for --resume
        result["error"] = f"{type(exc).__name__}: {exc}"
        (work / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
    result["seconds"] = perf_counter() - started
    return result


def completed(root, spec):
    records = {}
    for job in spec["jobs"]:
        path = entry(root, job)
        if not path.exists():
            continue
        row = read(path)
        if any(row[k] != v for k, v in job.items()):
            raise ValueError(f"Changed trial identity in {path}")
        if row["status"] == "error":
            continue
        if row["status"] not in ("evaluated", "no_clear_start") or row["I"]["success"] != job["I_success"]:
            raise ValueError(f"Invalid J record in {path}")
        if row["status"] == "evaluated":
            files = row["files"]
            if {Path(p).name for p in files} != {"fit.npz", "native.npz"} or any(
                digest(root / name) != h for name, h in files.items()
            ):
                raise ValueError(f"Changed J archive for {key(job)}")
        records[key(job)] = row
    return records


def status(root):
    if not (root / "config.json").is_file():
        print(f"No J checkpoints at {root}")
        return
    spec = read(root / "config.json")
    records = [read(p) for p in (root / "pairs").glob("*/*/*f.json")]
    n = len(spec["jobs"])
    errors = sum(r["status"] == "error" for r in records)
    blocked = sum(r["status"] == "no_clear_start" for r in records)
    wins = sum(r.get("J", {}).get("success", False) for r in records)
    print(
        f"J processed {len(records)}/{n} | hand success {wins}/{n} | no clear start {blocked} | errors {errors}"
    )
    if errors:
        last = next(r for r in reversed(records) if r["status"] == "error")
        print(root / last["work"] / "error.log", last["error"])
    if (root / "comparison.md").is_file():
        print(root / "comparison.md")


def evaluate(root, spec, workers, records):
    todo = [j for j in spec["jobs"] if key(j) not in records]
    if not todo:
        publish(root, spec, records)
        return
    attempt = Path(mkdtemp(dir=root, prefix="batch_"))
    n = len(spec["jobs"])
    print(f"Native hand replay · {len(todo)} pending | CPU workers {min(workers, len(todo))}")
    start = perf_counter()
    pool = ProcessPoolExecutor(max_workers=min(workers, len(todo)), mp_context=get_context("spawn"))
    try:
        tasks = {pool.submit(trial, Path(spec["source"]), root, attempt, job): job for job in todo}
        for future in as_completed(tasks):
            job = tasks[future]
            row = future.result()
            if any(row[k] != v for k, v in job.items()):
                raise ValueError("Unexpected worker result")
            save(entry(root, job), row)
            records[key(job)] = row
            count = len(records)
            label = row.get("error", row["status"])
            print(
                f"[{count}/{n}] {job['case']} {job['fingers']}f {label} | "
                f"I {job['I_success']} → J {row.get('J', {}).get('success')} | {row['seconds']:.1f}s"
            )
            if count <= 3 or count % 10 == 0 or row["status"] == "error":
                publish(root, spec, records)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        publish(root, spec, records)
    print(f"Elapsed {perf_counter() - start:.1f}s")


def run(args):
    root = args.output
    if args.status:
        return status(root)
    if not args.resume and not args.plan and root.exists():
        raise ValueError(f"{root} already exists. Use --resume or a fresh --output.")
    if args.resume and not (root / "config.json").is_file():
        raise ValueError(f"Missing J config at {root}. For a first run omit --resume.")
    spec = plan(args)
    if args.resume and read(root / "config.json") != spec:
        raise ValueError("Changed J cohort, code or I inputs. Use a fresh --output.")
    if args.plan:
        if args.resume:
            print(f"Verified {len(completed(root, spec))}/{len(spec['jobs'])} J checkpoints")
        print("Input check complete. No IK or simulation run.")
        return
    if not args.resume:
        root.mkdir(parents=True, exist_ok=False)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume:
            save(root / "config.json", spec)
        records = completed(root, spec) if args.resume else {}
        evaluate(root, spec, args.workers, records)
        status(root)
        errors = sum(r["status"] == "error" for r in records.values())
        if errors or len(records) != len(spec["jobs"]):
            raise SystemExit(f"{errors} trial errors. Inspect error logs and use --resume.")
