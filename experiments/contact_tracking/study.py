"""Run K hand tracking only on J failures, with the saved J fit and DOT trajectory."""

import argparse
import fcntl
import hashlib
import json
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

from experiments.contact_ik.plan import ROOT, entry, key, read
from experiments.contact_ik.study import save
from video_grasps.files import digest

from .plan import DEFAULT_INPUT, fingerprints, measured, plan
from .report import publish


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Completed contact_ik_J archive")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=6, help="Parallel native CPU processes")
    parser.add_argument(
        "--scope",
        choices=("failures", "missing"),
        default="failures",
        help="All J failures or only those missing contact before lift",
    )
    parser.add_argument("--cases", nargs="+", help="Recording name(s), e.g. attached_container/0")
    parser.add_argument("--fingers", type=int, choices=range(2, 6), nargs="+")
    parser.add_argument("--resume", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true", help="Verify recordings without simulation")
    modes.add_argument("--status", action="store_true", help="Read saved counts only")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("Give a positive number of workers")
    if (args.cases or args.fingers) and not args.output and not args.plan:
        parser.error("Choose a separate --output for a custom subset")
    suffix = "_missing" if args.scope == "missing" else ""
    args.input = args.input.resolve()
    args.output = (args.output or ROOT / "runs" / ("contact_tracking_K" + suffix)).resolve()
    return args


def _checksum(row):
    payload = json.dumps(row, allow_nan=False, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def trial(source, output, attempt, job):
    from .replay import input_paths, replay

    started = perf_counter()
    work = attempt / job["case"] / f"{job['fingers']}f"
    work.mkdir(parents=True)
    result = dict(job, work=str(work.relative_to(output)), status="error")
    try:
        row = read(entry(source, job))
        paths = input_paths(source, row)
        if row["J"]["success"] is not False or fingerprints(source, row, paths) != job["source_sha256"]:
            raise ValueError("J inputs changed after scheduling")
        report, native = replay(source, row, work)
        new = measured(paths["fit"], native, job["weight_n"])
        if (
            new["success"] != report["physical_success"]
            or report["reference"] != "dot_success"
            or new["started_on_support"] != report["started_on_support"]
        ):
            raise ValueError("K native trace or reference mismatch")
        new.update(tip_clipped=report["tip_clipped"], saturation_frames=report["saturation_frames"])
        files = {str(p.relative_to(output)): digest(p) for p in (native, work / "metrics.json")}
        result.update(status="evaluated", K=new, files=files)
    except Exception as exc:  # noqa: BLE001 - isolate failures and retry only these cases on resume
        result["error"] = f"{type(exc).__name__}: {exc}"
        (work / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
    result["seconds"] = perf_counter() - started
    result["record_sha256"] = _checksum(result)
    return result


def completed(root, spec):
    """Validate both the saved metrics and the native trace before reusing a K result."""
    records = {}
    for job in spec["jobs"]:
        path = entry(root, job)
        if not path.exists():
            continue
        row = read(path)
        sha = row.pop("record_sha256", None)
        if _checksum(row) != sha or any(row[k] != v for k, v in job.items()):
            raise ValueError(f"Changed K record in {path}")
        row["record_sha256"] = sha
        if row["status"] == "error":
            continue
        if row["status"] != "evaluated" or not isinstance(row["K"]["success"], bool):
            raise ValueError(f"Invalid K verdict in {path}")
        files = row["files"]
        expected = {str(Path(row["work"]) / name) for name in ("native.npz", "metrics.json")}
        if files.keys() != expected or any(digest(root / name) != h for name, h in files.items()):
            raise ValueError(f"Changed K archive for {key(job)}")
        records[key(job)] = row
    return records


def status(root):
    if not (root / "config.json").is_file():
        print(f"No K checkpoints at {root}")
        return
    spec = read(root / "config.json")
    if spec["arm"] != "K":
        raise ValueError(f"Expected a K archive at {root}")
    records = [read(p) for j in spec["jobs"] if (p := entry(root, j)).is_file()]
    errors = [r for r in records if r["status"] == "error"]
    wins = sum(r.get("K", {}).get("success", False) for r in records)
    n = len(spec["jobs"])
    print(f"K processed {len(records)}/{n} | recovered {wins}/{n} | errors {len(errors)}")
    if errors:
        print(root / errors[-1]["work"] / "error.log", errors[-1]["error"])
    if (root / "comparison.md").is_file():
        print(root / "comparison.md")


def evaluate(root, spec, workers, records):
    todo = [j for j in spec["jobs"] if key(j) not in records]
    if not todo:
        publish(root, spec, records)
        return
    attempt = Path(mkdtemp(dir=root, prefix="batch_"))
    n = len(spec["jobs"])
    workers = min(workers, len(todo))
    print(f"Native hand tracking · {len(todo)} pending | CPU workers {workers}", flush=True)
    start = perf_counter()
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))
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
                f"K {row.get('K', {}).get('success')} | {row['seconds']:.1f}s",
                flush=True,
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
        raise ValueError(f"Missing K config at {root}. For a first run omit --resume.")
    spec = plan(args)
    if args.resume and read(root / "config.json") != spec:
        raise ValueError("Changed K cohort, code or J inputs. Use a fresh --output.")
    if args.plan:
        if args.resume:
            print(f"Verified {len(completed(root, spec))}/{len(spec['jobs'])} K checkpoints")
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
