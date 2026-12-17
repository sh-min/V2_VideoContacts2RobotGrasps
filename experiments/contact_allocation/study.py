"""Condition N. Allocate the DOT wrench over actual contacts on M's cohort."""

import argparse
import fcntl
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

from experiments.contact_ik.plan import ROOT, entry, key, read
from experiments.contact_ik.study import save
from experiments.contact_tracking.plan import fingerprints, measured
from experiments.contact_tracking.study import _checksum
from experiments.lift_support.plan import diagnostics
from experiments.lift_support.study import completed as verify_checkpoints
from video_grasps.files import digest

from .plan import plan, transfer_metrics
from .replay import input_paths, replay
from .report import publish


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "runs/dot_pivot_M", help="Completed M archive")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=6, help="Native CPU processes")
    parser.add_argument(
        "--scope",
        choices=("failures", "common"),
        help="J hand failures (default) or the common sub-millimetre failures",
    )
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--fingers", type=int, nargs="+", choices=range(2, 6))
    parser.add_argument("--resume", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Verify archives without simulation")
    mode.add_argument("--status", action="store_true")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("Choose a positive number of workers")
    if (args.cases or args.fingers) and not (args.output or args.plan):
        parser.error("Choose a separate --output for a custom subset")
    args.input = args.input.resolve()
    args.output = (args.output or ROOT / "runs/contact_allocation_N").resolve()
    if not args.scope:
        path = args.output / "config.json"
        args.scope = read(path)["scope"] if args.resume and path.is_file() else "failures"
    return args


def trial(source, root, batch, job):
    started = perf_counter()
    work = batch / job["case"] / f"{job['fingers']}f"
    work.mkdir(parents=True)
    result = dict(job, work=str(work.relative_to(root)), status="error")
    try:
        row = read(entry(source, job))
        paths = input_paths(source, row)
        if fingerprints(source, row, paths) != job["source_sha256"]:
            raise ValueError("J inputs changed after scheduling")
        report, native = replay(source, row, work)
        new = measured(paths["fit"], native, job["weight_n"])
        if (
            new["success"] != report["physical_success"]
            or report["reference"] != "dot_success"
            or new["started_on_support"] != report["started_on_support"]
        ):
            raise ValueError("N recording differs from replay verdict")
        new.update(
            tip_clipped=report["tip_clipped"],
            saturation_frames=report["saturation_frames"],
            **diagnostics(native),
            **transfer_metrics(native, job["weight_n"], allocated=True),
        )
        files = {str(p.relative_to(root)): digest(p) for p in (native, work / "metrics.json")}
        result.update(status="evaluated", N=new, files=files)
    except Exception as exc:  # noqa: BLE001 - store the failing case so resume can retry it
        result["error"] = f"{type(exc).__name__}: {exc}"
        (work / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
    result["seconds"] = perf_counter() - started
    result["record_sha256"] = _checksum(result)
    return result


def completed(root, spec):
    # Reuse L's archive checks, including matching jobs and input fingerprints.
    try:
        return verify_checkpoints(root, spec)
    except ValueError as exc:
        raise ValueError(str(exc).replace("Changed L ", "Changed N ")) from exc


def status(root):
    if not (root / "config.json").is_file():
        print(f"No N checkpoints at {root}")
        return
    spec = read(root / "config.json")
    if spec["arm"] != "N":
        raise ValueError("Expected N results")
    rows = [read(entry(root, j)) for j in spec["jobs"] if entry(root, j).is_file()]
    errors = [r for r in rows if r["status"] == "error"]
    wins = sum(r.get("N", {}).get("success", False) for r in rows)
    n = len(spec["jobs"])
    print(f"N processed {len(rows)}/{n} | successes {wins}/{n} | errors {len(errors)}")
    if errors:
        print(root / errors[-1]["work"] / "error.log", errors[-1]["error"])
    if (root / "comparison.md").exists():
        print(root / "comparison.md")


def evaluate(root, spec, workers, records):
    todo = [j for j in spec["jobs"] if key(j) not in records]
    publish(root, spec, records)
    if not todo:
        return
    batch = Path(mkdtemp(dir=root, prefix="batch_"))
    workers = min(workers, len(todo))
    print(f"N pending {len(todo)} | CPU workers {workers}", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        tasks = {pool.submit(trial, Path(spec["source"]), root, batch, j): j for j in todo}
        try:
            for task in as_completed(tasks):
                row = task.result()
                job = tasks[task]
                if any(row[k] != v for k, v in job.items()):
                    raise ValueError("Unexpected N trial")
                save(entry(root, job), row)
                records[key(job)] = row
                n = len(records)
                print(
                    f"[{n}/{len(spec['jobs'])}] {job['case']} {job['fingers']}f "
                    f"{row.get('error', row['status'])} | N {row.get('N', {}).get('success')} "
                    f"| {row['seconds']:.1f}s",
                    flush=True,
                )
                if n <= 3 or n % 10 == 0 or row["status"] == "error":
                    publish(root, spec, records)
        finally:
            for task in tasks:
                task.cancel()
            publish(root, spec, records)


def run(args):
    root = args.output
    if args.status:
        return status(root)
    if args.resume and not (root / "config.json").is_file():
        raise ValueError("No N configuration. For the first run omit --resume.")
    if root.exists() and not (args.resume or args.plan):
        raise ValueError(f"{root} already exists. Use --resume or choose a fresh --output.")
    spec = plan(args)
    if args.plan:
        count = len(completed(root, spec)) if args.resume else 0
        print(f"Verified {count} N results | pending {len(spec['jobs']) - count} | no simulation run")
        return
    if not args.resume:
        root.mkdir(parents=True, exist_ok=False)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = completed(root, spec) if args.resume else {}
        save(root / "config.json", spec)
        evaluate(root, spec, args.workers, records)
        status(root)
        errors = sum(r["status"] == "error" for r in records.values())
        if errors or len(records) != len(spec["jobs"]):
            raise SystemExit(f"{errors} errors in N. Inspect logs and use --resume.")
