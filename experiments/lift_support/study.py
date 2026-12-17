"""Run L on J hand failures first, then optionally extend to every J recording."""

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
from experiments.contact_tracking.plan import DEFAULT_INPUT, fingerprints, measured
from experiments.contact_tracking.study import _checksum
from video_grasps.files import digest

from .plan import diagnostics, plan
from .replay import input_paths, replay
from .report import publish


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Frozen J archive")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--comparison", type=Path, default=ROOT / "runs/contact_tracking_K")
    comparison.add_argument("--j-only", action="store_true", help="Omit the K comparison")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=6, help="Native CPU processes")
    parser.add_argument(
        "--scope",
        choices=("remaining", "failures", "all"),
        help="K failures, J failures (default), or all successful DOT trials",
    )
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--fingers", type=int, choices=range(2, 6), nargs="+")
    parser.add_argument("--resume", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true", help="Read and verify inputs without simulation")
    modes.add_argument("--status", action="store_true")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("Choose a positive number of workers")
    if (args.cases or args.fingers) and not (args.output or args.plan):
        parser.error("Choose a separate --output for a custom subset")
    args.input = args.input.resolve()
    args.comparison = None if args.j_only else args.comparison.resolve()
    args.output = (args.output or ROOT / "runs/lift_support_L").resolve()
    if args.scope is None:
        cfg = args.output / "config.json"
        args.scope = read(cfg)["scope"] if args.resume and cfg.is_file() else "failures"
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
            raise ValueError("L replay and recorded verdict differ")
        new.update(
            tip_clipped=report["tip_clipped"],
            saturation_frames=report["saturation_frames"],
            **diagnostics(native),
        )
        files = {str(p.relative_to(root)): digest(p) for p in (native, work / "metrics.json")}
        result.update(status="evaluated", L=new, files=files)
    except Exception as exc:  # noqa: BLE001 - preserve all other trials, retry errors on resume
        result["error"] = f"{type(exc).__name__}: {exc}"
        (work / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
    result["seconds"] = perf_counter() - started
    result["record_sha256"] = _checksum(result)
    return result


def completed(root, spec):
    """Only a superset of the previous cohort with identical settings may reuse a trial."""
    old = read(root / "config.json")

    def common(cfg):
        return {k: v for k, v in cfg.items() if k not in {"jobs", "scope"}}

    jobs = {key(j): j for j in spec["jobs"]}
    if common(old) != common(spec) or any(jobs.get(key(j)) != j for j in old["jobs"]):
        raise ValueError("Changed L inputs or narrower scope. Choose a new --output.")
    records = {}
    for job in old["jobs"]:
        path = entry(root, job)
        if not path.is_file():
            continue
        row = read(path)
        sha = row.pop("record_sha256", None)
        if sha != _checksum(row) or any(row.get(k) != v for k, v in job.items()):
            raise ValueError(f"Changed L record {path}")
        row["record_sha256"] = sha
        if row["status"] == "error":
            continue
        expected = {str(Path(row["work"]) / f) for f in ("native.npz", "metrics.json")}
        if (
            row["status"] != "evaluated"
            or row["files"].keys() != expected
            or any(digest(root / f) != h for f, h in row["files"].items())
        ):
            raise ValueError(f"Changed L files {path}")
        records[key(job)] = row
    return records


def status(root):
    path = root / "config.json"
    if not path.is_file():
        print(f"No L checkpoints at {root}")
        return
    spec = read(path)
    if spec["arm"] != "L":
        raise ValueError(f"Expected L results at {root}")
    results = [read(entry(root, j)) for j in spec["jobs"] if entry(root, j).is_file()]
    wins = sum(r.get("L", {}).get("success", False) for r in results)
    errors = [r for r in results if r["status"] == "error"]
    n = len(spec["jobs"])
    print(f"L processed {len(results)}/{n} | successes {wins}/{n} | errors {len(errors)}")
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
    print(f"L pending {len(todo)} | CPU workers {workers}", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        tasks = {pool.submit(trial, Path(spec["source"]), root, batch, j): j for j in todo}
        try:
            for task in as_completed(tasks):
                row = task.result()
                job = tasks[task]
                if any(row[k] != v for k, v in job.items()):
                    raise ValueError("Unexpected L trial")
                save(entry(root, job), row)
                records[key(job)] = row
                n = len(records)
                print(
                    f"[{n}/{len(spec['jobs'])}] {job['case']} {job['fingers']}f "
                    f"{row.get('error', row['status'])} | L {row.get('L', {}).get('success')} "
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
        raise ValueError("No L configuration. For the first run omit --resume.")
    if root.exists() and not (args.resume or args.plan):
        raise ValueError(f"{root} already exists. Use --resume or choose a fresh --output.")
    spec = plan(args)
    if args.plan:
        count = len(completed(root, spec)) if args.resume else 0
        print(f"Verified {count} L results | pending {len(spec['jobs']) - count} | no simulation run")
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
            raise SystemExit(f"{errors} errors in L. Inspect logs and use --resume.")
