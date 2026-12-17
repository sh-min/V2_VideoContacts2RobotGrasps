"""Run penetration-constrained DOT generation on an exact cohort from completed experiment B."""

import argparse
import fcntl
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

from experiments.reachable_dots import study as base
from video_grasps.compare.full import checkpoint, read
from video_grasps.files import digest

METHOD = "projected_dots_C"


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=base.SOURCE)
    parser.add_argument("--baseline", type=Path, default=base.OUTPUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cohort", choices=("failures", "all"), default="failures")
    parser.add_argument("--cases", nargs="+", help="Recording IDs, e.g. banana/0")
    parser.add_argument("--fingers", type=int, choices=range(2, 6), nargs="+")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--branches", type=int, default=3)
    parser.add_argument(
        "--steps", type=int, default=40, help="Seed IK and constrained SQP budget (minimum 4)"
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=2,
        help="Total fit rounds including the initial fit (default 2: initial plus one DOT update)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--plan", action="store_true", help="Validate the baseline and print counts only")
    mode.add_argument("--status", action="store_true")
    args = parser.parse_args(argv)
    if args.steps < 4:
        parser.error("--steps must be at least 4")
    if min(args.workers, args.branches, args.rounds) < 1:
        parser.error("workers, branches and rounds must be positive")
    if (args.cases or args.fingers) and not (args.output or args.plan):
        parser.error("Choose a separate --output for a subset")
    args.input, args.baseline = args.input.resolve(), args.baseline.resolve()
    args.output = (args.output or base.ROOT / "runs" / f"{METHOD}_{args.cohort}").resolve()
    for src in (args.input, args.baseline):
        if args.output.is_relative_to(src) or src.is_relative_to(args.output):
            parser.error("Keep the output separate from experiment B and its inputs")
    return args


def _completed(root, jobs):
    """Check the manifest against the exact roster before reusing any results."""
    done = read(root / "completed.json")
    paths = [base.folder(root, j) for j in jobs]
    if (
        done["config"] != digest(root / "config.json")
        or done["summary"] != digest(root / "summary.csv")
        or done["pairs"] != {str(p.relative_to(root)): digest(p / "result.json") for p in paths}
    ):
        raise ValueError(f"Changed or incomplete experiment at {root}")
    return done["config"]


def _depth(path):
    # max_abs_gap_mm also counts separation. Use signed minima on the selected or closest pose.
    report = read(path / "selection.json")
    metrics = report.get("pose", report.get("closest_metrics"))
    return max(0.0, -min(metrics["gap_mm"])) if metrics is not None else None


def plan(args):
    # Verify the full B run (including the source recording hashes) before applying any filters.
    b = read(args.baseline / "config.json")
    spec = base.plan(
        argparse.Namespace(
            input=args.input, cases=None, fingers=None, branches=args.branches, steps=args.steps
        )
    )
    if dict(spec, branches=b["branches"], steps=b["steps"]) != b:
        raise ValueError("Experiment B differs from the frozen code, recordings or configuration")
    config_sha = _completed(args.baseline, b["jobs"])
    jobs, placed = [], 0
    for job in b["jobs"]:
        row = base.cached(args.baseline, job, config_sha)
        placed += int(row["placed"])
        if (
            (args.cohort == "failures" and row["placed"])
            or (args.cases and job["case"] not in args.cases)
            or (args.fingers and job["fingers"] not in args.fingers)
        ):
            continue
        previous = {f"b_{k}": row[k] for k in ("placed", "balanced", "status", "reasons")}
        previous["b_penetration_mm"] = _depth(base.folder(args.baseline, job))
        jobs.append(dict(job, baseline=previous))
    if not jobs or set(args.cases or ()) - {j["case"] for j in jobs}:
        raise ValueError("No matching pair for the requested cohort, recordings and hands")
    for p in sorted(Path(__file__).parent.glob("*.py")):
        spec["code"][str(p.relative_to(base.ROOT))] = digest(p)
    return dict(
        spec,
        method=METHOD,
        jobs=jobs,
        cohort=args.cohort,
        rounds=args.rounds,
        baseline=str(args.baseline),
        baseline_manifest=digest(args.baseline / "completed.json"),
        baseline_placed=placed,
        baseline_steps=b["steps"],
        baseline_branches=b["branches"],
    )


def trial(root, job, config_sha, source, source_sha, branches, steps, rounds):
    from .generate import generate

    n = job["fingers"]
    path = source / "sites/config.json"
    if digest(path) != source_sha or digest(source / "I/pairs" / job["case"] / f"{n}f.json") != job["record"]:
        raise ValueError("Changed recording or source settings during generation")
    config = read(path)
    scene = base.load_scene(source, job["case"], n, config)
    prior = base.prior_for(n, Path(config["reference"]) / "models" / f"fingerprints_{n}.npz")
    report, targets = generate(scene, prior, config, branches=branches, steps=steps, rounds=rounds)
    return base.publish(base.folder(root, job), job, config_sha, report, targets)


def _paired(root, job, row):
    before = job["baseline"]
    return dict(
        row,
        **before,
        penetration_mm=_depth(base.folder(root, job)),
        recovered=not before["b_placed"] and row["placed"],
        lost=before["b_placed"] and not row["placed"],
    )


def summary(spec, pairs, errors):
    print(f"Processed {len(pairs)}/{len(spec['jobs'])} | errors {len(errors)}")
    print("Matched pairs | B placed | C placed | C placed and balanced | recovered | lost")

    def rate(count, total):
        return f"{count}/{total}" if total else "-"

    def show(label, rows):
        success = sum(r["b_placed"] for r in rows)
        values = [rate(sum(bool(r[k]) for r in rows), len(rows)) for k in ("b_placed", "placed", "balanced")]
        values.append(rate(sum(r["recovered"] for r in rows), len(rows) - success))
        values.append(rate(sum(r["lost"] for r in rows), success))
        print(" | ".join([label, *values]))

    for n in sorted({j["fingers"] for j in spec["jobs"]}):
        show(f"{n}F", [r for r in pairs.values() if r["fingers"] == n])
    show("All matched", list(pairs.values()))


def _execute(args, spec, config_sha, todo, pairs, errors):
    root = args.output
    start = perf_counter()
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
                spec["rounds"],
            ): j
            for j in todo
        }
        for future in as_completed(futures):
            job = futures[future]
            dest = base.folder(root, job)
            log = root / "errors" / job["case"] / f"{job['fingers']}f.log"
            try:
                row = future.result()
            except Exception:  # noqa: BLE001 - Preserve the per-pair traceback for --resume.
                log.parent.mkdir(parents=True, exist_ok=True)
                log.write_text(traceback.format_exc())
                errors.append(log)
                status = f"error {log}"
            else:
                log.unlink(missing_ok=True)
                pairs[dest] = _paired(root, job, row)
                status = row["status"]
            print(
                f"[{len(pairs) + len(errors)}/{len(spec['jobs'])}] {job['case']} {job['fingers']}f "
                f"{status} | elapsed {perf_counter() - start:.1f}s"
            )


def _load(root, spec):
    config_sha = digest(root / "config.json")
    pairs, todo = {}, []
    for job in spec["jobs"]:
        row = base.cached(root, job, config_sha)
        if row is None:
            todo.append(job)
        else:
            pairs[base.folder(root, job)] = _paired(root, job, row)
    if (root / "completed.json").exists():
        _completed(root, spec["jobs"])
    return config_sha, pairs, todo


def run(args):
    root = args.output
    config = root / "config.json"
    spec = read(config) if args.status else plan(args)
    if spec["method"] != METHOD:
        raise ValueError("Expected projected DOT experiment C")
    jobs = spec["jobs"]
    print(
        f"B verified DOTs {spec['baseline_placed']}/{spec['total_available']} | "
        f"{spec['cohort']} selected {len(jobs)}/{spec['total_available']} | "
        f"hands {dict(sorted(Counter(j['fingers'] for j in jobs).items()))}"
    )
    print(f"Output {root}")
    if args.plan:
        return
    if args.status:
        _, pairs, _ = _load(root, spec)
        return summary(spec, pairs, list((root / "errors").glob("*/*/*f.log")))
    if args.resume and (not config.is_file() or read(config) != spec):
        raise ValueError("Cannot resume with missing or changed cohort, code, inputs or settings")
    root.mkdir(parents=True, exist_ok=args.resume)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume:
            checkpoint(config, spec)
        config_sha, pairs, todo = _load(root, spec)
        errors = []
        if todo:
            _execute(args, spec, config_sha, todo, pairs, errors)
        summary(spec, pairs, errors)
        if errors:
            raise SystemExit(f"Correct the errors in {root / 'errors'}, then resume with --resume")
        if not (root / "completed.json").exists():
            base.finalize(root, spec, pairs)
