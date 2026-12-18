"""Replay E failures with a 2 x 2 change to the planner's normal cap and friction."""

import argparse
import fcntl
import hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

from experiments.approach_dots.cohort import key
from experiments.physical_shortlist.cohort import PILOT
from experiments.reachable_dots.study import SOURCE as RAW
from video_grasps.compare.full import checkpoint, read
from video_grasps.files import digest
from video_grasps.gpu_lift.__main__ import hardware

from . import METHOD, OUTPUT, PLANS, SOURCE, inputs, study
from .report import report


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", nargs="+", help="Optional recording subset, e.g. book/1")
    p.add_argument("--fingers", type=int, choices=range(2, 6), nargs="+")
    p.add_argument("--output", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Check inputs only")
    mode.add_argument("--status", action="store_true", help="View saved results without running trials")
    mode.add_argument("--resume", action="store_true", help="Reuse complete pairs and retry missing pairs")
    args = p.parse_args(argv)
    if args.workers < 1:
        p.error("Expected positive workers")
    default = OUTPUT
    if args.cases or args.fingers:
        subset = (sorted(args.cases or []), sorted(args.fingers or []))
        default = OUTPUT.with_name(OUTPUT.name + "_" + hashlib.sha256(repr(subset).encode()).hexdigest()[:10])
    args.output = (args.output or default).resolve()
    for src in (SOURCE, PILOT, RAW):
        if args.output.is_relative_to(src) or src.is_relative_to(args.output):
            p.error("Use a separate output path")
    return args


def _describe(root, spec):
    count = Counter(j["fingers"] for j in spec["jobs"])
    n = len(spec["jobs"])
    print(root)
    print(
        f"E below 8 cm {n}/{spec['available']} from {spec['e_total']} cases x {len(PLANS)} = {n * len(PLANS)} runs"
    )
    print("  ".join(f"{h}F={count[h]}" for h in range(2, 6)))
    for tag, settings in PLANS.items():
        print(f"  {tag:5s}  max_normal={settings.max_normal_n}N  planning_mu={settings.friction}")


def _collect(root, spec, sha, status=False):
    results, queue = {}, []
    for j in spec["jobs"]:
        rows = study.cached(root, j, sha)
        if rows is not None or (status and study.error_path(root, j).exists()):
            results[key(j)] = rows
        else:
            queue.append(j)
    return results, queue


def _run(root, spec, args):
    config = root / "config.json"
    if config.exists():
        if not args.resume or read(config) != spec:
            raise ValueError("Use --resume with the same settings and inputs, or specify a new --output")
    else:
        if any(p.name != ".lock" for p in root.iterdir()):
            raise ValueError("Expected an empty output directory")
        checkpoint(config, spec)
    sha = digest(config)
    results, queue = _collect(root, spec, sha)
    n = len(spec["jobs"])
    start = perf_counter()
    print(f"Verified {len(results)}/{n} cases. Workers {args.workers}")
    if queue:
        with ProcessPoolExecutor(
            max_workers=min(args.workers, len(queue)), mp_context=get_context("spawn")
        ) as pool:
            futures = {pool.submit(study.process, root, j, sha, args.device): j for j in queue}
            try:
                for i, future in enumerate(as_completed(futures), 1):
                    j = futures[future]
                    rows = future.result()
                    results[key(j)] = rows
                    if rows is None:
                        print(f"ERROR {study.error_path(root, j)}")
                    errors = sum(v is None for v in results.values())
                    print(f"[{len(results)}/{n}] {key(j)}  errors={errors}  {perf_counter() - start:.1f}s")
                    if i == 1 or i % 5 == 0:
                        report(root, spec, results, save=True)
            except BaseException:
                for f in futures:
                    f.cancel()
                raise
    print(report(root, spec, results, save=True))
    if len(results) != n or any(v is None for v in results.values()):
        raise SystemExit("Incomplete. Inspect errors/ and use --resume")
    checkpoint(
        root / "completed.json",
        {"config": sha, "cases": n, "pairs": n * len(PLANS), "comparison": digest(root / "comparison.csv")},
    )


def main(argv=None):
    args = arguments(argv)
    root = args.output
    if args.status:
        config = root / "config.json"
        if not config.exists() or (spec := read(config)).get("method") != METHOD:
            raise SystemExit(f"No QP limits study at {root}")
        _describe(root, spec)
        results, _ = _collect(root, spec, digest(config), status=True)
        print(report(root, spec, results, save=False))
        return
    spec = inputs.plan(args)
    _describe(root, spec)
    if args.plan:
        return
    spec["hardware"] = hardware(args)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Already running at {root}") from None
        _run(root, spec, args)


if __name__ == "__main__":
    main()
