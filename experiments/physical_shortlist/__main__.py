"""Paired 24-candidate shortlist experiment on previously failed D cases."""

import argparse
import fcntl
import hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

from experiments.approach_dots.__main__ import _schedule
from experiments.reachable_dots.study import SOURCE
from video_grasps.compare.full import checkpoint, read
from video_grasps.files import digest
from video_grasps.gpu_lift.__main__ import hardware

from . import ARMS, METHOD, RUNS, cohort, worker
from .report import report


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cohort",
        choices=("under8", "failed"),
        default="under8",
        help="D started but below 8 cm, or all D failures including rejected placements",
    )
    p.add_argument(
        "--arms",
        choices=tuple(ARMS),
        nargs="+",
        default=list(ARMS),
        help="E nominal Pareto, F perturbed-center Pareto",
    )
    p.add_argument("--cases", nargs="+")
    p.add_argument("--fingers", nargs="+", type=int, choices=range(2, 6))
    p.add_argument("--output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--verbose", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Verify the archived D cohort without simulations")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)
    if args.workers < 1 or len(args.arms) != len(set(args.arms)):
        p.error("Use positive workers and distinct conditions")
    args.arms.sort()
    suffix = ""
    if args.cases or args.fingers:
        subset = sorted(args.cases or ()), sorted(args.fingers or ())
        suffix = "_" + hashlib.sha256(repr(subset).encode()).hexdigest()[:10]
    default = RUNS / f"physical_shortlist_{args.cohort}_{''.join(args.arms)}{suffix}"
    args.output = (args.output or default).resolve()
    for source in (SOURCE, cohort.PILOT):
        if source.is_relative_to(args.output) or args.output.is_relative_to(source):
            p.error("Choose a separate output outside the pilot and source runs")
    return args


def _describe(spec, root):
    n = len(spec["jobs"])
    counts = Counter(j["fingers"] for j in spec["jobs"])
    print(
        f"{root}\nD {spec['cohort']}  {n}/{spec['cohort_available']} cases from {spec['pilot_pairs']} pairs"
    )
    print("  ".join(f"{k}F={counts[k]}" for k in range(2, 6)))
    print(f"{n} x {','.join(spec['arms'])} = {n * len(spec['arms'])} runs")


def _run(root, args, spec):
    path = root / "config.json"
    if path.exists():
        if not args.resume or read(path) != spec:
            raise ValueError("Use --resume with matching settings and inputs or choose another --output")
    else:
        if any(p.name != ".lock" for p in root.iterdir()):
            raise ValueError("Choose an empty --output")
        checkpoint(path, spec)
    sha = digest(path)
    results, tasks = _schedule(root, spec, sha)
    total = len(spec["jobs"]) * len(spec["arms"])
    print(f"Verified {len(results)}/{total} runs. Workers {args.workers}")
    start = perf_counter()
    if tasks:
        with ProcessPoolExecutor(
            max_workers=min(args.workers, len(tasks)), mp_context=get_context("spawn")
        ) as pool:
            futures = {
                pool.submit(
                    worker.recording, root, items, sha, spec["source_config"], args.device, args.verbose
                ): case
                for case, items in tasks.items()
            }
            try:
                for index, future in enumerate(as_completed(futures), 1):
                    entries = future.result()
                    results.update(entries)
                    for (arm, name), row in entries.items():
                        if row is None:
                            print(f"ERROR {root}/errors/{arm}/{name}.log")
                    errors = sum(r is None for r in results.values())
                    print(
                        f"[{len(results)}/{total}] {futures[future]}   errors={errors}   {perf_counter() - start:.1f}s"
                    )
                    if index == 1 or index % 5 == 0:
                        report(root, spec, results, save=True)
            except BaseException:
                for f in futures:
                    f.cancel()
                raise
    print(report(root, spec, results, save=True))
    if len(results) != total or any(r is None for r in results.values()):
        raise SystemExit("Incomplete. Check errors/ and use --resume")
    checkpoint(
        root / "completed.json",
        {"config": sha, "pairs": total, "comparison": digest(root / "comparison.csv")},
    )


def main(argv=None):
    args = arguments(argv)
    root = args.output
    if args.status:
        path = root / "config.json"
        if not path.exists() or (spec := read(path)).get("method") != METHOD:
            raise SystemExit(f"No physical-shortlist study at {root}")
        _describe(spec, root)
        results, _ = _schedule(root, spec, digest(path), status=True)
        print(report(root, spec, results, save=False))
        return
    spec = cohort.plan(args)
    spec["arms"] = {arm: ARMS[arm] for arm in args.arms}
    _describe(spec, root)
    if args.plan:
        return
    spec["hardware"] = hardware(args)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Already running at {root}") from None
        _run(root, args, spec)


if __name__ == "__main__":
    main()
