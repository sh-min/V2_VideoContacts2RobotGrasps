"""Search after settling, require a native hand approach, then simulate a Q15 DOT lift."""

import argparse
import fcntl
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

from video_grasps.compare.full import checkpoint, read
from video_grasps.files import digest
from video_grasps.gpu_lift.__main__ import hardware

from . import ARMS, METHOD, cohort, study
from .report import report


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cohort",
        choices=("all", "pilot"),
        default="all",
        help="All source pairs, or Q15 misses below 8 cm plus matched successes",
    )
    p.add_argument(
        "--arms",
        choices=tuple(ARMS),
        nargs="+",
        default=["D"],
        help="A reference, B lift score, C wrist offsets, D both",
    )
    p.add_argument("--cases", nargs="+", help="Recording IDs, e.g. apple/0")
    p.add_argument("--fingers", type=int, choices=range(2, 6), nargs="+")
    p.add_argument("--output", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--verbose", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Validate manifests and print counts only")
    mode.add_argument("--status", action="store_true", help="Read checkpoints without launching a simulation")
    mode.add_argument("--resume", action="store_true", help="Validate checkpoints and retry incomplete pairs")
    args = p.parse_args(argv)
    if args.workers < 1 or len(args.arms) != len(set(args.arms)):
        p.error("Use a positive worker count and unique study arms")
    args.arms.sort()
    return args


def describe(spec, root):
    jobs = spec["jobs"]
    old = spec["baseline"].values()
    print(f"{spec['method']}  {root}")
    print(
        f"{len(jobs)}/{spec['total_available']} pairs x {','.join(spec['arms'])} = "
        f"{len(jobs) * len(spec['arms'])} runs  "
        + "  ".join(f"{n}F={sum(j['fingers'] == n for j in jobs)}" for n in range(2, 6))
    )
    print(
        "Archive "
        + "  ".join(
            f"{field}={sum(r[field] for r in old)}/{len(jobs)}"
            for field in ("archived_below_8", "archived_strict_8", "archived_hand_strict_8")
        )
    )


def _schedule(root, spec, sha, status=False):
    results, queue = {}, defaultdict(list)
    for j in spec["jobs"]:
        arms = []
        for arm in spec["arms"]:
            k = (arm, cohort.key(j))
            row = study.cached(root, j, arm, sha)
            if row is not None:
                results[k] = row
            elif status:
                if study.error_path(root, j, arm).exists():
                    results[k] = None
            else:
                arms.append(arm)
        if arms:
            queue[j["case"]].append((j, arms))
    return results, queue


def _run(root, args, spec):
    config = root / "config.json"
    if config.exists():
        if not args.resume:
            raise ValueError(f"{root} exists. Use --resume to continue")
        if read(config) != spec:
            raise ValueError("Changed code, inputs or settings. Use a separate --output")
    else:
        if any(p.name != ".lock" for p in root.iterdir()):
            raise ValueError(f"Expected a new output directory at {root}")
        checkpoint(config, spec)
    sha = digest(config)
    results, queue = _schedule(root, spec, sha)
    total = len(spec["jobs"]) * len(spec["arms"])
    print(f"Verified {len(results)}/{total}. Pending recordings {len(queue)}. Workers {args.workers}")
    start = perf_counter()
    if queue:
        with ProcessPoolExecutor(
            max_workers=min(args.workers, len(queue)), mp_context=get_context("spawn")
        ) as pool:
            futures = {
                pool.submit(
                    study.recording, root, tasks, sha, spec["source_config"], args.device, args.verbose
                ): name
                for name, tasks in queue.items()
            }
            try:
                for index, f in enumerate(as_completed(futures), 1):
                    rows = f.result()
                    results.update(rows)
                    for (arm, name), row in rows.items():
                        if row is None:
                            print(f"ERROR {root}/errors/{arm}/{name}.log")
                    errors = sum(r is None for r in results.values())
                    print(
                        f"[{len(results)}/{total}] {futures[f]}   errors={errors}   {perf_counter() - start:.1f}s"
                    )
                    if index == 1 or index % 10 == 0:
                        report(root, spec, results, save=True)
            except BaseException:
                for f in futures:
                    f.cancel()
                raise
    print(report(root, spec, results, save=True))
    if any(r is None for r in results.values()):
        raise SystemExit("Incomplete. See errors/ and use --resume")
    checkpoint(
        root / "completed.json",
        {"config": sha, "pairs": total, "comparison": digest(root / "comparison.csv")},
    )


def main(argv=None):
    args = arguments(argv)
    root = cohort.output(args)
    if args.status:
        config = root / "config.json"
        if not config.exists() or (spec := read(config)).get("method") != METHOD:
            raise SystemExit(f"No approach-dots experiment at {root}")
        describe(spec, root)
        results, _ = _schedule(root, spec, digest(config), status=True)
        print(report(root, spec, results, save=False))
        return
    spec = cohort.plan(args)
    describe(spec, root)
    if args.plan:
        return
    spec["hardware"] = hardware(args)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Already running in {root}") from None
        _run(root, args, spec)


if __name__ == "__main__":
    main()
