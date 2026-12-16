"""Compare A/B/C/D on the 207 blocked cases or all 1,624 hand-recording pairs."""

import argparse
import csv
import fcntl
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path

from ..compare.full import BATCH, checkpoint, read
from ..compare.prepare import ROOT
from ..dot_stage1 import __main__ as stage1
from ..files import digest
from . import ARMS
from .report import publish
from .worker import group

FOCUS = ROOT / "benchmarks/hull_abcd/force_207.csv"
FOCUS_HASH = "3c46892155ffcc02a2fb61b17d4868f4809733b976927405135f5f093af90d4c"
SOLID_REVISION = FOCUS.with_name("solid_v1.json")
CONTINUATION = "solid_resume.json"


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope", choices=["focus", "all"], default="focus")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument(
        "--cases", nargs="+", help="Restrict the selected scope to object/episode keys"
    )
    p.add_argument("--fingers", type=int, choices=range(2, 6), nargs="+")
    p.add_argument("--batch", type=Path, default=BATCH)
    p.add_argument("--reference", type=Path, default=ROOT / "runs/attention_full")
    p.add_argument("--fine-threshold", type=float, default=0.01)
    p.add_argument("--fine-parts", type=int, default=128)
    p.add_argument("--fine-preprocess", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--plan",
        action="store_true",
        help="Check the roster and settings without generating DOTs",
    )
    return p.parse_args(argv)


def roster(jobs, args):
    if digest(FOCUS) != FOCUS_HASH:
        raise ValueError("Changed force-direction cohort")
    with FOCUS.open(encoding="utf-8-sig") as f:
        focus = {(r["case"], int(r["fingers"])) for r in csv.DictReader(f)}
    available = {(j["item"]["case"], n) for j in jobs for n in j["hands"]}
    if (
        len(available) != 1624
        or not focus <= available
        or Counter(n for _, n in focus) != {3: 53, 4: 75, 5: 79}
    ):
        raise ValueError("Unmatched Stage 1 cohort")
    chosen = focus if args.scope == "focus" else available
    requested = set(args.cases or (case for case, n in chosen))
    if requested - {case for case, n in chosen}:
        raise ValueError(
            "Recording outside this scope. Use --scope all for arbitrary recordings."
        )
    out = []
    for j in jobs:
        case = j["item"]["case"]
        hands = [
            n
            for n in j["hands"]
            if (case, n) in chosen and (not args.fingers or n in args.fingers)
        ]
        if case in requested and hands:
            out.append({"item": j["item"], "hands": hands})
    if not out or (args.cases and requested != {j["item"]["case"] for j in out}):
        raise ValueError("No matching hands for one or more requested recordings")
    return out


def plan(args):
    if len(set(args.arms)) != len(args.arms) or args.workers < 1:
        raise ValueError("Use distinct arms and positive workers")
    if not (
        0 < args.fine_threshold < 0.05
        and args.fine_parts > 32
        and args.fine_preprocess >= 50
    ):
        raise ValueError(
            "D needs 0 < threshold < .05, >32 parts and preprocess resolution >=50"
        )
    base = stage1.arguments([])
    base.reference, base.batch = args.reference, args.batch
    recordings = read(args.reference / "config.json")["recordings"]
    jobs = roster(
        [{"item": item, "hands": list(range(2, 6))} for item in recordings], args
    )
    base.cases = [j["item"]["case"] for j in jobs]
    cfg = stage1.plan(base)
    if [j["item"] for j in cfg["jobs"]] != [j["item"] for j in jobs]:
        raise ValueError("Changed recording list")
    for field in ("radius_m", "passes", "failed_only"):
        del cfg[field]
    cfg["packages"]["coacd"] = version("coacd")
    for p in Path(__file__).parent.glob("*.py"):
        cfg["code"][f"hull_abcd/{p.name}"] = digest(p)
    cfg.update(
        jobs=jobs,
        scope=args.scope,
        focus_sha256=FOCUS_HASH,
        methods={a: list(ARMS[a]) for a in ARMS if a in args.arms},
        cache=str((ROOT / ".cache/hull_abcd" / cfg["packages"]["coacd"]).resolve()),
        decomposition={
            "standard": {"threshold": 0.05, "max_convex_hull": 32, "seed": 0},
            "fine": {
                "threshold": args.fine_threshold,
                "max_convex_hull": args.fine_parts,
                "seed": 0,
                "preprocess_resolution": args.fine_preprocess,
                "resolution": 4000,
            },
        },
        settling=False,
        refine=False,
        selector="KP",
    )
    return cfg


def resume_revision(root, cfg):
    """Accept only the pinned pre-fragment runner and keep its checkpoints intact."""
    path = root / "config.json"
    error = "Resume requires the same input, code, scope and settings"
    if not path.is_file():
        raise SystemExit(error)
    saved = read(path)
    if saved == cfg:
        return None
    revision = read(SOLID_REVISION)
    # Test both ends of the transition. Any unrelated code or setting change
    # must still fail, even on the first resume before the sidecar exists.
    before = cfg["code"].copy()
    for module, expected in revision["after"].items():
        if before.pop(module, None) != expected:
            raise SystemExit(error)
    before.update(revision["before"])
    if saved != dict(cfg, code=before):
        raise SystemExit(error)
    note = dict(original_config_sha256=digest(path), **revision)
    sidecar = root / CONTINUATION
    if sidecar.exists() and read(sidecar) != note:
        raise SystemExit("Changed solid resume manifest")
    return note


def evaluate(root, cfg, workers, revision=None):
    shared = {k: v for k, v in cfg.items() if k != "jobs"}
    shared["config_sha256"] = digest(root / "config.json")
    if revision is not None:
        shared["solid_resume_sha256"] = digest(root / CONTINUATION)
    planned = sum(len(j["hands"]) for j in cfg["jobs"]) * len(cfg["methods"])
    rows = []
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as pool:
        tasks = {
            pool.submit(group, root, shared, j): j["item"]["case"] for j in cfg["jobs"]
        }
        try:
            for task in as_completed(tasks):
                case = tasks[task]
                try:
                    rows.extend(task.result())
                except Exception as exc:
                    raise RuntimeError(
                        f"Recording {case} failed. See {root}/run_error.log"
                    ) from exc
                print(f"[{len(rows)}/{planned}] {case}", flush=True)
        finally:
            for task in tasks:
                task.cancel()
    publish(root, cfg, rows)
    print(root / "report.md", flush=True)


def main():
    args = arguments()
    cfg = plan(args)
    name = "focus207" if args.scope == "focus" else "all1624"
    root = (args.output or ROOT / "runs" / f"hull_abcd_{name}").resolve()
    if not args.output and (args.cases or args.fingers or set(args.arms) != set(ARMS)):
        raise SystemExit("Specify a new --output for a subset")
    if any(
        root.is_relative_to(Path(cfg[k]).resolve())
        for k in ("batch", "baseline", "reference", "cache")
    ):
        raise SystemExit("Output must be outside the input and cache directories")
    counts = Counter(n for j in cfg["jobs"] for n in j["hands"])
    total = sum(counts.values())
    print(root)
    print(
        f"{len(cfg['jobs'])} recordings, {total} per arm {dict(sorted(counts.items()))}, "
        f"{'+'.join(cfg['methods'])} = {total * len(cfg['methods'])} sets, no settling/refinement/lift",
        flush=True,
    )
    path = root / "config.json"
    revision = resume_revision(root, cfg) if args.resume else None
    if revision is not None:
        print(
            "Compatible resume: retain solid CoACD parts and log fragments with <4 vertices.",
            flush=True,
        )
    if args.resume and (root / "completed.json").is_file():
        done = read(root / "completed.json")
        roster_paths = {
            f"{arm}/{j['item']['case']}/{n}f"
            for arm in cfg["methods"]
            for j in cfg["jobs"]
            for n in j["hands"]
        }
        if (
            done["config"] != digest(path)
            or done["results"].keys() != roster_paths
            or any(
                digest(root / rel / "result.json") != expected
                for rel, expected in done["results"].items()
            )
        ):
            raise SystemExit("Completed result manifest changed")
    if args.plan:
        return
    if not args.resume:
        if root.exists():
            raise SystemExit("Use --resume or choose a new --output")
        root.mkdir(parents=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume:
            checkpoint(path, cfg)
        elif revision is not None:
            if resume_revision(root, cfg) != revision:
                raise SystemExit("Changed resume configuration")
            if not (root / CONTINUATION).exists():
                checkpoint(root / CONTINUATION, revision)
        try:
            evaluate(root, cfg, args.workers, revision)
        except Exception:
            with (root / "run_error.log").open("a", encoding="utf-8") as log:
                traceback.print_exc(file=log)
            raise


if __name__ == "__main__":
    main()
