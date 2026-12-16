"""Compare initial D contacts and bounded position refinement on identical inputs."""

import argparse
import fcntl
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

from ..compare.full import BATCH, checkpoint, read
from ..compare.prepare import ROOT
from ..files import digest
from ..hull_abcd import __main__ as hull
from . import collision, report, worker


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope", choices=["all", "focus"], default="all")
    p.add_argument("--cases", nargs="+")
    p.add_argument("--fingers", nargs="+", type=int, choices=range(2, 6))
    p.add_argument("--batch", type=Path, default=BATCH)
    p.add_argument("--reference", type=Path, default=ROOT / "runs/attention_full")
    p.add_argument("--output", type=Path)
    p.add_argument("--radius-mm", type=float, default=10.0)
    p.add_argument("--passes", type=int, default=2)
    p.add_argument("--beam-width", type=int, default=3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--plan", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--status", action="store_true")
    args = p.parse_args(argv)
    if (
        not math.isfinite(args.radius_mm)
        or min(args.radius_mm, args.workers, args.passes, args.beam_width) <= 0
    ):
        p.error("Radius, workers, beam width and passes must be positive")
    if (args.cases or args.fingers) and not args.output:
        p.error("Choose a separate --output for a subset")
    return args


def plan(args):
    base = hull.arguments(["--scope", args.scope, "--arms", "D"])
    base.cases, base.fingers = args.cases, args.fingers
    base.reference, base.batch = args.reference, args.batch
    cfg = hull.plan(base)
    for module in Path(__file__).parent.glob("*.py"):
        cfg["code"][f"contact_position/{module.name}"] = digest(module)
    cfg["code"]["files.py"] = digest(ROOT / "video_grasps/files.py")
    imports = {}
    for job in cfg["jobs"]:
        path = collision.input_archive(cfg, job)
        job["mesh_key"] = path.name
        if path.name not in imports:
            imports[path.name] = collision.source(path)
    cfg.update(
        imports=imports,
        refine=True,
        radius_m=args.radius_mm / 1000,
        passes=args.passes,
        beam_width=args.beam_width,
        conditions=["before", "after"],
        mode="contact_position",
    )
    return cfg


def pending(root, cfg):
    rows, jobs = [], []
    config_hash = digest(root / "config.json")
    for job in cfg["jobs"]:
        kept, hands = worker.cached(root, job, config_hash)
        rows.extend(kept)
        if hands:
            jobs.append(dict(job, hands=hands))
    if (root / "completed.json").exists():
        done = read(root / "completed.json")
        manifest = {
            f"{r['case']}/{r['fingers']}f": digest(
                worker.folder(root, r["case"], r["fingers"]) / "result.json"
            )
            for r in rows
        }
        if jobs or done != {"config": config_hash, "pairs": manifest}:
            raise ValueError("Changed completed contact position run")
    return rows, jobs


def evaluate(root, cfg, workers):
    rows, jobs = pending(root, cfg)
    total = sum(len(j["hands"]) for j in cfg["jobs"])
    shared = {k: v for k, v in cfg.items() if k not in ("jobs", "imports")}
    shared["config_sha256"] = digest(root / "config.json")
    errors = []
    print(
        f"Verified {len(rows)}/{total} pairs, {len(jobs)} recordings pending",
        flush=True,
    )
    if jobs:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            futures = {}
            for j in jobs:
                key = j["mesh_key"]
                params = dict(shared, imports={key: cfg["imports"][key]})
                futures[pool.submit(worker.group, root, params, j)] = j
            try:
                for task in as_completed(futures):
                    j = futures[task]
                    case = j["item"]["case"]
                    try:
                        good, bad = task.result()
                    except Exception as exc:  # noqa: BLE001 - account for every submitted job
                        good = []
                        bad = [
                            worker.failure(case, n, "worker", exc) for n in j["hands"]
                        ]
                    rows.extend(good)
                    errors.extend(bad)
                    if bad:
                        checkpoint(root / "last_error.json", bad)
                        print(f"{case} {bad[0]['stage']} {bad[0]['error']}", flush=True)
                    print(
                        f"[{len(rows) + len(errors)}/{total}] {case} · saved {len(rows)} · errors {len(errors)}",
                        flush=True,
                    )
            finally:
                for task in futures:
                    task.cancel()
    report.publish(root, cfg, rows, errors)
    print(root / "report.md", flush=True)
    if errors:
        raise SystemExit(f"{len(errors)} unresolved pairs. See {root / 'errors.csv'}")


def status(root):
    cfg = read(root / "config.json")
    rows = []
    for j in cfg["jobs"]:
        for n in j["hands"]:
            p = worker.folder(root, j["item"]["case"], n) / "result.json"
            if p.is_file():
                rows.append(read(p)["row"])
    total = sum(len(j["hands"]) for j in cfg["jobs"])
    print(f"Saved pairs {len(rows)}/{total} · pending or error {total - len(rows)}")
    for label in ("before", "after"):
        print(
            label,
            "balanced",
            report.rate(sum(bool(r.get(label + "_balanced")) for r in rows), len(rows)),
        )
    if (root / "completed.json").exists():
        print("Complete", root / "report.md")
    elif (root / "last_error.json").exists():
        print("Last recorded error", read(root / "last_error.json")[0]["error"])


def main():
    args = arguments()
    root = (args.output or ROOT / "runs" / f"contact_position_{args.scope}").resolve()
    if args.status:
        status(root)
        return
    cfg = plan(args)
    if any(
        root.is_relative_to(Path(cfg[k]).resolve())
        for k in ("baseline", "reference", "batch", "cache")
    ):
        raise SystemExit("Choose an output outside the input directories")
    path = root / "config.json"
    n = sum(len(j["hands"]) for j in cfg["jobs"])
    ready = sum(bool(v) for v in cfg["imports"].values())
    print(root, flush=True)
    print(
        f"{len(cfg['jobs'])} recordings · {n} pairs ({2 * n} assessments) · D archives {ready}/{len(cfg['imports'])} · radius {args.radius_mm:g} mm · {args.passes} passes · beam {args.beam_width}",
        flush=True,
    )
    if args.resume and (not path.is_file() or read(path) != cfg):
        raise SystemExit(
            "Resume requires the same code, source data, cache and parameters"
        )
    if args.plan:
        if args.resume:
            rows, _ = pending(root, cfg)
            print(f"Verified {len(rows)}/{n} saved pairs")
        return
    if not args.resume:
        if root.exists():
            raise SystemExit("Use --resume or choose a new --output")
        root.mkdir(parents=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume:
            checkpoint(path, cfg)
        evaluate(root, cfg, args.workers)


if __name__ == "__main__":
    main()
