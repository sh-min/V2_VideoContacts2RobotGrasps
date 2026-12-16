"""Monitor hull_abcd and optionally prepare D meshes ahead of its recording workers."""

import argparse
import fcntl
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path

from video_grasps.hull_abcd import solids

ROOT = Path(__file__).resolve().parent


def progress(root, cfg):
    counts = Counter()
    complete = total = 0
    latest = 0
    for job in cfg["jobs"]:
        case = job["item"]["case"]
        expected = len(job["hands"]) * len(cfg["methods"])
        total += expected
        saved = 0
        for arm in cfg["methods"]:
            for n in job["hands"]:
                path = root / arm / case / f"{n}f" / "result.json"
                if path.is_file():
                    counts[arm] += 1
                    saved += 1
                    latest = max(latest, path.stat().st_mtime)
        if saved == expected:
            complete += expected
    stamp = datetime.fromtimestamp(latest).strftime("%F %T") if latest else "-"
    detail = "  ".join(f"{arm} {counts[arm]}" for arm in cfg["methods"])
    print(
        f"Completed groups (sets) {complete}/{total}  Saved {sum(counts.values())}/{total}"
    )
    print(f"{detail}  Last save {stamp}")
    if (root / "completed.json").is_file():
        print(f"Complete: {root / 'report.md'}")
    elif (root / "run_error.log").exists():
        print(f"Check error history: {root / 'run_error.log'}")


def mesh(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        return (
            np.ascontiguousarray(data["object_vertices"], np.float64),
            np.ascontiguousarray(data["object_faces"], np.int32),
        )


def archive(path, cache, options):
    return solids.archive(*mesh(path), cache, options)


def state(path):
    if path.is_file() or solids.filtered(path).is_file():
        return "ready"
    # The experiment retains .lock files after releasing its exclusive flock.
    try:
        with path.with_suffix(".lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except FileNotFoundError:
        pass
    except BlockingIOError:
        return "busy"
    return "missing"


def plan(cfg):
    cache = Path(cfg["cache"])
    options = cfg["decomposition"]["fine"]
    objects = {}
    for job in cfg["jobs"]:
        item = job["item"]
        folder = Path(cfg["batch"]) / item["source"]
        objects.setdefault(item["object"], folder / folder.parent.name / "geometry.npz")
    # One representative per object. The experiment handles any other variants.
    tasks = {}
    for name, path in objects.items():
        target = archive(path, cache, options)
        tasks.setdefault(target, (name, path, target, options))
    pending, busy = [], []
    for target, task in tasks.items():
        status = state(target)
        if status == "busy":
            busy.append(task[0])
        elif status == "missing":
            pending.append(task)
    ready = len(tasks) - len(pending) - len(busy)
    print(
        f"D meshes {ready}/{len(tasks)} ready  {len(pending)} pending  "
        f"{len(busy)} busy ({', '.join(busy) or '-'})",
        flush=True,
    )
    # Stay as far as possible from the foreground queue.
    return pending[::-1]


def validate(cfg):
    code = cfg["code"]
    if "hull_abcd/solids.py" not in code:
        revision = json.loads((ROOT / "benchmarks/hull_abcd/solid_v1.json").read_text())
        if any(code.get(k) != v for k, v in revision["before"].items()):
            raise SystemExit("Unrecognized hull comparison version")
        code = {**code, **revision["after"]}
    for module in ("compare/decomposition.py", "hull_abcd/solids.py"):
        digest = hashlib.sha256(
            (ROOT / "video_grasps" / module).read_bytes()
        ).hexdigest()
        if digest != code[module]:
            raise SystemExit(f"Changed decomposition code: {module}")
    expected = ROOT / ".cache/hull_abcd" / version("coacd")
    if Path(cfg["cache"]).resolve() != expected.resolve():
        raise SystemExit("Cache location differs from this checkout")
    for package, saved in cfg["packages"].items():
        if version(package) != saved:
            raise SystemExit(f"Package changed since run started: {package}")


def prepare(task):
    name, path, target, options = task
    if state(target) != "missing":
        return f"skip {name}"
    print(f"preparing {name}", flush=True)
    parts, output, fragments = solids.decompose(*mesh(path), target.parent, options)
    if output != (solids.filtered(target) if fragments else target):
        raise ValueError(f"Unexpected cache key for {name}")
    return f"ready {name} ({len(parts)} parts)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/hull_abcd_all1624")
    parser.add_argument(
        "--prefetch",
        type=int,
        metavar="WORKERS",
        help="Populate missing D cache entries. Default is read-only status.",
    )
    args = parser.parse_args()
    if args.prefetch is not None and args.prefetch < 1:
        parser.error("--prefetch needs a positive worker count")
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ["CGR_MODEL_DIR"] = str(ROOT / "models")
    cfg = json.loads((args.run / "config.json").read_text())
    if cfg["methods"].get("D", [None])[-1] != "fine":
        parser.error("This run has no D fine decomposition")
    progress(args.run, cfg)
    tasks = plan(cfg)
    if args.prefetch and tasks:
        validate(cfg)
        with ProcessPoolExecutor(
            args.prefetch, mp_context=get_context("spawn")
        ) as pool:
            futures = [pool.submit(prepare, task) for task in tasks]
            try:
                for i, result in enumerate(as_completed(futures), 1):
                    print(f"[{i}/{len(tasks)}] {result.result()}", flush=True)
            finally:
                for future in futures:
                    future.cancel()


if __name__ == "__main__":
    main()
