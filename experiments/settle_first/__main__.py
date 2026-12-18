"""Compare frozen G against DOT placement after 300 ms of isolated settling."""

import argparse
import fcntl
import traceback
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic

import numpy as np

from experiments.dot_seating.cohort import prepared
from experiments.online_force.study import ROOT, entry, key
from video_grasps.compare.full import checkpoint, read
from video_grasps.files import digest, save_npz

from . import ARMS
from .cohort import METHOD, plan
from .report import evaluate, summarize

OUTPUT = ROOT / "runs/settle_first_G_zero86"
FULL = ROOT / "runs/settle_first_G_all"


def restore(root, verify):
    cfg = read(root / "config.json")
    if cfg["method"] != METHOD or cfg["arms"] != list(ARMS):
        raise ValueError("Wrong settle-first archive")
    sha = digest(root / "config.json")
    done = {}
    for job in cfg["jobs"]:
        path = entry(root, job)
        if not path.is_file():
            continue
        rec = read(path)
        if rec["config"] != sha or key(rec) != key(job):
            raise ValueError(f"Mismatched checkpoint {path}")
        row = rec["result"]
        if verify and row["status"] == "ok" and rec["trace_sha"] != digest(root / row["work"] / "batch.npz"):
            raise ValueError(f"Modified trajectory for {key(job)}")
        if (
            verify
            and row["status"] == "ok"
            and rec["placement_sha"] != digest(root / row["work"] / "placement.json")
        ):
            raise ValueError(f"Modified placement for {key(job)}")
        done[key(job)] = row
    return cfg, done


def resume_prefixes(root, jobs, done):
    """Reuse verified free motion even after a pause between hands of the same recording."""
    pending = {j["case"] for j in jobs if done.get(key(j), {}).get("status") != "ok"}
    cache = {}
    for (name, _), row in done.items():
        if name in pending and row["status"] == "ok":
            with np.load(root / row["work"] / "batch.npz", allow_pickle=False) as archive:
                k = (name, row["physical_sha"], archive["original_pose"].tobytes())
                cache[k] = archive["free_state"], archive["free_warmstart"]
    return cache


def run_case(root, job, sha, cache):
    from .placement import run

    folder = Path(mkdtemp(prefix="trial_", dir=root))
    checksum = None
    placement_sha = None
    try:
        case = prepared(job)
        batch, info = run(case, cache)
        result = evaluate(job, batch, info)
        result["physical_sha"] = case.fingerprint
        checkpoint(folder / "placement.json", info)
        placement_sha = digest(folder / "placement.json")
        save_npz(folder / "batch.npz", batch)
        checksum = digest(folder / "batch.npz")
    except Exception as exc:  # noqa: BLE001 - retain case-specific logs for resume
        (folder / "error.log").write_text(traceback.format_exc())
        result = {"status": "error", "error": f"{type(exc).__name__} {exc}"}
    result["work"] = folder.name
    path = entry(root, job)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint(
        path,
        {
            "case": job["case"],
            "fingers": job["fingers"],
            "config": sha,
            "result": result,
            "trace_sha": checksum,
            "placement_sha": placement_sha,
        },
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("plan", "status", "resume"):
        mode.add_argument("--" + flag, action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--all", action="store_true", help="All 1280 valid archived A trials")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    root = (args.output or (FULL if args.all else OUTPUT)).resolve()
    if args.status:
        if not (root / "config.json").is_file():
            print(f"No settle-first run at {root}")
            return
        cfg, done = restore(root, False)
        if cfg["all"] != args.all:
            raise ValueError("Wrong cohort for status")
        summarize(root, cfg["jobs"], done)
        return
    cfg = plan(args)
    jobs = cfg["jobs"]
    print(
        f"Original A strict 8 cm 554/1336 | {len(jobs)} paired cases | {len({j['case'] for j in jobs})} recordings"
    )
    print(f"A original | P settle first | Q settle first + recompute QP | μ=1.4 | {root}")
    if args.plan:
        return
    if not args.resume:
        root.mkdir(parents=True, exist_ok=False)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume:
            checkpoint(root / "config.json", cfg)
        saved, done = restore(root, True)
        if saved != cfg:
            raise ValueError("Inputs, environment or code changed. Use a new --output directory.")
        sha = digest(root / "config.json")
        import warp as wp

        with wp.ScopedDevice(args.device):
            cache = resume_prefixes(root, jobs, done)
            for i, job in enumerate(jobs, 1):
                if done.get(key(job), {}).get("status") == "ok":
                    continue
                t = monotonic()
                print(f"[{i}/{len(jobs)}] {job['case']} {job['fingers']}f", flush=True)
                row = run_case(root, job, sha, cache)
                done[key(job)] = row
                if row["status"] == "ok":
                    print(
                        f"Table clear {row['table_clear']} | hand {row['hand_ok']} | lift "
                        + " / ".join(f"{tag} {int(row[tag + '_started'])}" for tag in ARMS)
                        + f" | {monotonic() - t:.1f}s"
                    )
                else:
                    print(row["error"], root / row["work"] / "error.log")
                if i == 1 or i % (50 if args.all else 10) == 0:
                    summarize(root, jobs, done, write=True)
        summarize(root, jobs, done, write=True)
        print(root / "comparison.md")
        if any(r["status"] == "error" for r in done.values()):
            raise SystemExit("Inspect comparison.csv and error.log, then use --resume")


if __name__ == "__main__":
    main()
