"""GPU seating comparison on the 86 archived zero-normal G failures."""

import argparse
import fcntl
import traceback
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic

import numpy as np

from experiments.online_force.study import ROOT, entry, key
from video_grasps.compare.full import checkpoint, read
from video_grasps.files import digest, save_npz

from . import ARMS
from .cohort import METHOD, plan, prepared
from .report import evaluate, summarize

OUTPUT = ROOT / "runs/dot_seating_G_zero86"


def restore(root, verify):
    cfg = read(root / "config.json")
    if cfg["method"] != METHOD or cfg["arms"] != list(ARMS):
        raise ValueError("Wrong DOT seating archive")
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
        done[key(job)] = row
    return cfg, done


def run_case(root, job, sha):
    from .gpu import rollout

    folder = Path(mkdtemp(prefix="trial_", dir=root))
    checksum = None
    try:
        case = prepared(job)
        batch = rollout(case)
        if not np.isclose(float(batch["weight_n"]), case.report["weight_n"], rtol=1e-8, atol=0):
            raise ValueError("Archived weight mismatch")
        result = evaluate(job, batch)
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
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    root = args.output.resolve()
    if args.status:
        if not (root / "config.json").is_file():
            print(f"No DOT seating run at {root}")
            return
        cfg, done = restore(root, False)
        summarize(root, cfg["jobs"], done)
        return
    cfg = plan(args)
    jobs = cfg["jobs"]
    print(f"Archived A μ=1.4 | strict 8 cm 554/1336 | no launch 185/1280 | {len(jobs)} zero-force failures")
    print(
        f"{sum(len(j['missing']) for j in jobs)} missing DOTs | {len(jobs)} x {len(ARMS)} GPU worlds | {', '.join(ARMS)} | {root}"
    )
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
            for i, job in enumerate(jobs, 1):
                if done.get(key(job), {}).get("status") == "ok":
                    continue
                t = monotonic()
                print(f"[{i}/{len(jobs)}] {job['case']} {job['fingers']}f", flush=True)
                row = run_case(root, job, sha)
                done[key(job)] = row
                if row["status"] == "ok":
                    print(
                        "Remaining zero DOTs | "
                        + " | ".join(f"{tag} {row[tag + '_zero_tips']}" for tag in ARMS)
                        + f" | {monotonic() - t:.1f}s"
                    )
                else:
                    print(row["error"], root / row["work"] / "error.log")
                if i == 1 or i % 10 == 0:
                    summarize(root, jobs, done, write=True)
        summarize(root, jobs, done, write=True)
        print(root / "comparison.md")
        if any(r["status"] == "error" for r in done.values()):
            raise SystemExit("Inspect comparison.csv and error.log, then use --resume")


if __name__ == "__main__":
    main()
