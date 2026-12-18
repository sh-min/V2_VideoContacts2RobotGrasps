"""GPU hierarchical DOT force allocation on the 195 archived Q launches that peaked below 1 cm."""

import argparse
import fcntl
import traceback
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic

import numpy as np

from experiments.online_force.study import ROOT, entry, key
from experiments.rotation_control.cohort import inputs
from video_grasps.compare.full import checkpoint, read
from video_grasps.files import digest, save_npz

from . import ARMS
from .cohort import METHOD, plan
from .report import evaluate, summarize

OUTPUT = ROOT / "runs/priority_lift_Q_under1cm"


def restore(root, verify):
    cfg = read(root / "config.json")
    if cfg["method"] != METHOD or cfg["arms"] != list(ARMS):
        raise ValueError("Wrong priority lift archive")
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
        case, initial, state, lever = inputs(job)
        batch = rollout(case, initial, state, lever)
        batch.update(
            free_state=state[0],
            free_warmstart=state[1],
            point_object=case.targets["point_object"],
            normal_object=case.targets["normal_object"],
            settled_pose=case.pose,
        )
        if not np.isclose(float(batch["weight_n"]), case.report["weight_n"], rtol=1e-8, atol=0):
            raise ValueError("Archived weight mismatch")
        result = evaluate(batch)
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
            print(f"No priority lift run at {root}")
            return
        cfg, done = restore(root, False)
        summarize(root, cfg["jobs"], done)
        return
    cfg = plan(args)
    jobs = cfg["jobs"]
    print(f"Q strict 8 cm 664/1336 | 1239/1280 launches | {len(jobs)} cases below 1 cm")
    print(f"{len(jobs)} x 7 GPU worlds | Q R S and H1 through H4 | {root}")
    if args.plan:
        return
    if not args.resume:
        root.mkdir(parents=True, exist_ok=False)
    if args.resume and not (root / "config.json").is_file():
        raise SystemExit("No saved run to resume. Start with bash run_gpu.sh priority-lift")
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
                    outcome = (
                        " | ".join(f"{tag} {row[tag + '_peak_cm']:.2f} cm" for tag in ARMS)
                        if row["Q_started"]
                        else "shared no-start"
                    )
                    print(f"{outcome} | {monotonic() - t:.2f}s")
                else:
                    print(row["error"], root / row["work"] / "error.log")
                if i == 1 or i % 10 == 0 or row["status"] == "error":
                    summarize(root, jobs, done, write=True)
        summarize(root, jobs, done, write=True)
        print(root / "comparison.md")
        if any(r["status"] == "error" for r in done.values()):
            raise SystemExit("Inspect comparison.csv and error.log, then use --resume")


if __name__ == "__main__":
    main()
