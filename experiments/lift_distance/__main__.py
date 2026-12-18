"""Compare archived Q10 against paired GPU lifts of 10, 15 and 20 cm."""

import argparse
import fcntl
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic

from experiments.online_force.study import ROOT, entry, key
from video_grasps.compare.full import checkpoint, read
from video_grasps.files import digest, save_npz

from . import ARMS, METHOD
from .cohort import inputs, plan
from .report import evaluate, summarize

OUTPUT = ROOT / "runs/lift_distance_Q"


def restore(root, verify=False):
    path = root / "config.json"
    cfg, sha = read(path), digest(path)
    if cfg["method"] != METHOD or cfg["arms"] != list(ARMS):
        raise ValueError("Wrong distance experiment")
    done = {}
    for job in cfg["jobs"]:
        record = entry(root, job)
        if not record.is_file():
            continue
        rec = read(record)
        if rec["config"] != sha or key(rec) != key(job):
            raise ValueError(f"Mismatched checkpoint {record}")
        row = rec["result"]
        if verify and row["status"] == "ok" and digest(root / row["work"] / "batch.npz") != rec["trace_sha"]:
            raise ValueError(f"Modified trajectory {key(job)}")
        done[key(job)] = row
    return cfg, done


def run_case(root, job, sha, future):
    from .gpu import rollout

    folder = Path(mkdtemp(prefix="trial_", dir=root))
    checksum = None
    try:
        case, initial, state, reference = future.result()
        batch = rollout(case, initial, state)
        result = evaluate(job, case, initial, reference, batch)
        batch.update(
            settled_pose=case.pose,
            point_object=case.targets["point_object"],
            normal_object=case.targets["normal_object"],
            free_state=state[0],
            free_warmstart=state[1],
        )
        save_npz(folder / "batch.npz", batch)
        checksum = digest(folder / "batch.npz")
    except Exception as exc:  # noqa: BLE001 - keep a retryable checkpoint per case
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


def execute(root, cfg, done):
    sha = digest(root / "config.json")
    jobs = cfg["jobs"]
    todo = [j for j in jobs if done.get(key(j), {}).get("status") != "ok"]
    start = len(jobs) - len(todo)
    # Prepare one case ahead while the current case is on the GPU.
    with ThreadPoolExecutor(max_workers=1) as reader:
        if todo:
            future = reader.submit(inputs, todo[0])
        for i, j in enumerate(todo):
            t = monotonic()
            current = future
            if i + 1 < len(todo):
                future = reader.submit(inputs, todo[i + 1])
            count = start + i + 1
            print(f"[{count}/{len(jobs)}] {j['case']} {j['fingers']}f", flush=True)
            row = run_case(root, j, sha, current)
            done[key(j)] = row
            if row["status"] == "error":
                print(row["error"], root / row["work"] / "error.log")
            else:
                print(
                    " | ".join(f"{tag} strict8 {int(row[tag + '_strict_8'])}" for tag in ARMS)
                    + f" | {monotonic() - t:.2f}s",
                    flush=True,
                )
            if i == 0 or count % 25 == 0 or row["status"] == "error":
                summarize(root, cfg, done, write=True)
    summarize(root, cfg, done, write=True)
    print(root / "comparison.md")
    if any(row["status"] == "error" for row in done.values()):
        raise SystemExit("Check error.log files and use --resume to retry failed pairs")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group()
    for name in ("plan", "status", "resume"):
        modes.add_argument("--" + name, action="store_true")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--output", type=Path, default=OUTPUT)
    args = p.parse_args(argv)
    root = args.output.resolve()
    if args.status or args.resume:
        if not (root / "config.json").is_file():
            p.error(f"No saved distance run at {root}")
    elif not args.plan and root.exists():
        p.error(f"Output already exists at {root}. Use --resume or a fresh --output.")
    if args.status:
        summarize(root, *restore(root))
        return
    cfg = plan(args)
    print(
        f"Archived Q10 664/1336. Paired 10/15/20 cm for {len(cfg['jobs'])} launches, "
        f"{len(cfg['fixed'])} fixed pre-lift failures. Output {root}"
    )
    if args.plan:
        return
    if not args.resume:
        root.mkdir(parents=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume:
            checkpoint(root / "config.json", cfg)
        saved, done = restore(root, verify=True)
        if saved != cfg:
            raise ValueError("Inputs, environment or code changed. Use a fresh --output.")
        import warp as wp

        with wp.ScopedDevice(args.device):
            execute(root, cfg, done)


if __name__ == "__main__":
    main()
