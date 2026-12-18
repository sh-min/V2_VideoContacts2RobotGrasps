"""Test frozen G contacts on CUDA and transfer only successful lifts to the native hand."""

import argparse
import fcntl
import traceback
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from math import isclose
from multiprocessing import get_context
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

from experiments.contact_ik.plan import ROOT, entry, key
from experiments.reachable_dots.study import folder
from video_grasps.compare.full import checkpoint, read
from video_grasps.files import digest
from video_grasps.gpu_lift import runner
from video_grasps.gpu_lift.__main__ import hardware
from video_grasps.gpu_lift.frozen import pending_recordings
from video_grasps.gpu_lift.heights import score_trace

from .plan import METHOD, plan

INPUT = ROOT / "runs/surface_workspace_FG_all"
OUTPUT = ROOT / "runs/surface_lift_G"


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, help="surface-dots output containing the G placement files")
    p.add_argument("--output", type=Path)
    p.add_argument("--cases", nargs="+", help="Recording IDs, e.g. apple/0 banana/0")
    p.add_argument("--fingers", type=int, choices=range(2, 6), nargs="+")
    p.add_argument("--workers", type=int, default=6, help="Concurrent CPU hand replays")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--plan", action="store_true", help="Validate inputs without simulation or writing")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true", help="Read saved verdicts without simulation")
    mode.add_argument("--resume", action="store_true", help="Continue missing stages and retry errors")
    # runner.batched owns DOTs only. A separate pool replays the fixed G pose.
    p.set_defaults(
        mode="frozen", stage="dot", hrdex_mass=True, hybrid=False, normal_damping="lift", no_settle=True
    )
    args = p.parse_args(argv)
    if args.workers < 1 or (args.plan and args.status):
        p.error("Use positive workers and choose one of --plan and --status")
    if any(len(xs) != len(set(xs)) for xs in (args.cases or [], args.fingers or [])):
        p.error("Repeated case or hand")
    args.output = (args.output or OUTPUT).resolve()
    if (args.cases or args.fingers) and args.output == OUTPUT and not args.plan:
        p.error("Specify a separate --output for subsets")
    if args.resume:
        saved = read(args.output / "config.json")
        args.input = args.input or Path(saved["placement"])
        if not (args.cases or args.fingers):
            args.cases, args.fingers = saved["cases"], saved["fingers"]
    args.input = (args.input or INPUT).resolve()
    if any(
        args.output.is_relative_to(src) or src.is_relative_to(args.output)
        for src in (args.input, ROOT / "benchmarks", ROOT / "runs/gpu_mesh_G")
    ):
        p.error("Use a separate output, outside the frozen inputs")
    return args


def trial_paths(root, row):
    trace = Path(row["traces"])
    trial = Path(row["case"]) / f"{row['fingers']}f"
    batch = Path(trace.parts[0])
    if not batch.name.startswith("batch_") or trace != batch / "traces" / trial:
        raise ValueError(f"Unexpected trial path for {key(row)}")
    return root / batch / "_prepared" / trial, root / trace / "dot/gpu"


def dot_files(root, job, row):
    prepared, gpu = trial_paths(root, row)
    report = read(gpu / "summary.json")
    if (
        row["normal_damping"] != "lift"
        or row["preload_n"] != 1.0
        or row["trials"] != 1
        or row["gpu_selected"] != 0
        or len(report["trials"]) != 1
        or report["trials"][0]["success"] is not row["dot_gpu"]
        or row["position_result_sha256"] != job["result_sha"]
        or row["stage1_sha256"] != job["target_sha"]
        or report["targets_sha256"] != job["target_sha"]
        or digest(prepared / "targets.npz") != job["target_sha"]
        or row["physical_sha256"] != job["physical_sha"]
        or report["physical_object_sha256"] != job["physical_sha"]
        or not isclose(row["object_mass_kg"], job["mass_kg"], rel_tol=1e-8)
        or not isclose(row["planner_mass_kg"], job["mass_kg"], rel_tol=1e-8)
    ):
        raise ValueError(f"Changed G targets, scene or force settings for {key(job)}")
    score_trace(root, "", key(job), row, "lift")
    return [
        prepared / "scene.xml",
        prepared / "selection.json",
        prepared / "targets.npz",
        prepared / "pose.npz",
        prepared.parent / "vertices.npy",
        prepared.parent / "reference_pose.npy",
        gpu / "summary.json",
        gpu / "batch.npz",
    ]


def store(root, stage, row, sha, files=()):
    path = entry(root / stage, row)
    payload = {
        "config": sha,
        "row": row,
        "files": {str(f.relative_to(root)): digest(f) for f in files},
    }
    if stage == "hand":
        payload["dot"] = digest(entry(root / "dot", row))
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint(path, payload)


def restore(root, spec, *, verify):
    """Resume the two stages independently, including an interrupted hand after a valid DOT."""
    sha = digest(root / "config.json")
    dots, hands = {}, {}
    for job in spec["jobs"]:
        k = key(job)
        for stage, records in (("dot", dots), ("hand", hands)):
            path = entry(root / stage, job)
            if not path.exists():
                continue
            saved = read(path)
            row = saved["row"]
            if (
                saved["config"] != sha
                or key(row) != k
                or not job["placed"]
                or (
                    stage == "hand"
                    and (
                        not dots.get(k, {}).get("dot_gpu") or saved["dot"] != digest(entry(root / "dot", job))
                    )
                )
            ):
                raise ValueError(f"Unpaired {stage} checkpoint for {k}")
            if verify:
                for rel, checksum in saved["files"].items():
                    file = (root / rel).resolve()
                    if not file.is_relative_to(root) or digest(file) != checksum:
                        raise ValueError(f"Changed {stage} artifact for {k}: {rel}")
            records[k] = row
    return dots, hands


def _run_hand(root, placement, job, dot):
    from .hand import replay
    from .prepare import load_prepared

    start = perf_counter()
    work = Path(mkdtemp(prefix="trial_", dir=root / "hand"))
    name, n = key(job)
    result = {"case": name, "fingers": n, "work": str(work.relative_to(root))}
    try:
        source = folder(placement / "G", job)
        prepared, gpu = trial_paths(root, dot)
        if (
            digest(source / "result.json") != job["result_sha"]
            or digest(source / "pose.npz") != job["pose_sha"]
        ):
            raise ValueError("G hand pose changed during execution")
        case = load_prepared(prepared, name, n)
        hand = replay(case, source, gpu, work)
        if hand["hand_status"] not in ("evaluated", "no_clear_start") or type(hand["hand_cpu"]) is not bool:
            raise ValueError("Incomplete native hand verdict")
        result.update(hand)
    except Exception as exc:  # noqa: BLE001 - preserve the DOT and retry only the failed hand.
        (work / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        result.update(hand_error=f"{type(exc).__name__}: {exc}", hand_status="error")
    return dict(result, hand_cpu_s=perf_counter() - start)


def _dots(args, spec, todo):
    from .prepare import iter_surface

    root = args.output
    attempt = Path(mkdtemp(prefix="batch_", dir=root))
    names = pending_recordings(todo, by_object=True)
    stream = iter_surface(Path(spec["source"]), args.input, attempt, names, pending=set(todo), arm="G")
    for row in runner.batched(stream, attempt, args):
        if row["status"] != "ready":
            rel = attempt.name + "/_prepared/" + row["case"] + f"/{row['fingers']}f"
            row.setdefault("dot_error", f"{row['status']} in {rel}")
        yield row


def _todo(jobs, dots, hands):
    todo, replay = [], []
    for job in jobs:
        k = key(job)
        if not job["placed"]:
            continue
        if k not in dots or dots[k].get("dot_error"):
            todo.append(k)
        elif dots[k]["dot_gpu"] and (k not in hands or hands[k].get("hand_error")):
            replay.append(k)
    return todo, replay


def execute(args, spec, dots, hands):
    """Keep CPU work bounded while the next object-hand groups run on the GPU."""
    from .report import summarize

    root = args.output
    jobs = {key(j): j for j in spec["jobs"]}
    placed = sum(j["placed"] is True for j in jobs.values())
    sha = digest(root / "config.json")
    todo, replay = _todo(spec["jobs"], dots, hands)
    print(
        f"Pending DOT {len(todo)} | saved DOT lifts awaiting hand {len(replay)} | CPU workers {args.workers}"
    )
    pending = {}
    (root / "hand").mkdir(exist_ok=True)

    def progress(row, stage):
        err = row.get(stage + "_error")
        lifts = sum(r.get("dot_gpu") is True and not r.get("dot_error") for r in dots.values())
        wins = sum(r.get("hand_cpu") is True and not r.get("hand_error") for r in hands.values())
        print(
            f"DOT processed {len(dots)}/{placed}, lifted {lifts}/{len(jobs)} | "
            f"hand processed {len(hands)}/{lifts}, both {wins}/{len(jobs)} | {key(row)} {stage} "
            f"{err or row.get('hand_cpu', row.get('dot_gpu'))}"
        )
        if (len(dots) + len(hands)) % 64 == 0:
            summarize(root, spec, dots, hands, write=True)

    def collect(block):
        if not pending:
            return
        ready, _ = wait(pending, timeout=None if block else 0, return_when=FIRST_COMPLETED)
        for future in ready:
            k = pending.pop(future)
            row = future.result()
            if key(row) != k:
                raise ValueError(f"Mismatched hand verdict for {k}")
            files = []
            if row.get("hand_trace"):
                files.append(root / row["work"] / row["hand_trace"])
            store(root, "hand", row, sha, files)
            hands[k] = row
            progress(row, "hand")

    def enqueue(k):
        task = pool.submit(_run_hand, root, args.input, jobs[k], dots[k])
        pending[task] = k
        collect(len(pending) >= 2 * args.workers)

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for k in replay:
            enqueue(k)
        if todo:
            for row in _dots(args, spec, todo):
                k = key(row)
                files = []
                if not row.get("dot_error"):
                    try:
                        files = dot_files(root, jobs[k], row)
                    except (ValueError, OSError, KeyError) as exc:
                        row["dot_error"] = f"DOT verification failed for {k}: {exc}"
                        row.pop("dot_gpu", None)
                store(root, "dot", row, sha, files)
                dots[k] = row
                progress(row, "dot")
                if not row.get("dot_error") and row["dot_gpu"]:
                    enqueue(k)
                else:
                    collect(False)
        while pending:
            collect(True)


def _manifest(root, spec, dots, hands):
    return {
        "config": digest(root / "config.json"),
        "upstream_errors": sum(j["placed"] is None for j in spec["jobs"]),
        "reports": {file: digest(root / file) for file in ("comparison.csv", "comparison.md")},
        **{
            stage: {f"{name}/{n}f": digest(entry(root / stage, row)) for (name, n), row in rows.items()}
            for stage, rows in (("dot", dots), ("hand", hands))
        },
    }


def run(args):
    from .report import summarize

    root = args.output
    cfg = root / "config.json"
    if args.status:
        if not cfg.is_file():
            print(f"No surface lift run at {root}")
            return
        saved = read(cfg)
        if saved["method"] != METHOD:
            raise ValueError("Expected a G lift run")
        summarize(root, saved, *restore(root, saved, verify=False))
        return

    spec = plan(args, hardware(args))
    jobs = spec["jobs"]
    counts = Counter(j["placed"] for j in jobs)
    print(f"G placed {counts[True]}/{len(jobs)} | unplaced {counts[False]} | upstream errors {counts[None]}")
    print(f"DOT planned by hand {dict(sorted(Counter(j['fingers'] for j in jobs if j['placed']).items()))}")
    print(f"Include {sum(j['balanced'] is False for j in jobs)} unbalanced | output {root}")
    for j in jobs:
        if j["placed"] is None:
            print(f"Upstream error, no G data: {key(j)}")
    if args.resume and read(cfg) != spec:
        raise ValueError("Changed placement, source, device, cohort or code. Choose a fresh --output.")
    if args.plan:
        if args.resume:
            summarize(root, spec, *restore(root, spec, verify=True))
        return
    if not args.resume:
        root.mkdir(parents=True, exist_ok=False)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume:
            checkpoint(cfg, spec)
        dots, hands = restore(root, spec, verify=True)
        done = root / "completed.json"
        if done.exists():
            if _manifest(root, spec, dots, hands) != read(done):
                raise ValueError("Changed completed surface lift")
            summarize(root, spec, dots, hands)
            return
        try:
            execute(args, spec, dots, hands)
        finally:
            summarize(root, spec, dots, hands, write=True)
        print(root / "comparison.md")
        if any(_todo(jobs, dots, hands)):
            raise SystemExit("Some G lifts are missing or errored. Inspect comparison.csv and use --resume.")
        checkpoint(done, _manifest(root, spec, dots, hands))
