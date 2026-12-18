"""Evaluate every placed G pose with planned contact forces and no DOT launch check."""

import argparse
import csv
import fcntl
import traceback
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from tempfile import mkdtemp

from experiments.contact_ik.plan import ROOT, entry, key
from experiments.surface_lift import plan as source_plan
from experiments.surface_lift.prepare import iter_surface
from video_grasps.compare.full import checkpoint, read
from video_grasps.files import digest

from .replay import ALPHA, REFERENCE, SUBSTEPS, replay
from .report import summarize

INPUT = ROOT / "runs/surface_workspace_FG_all"
PREVIOUS = ROOT / "runs/surface_lift_G"
OUTPUT = ROOT / "runs/direct_hand_G"
METHOD = "direct_hand_G_qp_v1"


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--cases", nargs="+")
    p.add_argument("--fingers", type=int, nargs="+", choices=range(2, 6))
    p.add_argument("--plan", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--status", action="store_true")
    args = p.parse_args(argv)
    args.output = args.output.resolve()
    if args.workers < 1 or args.status and args.plan:
        p.error("Use positive workers and choose one of --status and --plan")
    if args.resume:
        cfg = read(args.output / "config.json")
        args.input = args.input or Path(cfg["placement"])
        if not args.cases and not args.fingers:
            args.cases, args.fingers = cfg["cases"], cfg["fingers"]
    if (args.cases or args.fingers) and args.output == OUTPUT and not args.plan:
        p.error("Choose a separate --output for subsets")
    args.input = (args.input or INPUT).resolve()
    for src in (args.input, PREVIOUS, ROOT / "benchmarks", ROOT / "runs/gpu_mesh_G"):
        if args.output.is_relative_to(src) or src.is_relative_to(args.output):
            p.error("Choose an output separate from inputs and earlier results")
    return args


def comparison(spec):
    """Read prior binary verdicts for reporting only. No measured DOT recordings are required."""
    path = PREVIOUS / "comparison.csv"
    if not path.exists():
        return {}
    cfg = read(PREVIOUS / "config.json")
    if cfg["method"] != source_plan.METHOD or cfg["placement_sha"] != spec["placement_sha"]:
        return {}
    old = {key(j): j for j in cfg["jobs"]}
    with path.open(encoding="utf-8-sig", newline="") as f:
        labels = {(r["case"], int(r["fingers"])): r for r in csv.DictReader(f)}
    results = {}
    for j in spec["jobs"]:
        k = key(j)
        if k not in labels or not j["placed"] or old.get(k, {}).get("result_sha") != j["result_sha"]:
            continue
        row = labels[k]
        group = {"True": "success", "False": "failed", "": "error" if row["dot_error"] else "unknown"}[
            row["dot_gpu"]
        ]
        results[f"{k[0]}/{k[1]}f"] = {
            "prior_dot": group,
            "prior_hand": {"True": True, "False": False, "": None}[row["hand_cpu"]],
        }
    return results


def plan(args):
    packages = {p: version(p) for p in ("mujoco", "numpy", "scipy")}
    spec = source_plan.plan(args, {"device": "cpu", "packages": packages})
    spec.update(
        method=METHOD,
        controller={"reference": REFERENCE, "alpha": ALPHA, "hand_substeps": SUBSTEPS, "preload_n": 1.0},
    )
    for path in Path(__file__).resolve().parent.glob("*.py"):
        spec["code"][str(path.relative_to(ROOT))] = digest(path)
    # Keep the comparison snapshot fixed even if the other study is subsequently resumed.
    spec["previous"] = read(args.output / "config.json")["previous"] if args.resume else comparison(spec)
    return spec


def restore(root, spec, verify):
    result = {}
    sha = digest(root / "config.json")
    for job in spec["jobs"]:
        path = entry(root, job)
        if not path.exists():
            continue
        record = read(path)
        if not job["placed"] or record["config"] != sha or key(record["row"]) != key(job):
            raise ValueError(f"Unpaired checkpoint at {path}")
        if verify:
            for rel, h in record["files"].items():
                file = (root / rel).resolve()
                if not file.is_relative_to(root) or digest(file) != h:
                    raise ValueError(f"Changed hand result {file}")
        result[key(job)] = record["row"]
    return result


def trial(folder, job):
    try:
        return replay(folder, job)
    except Exception as exc:  # noqa: BLE001 - retain per-case diagnostics for resume.
        (folder / "hand_error.log").write_text(traceback.format_exc(), encoding="utf-8")
        return {"hand_status": "error", "error": f"{type(exc).__name__}: {exc}"}


def execute(args, spec, done):
    jobs = spec["jobs"]
    eligible = {key(j): j for j in jobs if j["placed"]}
    todo = {k for k in eligible if k not in done or done[k].get("error")}
    if not todo:
        return
    root = args.output
    sha = digest(root / "config.json")
    attempt = Path(mkdtemp(prefix="batch_", dir=root))
    names = sorted({name for name, _ in todo})
    cases = iter_surface(Path(spec["source"]), args.input, attempt, names, pending=todo, arm="direct_G")
    pending = {}

    def publish(k, folder, row):
        name, n = k
        data = dict(row, case=name, fingers=n, work=str(folder.relative_to(root)))
        files = {str(p.relative_to(root)): digest(p) for p in folder.iterdir() if p.is_file()}
        path = entry(root, data)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint(path, {"row": data, "config": sha, "files": files})
        done[k] = data
        wins = sum(r.get("hand_cpu") is True for r in done.values())
        print(
            f"Completed {len(done)}/{len(eligible)} | hand success {wins}/{len(jobs)} | {name} {n}f "
            f"{data.get('error') or data.get('hand_cpu')}"
        )
        if len(done) % 32 == 0:
            summarize(root, spec, done, write=True)

    def collect(block):
        if pending:
            complete, _ = wait(pending, timeout=None if block else 0, return_when=FIRST_COMPLETED)
            for task in complete:
                publish(*pending.pop(task), task.result())

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for name, n, case, status in cases:
            k = name, n
            folder = attempt / "_prepared" / name / f"{n}f"
            if status != "ready":
                publish(
                    k, folder, {"hand_status": "error", "error": "Preparation failed. See prepare_error.log"}
                )
                continue
            # Pass only static identifiers, never the prior trial's verdict or trace.
            fields = ("case", "fingers", "mass_kg", "physical_sha", "pose_sha", "target_sha", "result_sha")
            job = {field: eligible[k][field] for field in fields}
            pending[pool.submit(trial, case.folder, job)] = (k, folder)
            collect(len(pending) >= 2 * args.workers)
        while pending:
            collect(True)


def run(args):
    root = args.output
    cfg = root / "config.json"
    if args.status:
        if not cfg.exists():
            print(f"No direct hand run at {root}")
            return
        spec = read(cfg)
        if spec["method"] != METHOD:
            raise ValueError("Not a direct hand run")
        summarize(root, spec, restore(root, spec, False))
        return
    spec = plan(args)
    jobs = spec["jobs"]
    eligible = [j for j in jobs if j["placed"]]
    print(f"Direct hand | G placed {len(eligible)}/{len(jobs)} | CPU workers {args.workers} | {root}")
    print(
        f"By hand {dict(sorted(Counter(j['fingers'] for j in eligible).items()))} | "
        f"unbalanced {sum(not j['balanced'] for j in eligible)} | prior DOT outcomes "
        f"{dict(Counter(r['prior_dot'] for r in spec['previous'].values()))}"
    )
    if args.resume and read(cfg) != spec:
        raise ValueError("Changed inputs, code or experiment settings. Use a fresh --output.")
    if args.plan:
        if args.resume:
            summarize(root, spec, restore(root, spec, True))
        return
    if not args.resume:
        root.mkdir(parents=True, exist_ok=False)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume:
            checkpoint(cfg, spec)
        done = restore(root, spec, True)
        manifest = root / "completed.json"
        if manifest.exists():
            if read(manifest) != completion(root, eligible):
                raise ValueError("Changed completed hand study")
            summarize(root, spec, done)
            return
        try:
            execute(args, spec, done)
        finally:
            summarize(root, spec, done, write=True)
        if len(done) != len(eligible) or any(row.get("error") for row in done.values()):
            raise SystemExit("Missing or errored direct hand trials. Check comparison.csv and use --resume.")
        checkpoint(manifest, completion(root, eligible))
        print(root / "comparison.md")


def completion(root, eligible):
    paths = [root / p for p in ("config.json", "comparison.csv", "comparison.md")]
    paths.extend(entry(root, j) for j in eligible)
    return {str(p.relative_to(root)): digest(p) for p in paths}
