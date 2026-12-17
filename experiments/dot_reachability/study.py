"""Run experiment A on the frozen I cohort. Save static measurements only."""

import argparse
import csv
import fcntl
import json
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter, time

import mujoco as mj
import numpy as np

from experiments.contact_ik.plan import ROOT, entry, key, read
from experiments.contact_ik.replay import _Geometry as Recording
from experiments.contact_ik.study import save
from video_grasps.compare.torque import get_hand
from video_grasps.files import digest
from video_grasps.initialization.settling import fingerprint
from video_grasps.stage06_robot_hand.measurements import _pose

from . import solver
from .models import CALIBRATION, check_wonik

RUNS = ROOT / "runs"
I = RUNS / "gpu_mesh_G/I"
J = RUNS / "contact_ik_J"
N = RUNS / "contact_allocation_N"
OUTPUT = RUNS / "dot_reachability_A"


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("all", "dot", "hard"), default="all")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--steps", type=int, default=48, help="Refinement evaluations per seed")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan", action="store_true", help="Check the roster without fitting")
    args = parser.parse_args(argv)
    if args.workers <= 0 or args.steps < 1:
        parser.error("workers and steps must be positive")
    suffix = "" if args.scope == "all" else "_" + args.scope
    args.output = (args.output or OUTPUT.with_name(OUTPUT.name + suffix)).resolve()
    if any(args.output.is_relative_to(p) for p in (I.parent, J, N)):
        parser.error("Choose an output outside the input archives")
    return args


def child(root, path):
    p = (root / path).resolve()
    if not p.is_relative_to(root.resolve()):
        raise ValueError("Path outside input archive")
    return p


def plan(args):
    pairs = [tuple(pair) for pair in read(I.parent / "config.json")["pairs"]]
    hard = {key(r) for r in read(N / "config.json")["jobs"]
            if r["common"] and all(r[a]["peak_cm"] < 0.1 for a in "JKLM")}
    if len(set(pairs)) != len(pairs) or not hard.issubset(pairs):
        raise ValueError("Invalid I or JKLM cohort")
    jobs = []
    for name, n in pairs:
        if (n not in (2, 3, 4, 5) or Path(name).is_absolute() or ".." in Path(name).parts
                or len(Path(name).parts) != 2 or str(Path(name)) != name):
            raise ValueError("Invalid recording or hand")
        job = dict(case=name, fingers=n, hard=(name, n) in hard)
        path = entry(I, job)
        row = read(path)
        if (key(row) != key(job) or row["arm"] != "I" or row["status"] != "ready"
                or row["hand_status"] not in ("evaluated", "no_clear_start")
                or type(row["dot_gpu"]) is not bool or (job["hard"] and not row["dot_gpu"])):
            raise ValueError(f"Invalid I result at {path}")
        if (args.scope == "dot" and not row["dot_gpu"]) or (args.scope == "hard" and not job["hard"]):
            continue
        job.update(dot=row["dot_gpu"], I_record=digest(path), I_fit=row["hand_status"] == "evaluated")
        if job["dot"]:
            jpath = entry(J, job)
            archive = read(jpath)
            if (key(archive) != key(job) or archive["status"] != "evaluated"
                    or (job["hard"] and archive["J"]["success"])):
                raise ValueError(f"Invalid J result at {jpath}")
            job.update(J_record=digest(jpath), J_success=archive["J"]["success"])
        jobs.append(job)
    if not jobs:
        raise ValueError("Empty cohort")
    sources = [*Path(__file__).parent.glob("*.py"), ROOT / "experiments/contact_ik/solver.py"]
    return dict(
        scope=args.scope, total=len(pairs), jobs=jobs, steps=args.steps, rotations_deg=solver.ROTATIONS,
        thresholds=dict(target_mm=solver.TARGET * 1000, angle_deg=solver.ANGLE,
                        gap_mm=solver.GAP * 1000, interference_mm=solver.INTERFERENCE * 1000,
                        joint_deg=float(np.rad2deg(solver.HINGE_TOLERANCE_RAD))),
        wonik=check_wonik(), mujoco=mj.__version__,
        linkage=digest(CALIBRATION / "native_linkage_table.npz"),
        code={str(p.relative_to(ROOT)): digest(p) for p in sources},
    )


def reference(folder, targets, expected=None):
    path = folder / "fit.npz"
    checksum = digest(path)
    with np.load(folder / "targets.npz") as t:
        if (str(t["trajectory_sha256"]) != checksum or (expected is not None and checksum != expected)
                or any(not np.array_equal(t[k], targets[k]) for k in (
                    "reference_pose", "point_object", "normal_object", "finger_names", "model_sha256"))):
            raise ValueError(f"Unpaired archived pose at {path}")
    with np.load(path) as data:
        return _pose(data["wrist"]), data["controls"]


def inputs(job, linkage):
    name, n = key(job)
    relative = Path(name) / f"{n}f"
    path = entry(I, job)
    if digest(path) != job["I_record"]:
        raise ValueError("Changed I record")
    row = read(path)
    batch = Path(row["traces"]).parts[0]
    if not batch.startswith("batch_") or Path(row["traces"]) != Path(batch) / "traces" / relative:
        raise ValueError("Unexpected I batch")
    folder = child(I, Path(batch) / "_prepared" / relative)
    selection = read(folder / "selection.json")
    with np.load(folder / "targets.npz") as t:
        targets = dict(t)
    binding = get_hand(n, CALIBRATION)
    if (str(targets["selection_sha256"]) != digest(folder / "selection.json")
            or any(selection[k] != row[k] for k in ("stage1_sha256", "parts_sha256", "pose_sha256"))
            or selection["physical_object_sha256"] != row["physical_sha256"]
            or (n == 2 and linkage != selection["linkage_sha256"])
            or str(targets["model_sha256"]) != binding.hand.entry["source"]["model_sha256"]
            or not np.array_equal(targets["finger_names"], binding.finger_names)
            or str(targets["hand"]) != binding.hand.name):
        raise ValueError("Changed frozen geometry, targets or hand")
    source = I.parent / "sites/pairs" / relative / "after.npz"
    if digest(source) != row["stage1_sha256"]:
        raise ValueError("Changed DOT set")
    with np.load(source) as t:
        if any(not np.array_equal(t[k], targets[k]) for k in ("point_object", "normal_object", "finger_names")):
            raise ValueError("Target change during lift preparation")
    refs = {}
    if job["I_fit"]:
        refs["I"] = reference(child(I, row["reference_path"]), targets)
    if job["dot"]:
        jpath = entry(J, job)
        if digest(jpath) != job["J_record"]:
            raise ValueError("Changed J record")
        jr = read(jpath)
        ref = Path(jr["work"]) / "reference" / relative
        refs["J"] = reference(child(J, ref), targets, jr["files"][str(ref / "fit.npz")])
    model = mj.MjModel.from_xml_path(str(folder / "scene.xml"))
    if fingerprint(model) != row["physical_sha256"]:
        raise ValueError("Object or table colliders changed")
    demo = Recording(folder, _pose(targets["reference_pose"]), np.empty((0, 3)))
    return model, demo, binding, targets, refs


def run_pair(job, steps, linkage):
    start = perf_counter()
    try:
        result = solver.solve(*inputs(job, linkage), steps)
        row = dict(job, status="evaluated", **result)
        json.dumps(row, allow_nan=False)
    except Exception as exc:
        row = dict(job, status="error", error=str(exc), traceback=traceback.format_exc())
    return dict(row, seconds=perf_counter() - start)


def flatten(row):
    out = {k: row.get(k) for k in ("case", "fingers", "dot", "hard", "J_success", "I_fit", "selected")}
    trials = row["starts"]
    out["starts_passed"] = sum(t["passed"] for t in trials)
    arms = dict(I=None, J=None)
    arms.update(row["baseline"], single=trials[0], multi=trials[row["selected"]])
    fields = ("passed", "failed", "max_marker_mm", "max_pad_mm", "max_local_gap_mm", "max_abs_gap_mm",
              "max_angle_deg", "table_mm", "self_collision_mm", "nonpad_mm", "max_joint_excess_deg", "coupling_ok")
    for arm, pose in arms.items():
        for k in fields:
            out[f"{arm}_{k}"] = None if pose is None else ("|".join(pose[k]) if k == "failed" else pose[k])
    return out


def finish(root, spec):
    rows = [read(entry(root, job)) for job in spec["jobs"]]
    errors = sum(r["status"] != "evaluated" for r in rows)
    if errors:
        raise SystemExit(f"{errors} errors, see pairs/ and retry with --resume")
    tmp = root / "comparison.csv.tmp"
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(flatten(rows[0])))
        writer.writeheader()
        writer.writerows(map(flatten, rows))
    dest = root / "comparison.csv"
    tmp.replace(dest)
    save(root / "completed.json", dict(
        count=len(rows), csv=digest(dest), config=digest(root / "config.json"), completed_at=time(),
    ))
    print(f"Finished {len(rows)} cases at {dest}")


def run(args):
    root = args.output
    spec = plan(args)
    jobs = spec["jobs"]
    print(f"Selected {len(jobs)}/{spec['total']} | DOT {sum(j['dot'] for j in jobs)} | "
          f"JKLM <1mm {sum(j['hard'] for j in jobs)} | {len(solver.ROTATIONS)} seeds")
    if args.plan:
        return
    if args.resume and not (root / "config.json").exists():
        raise ValueError("No previous configuration to resume")
    root.mkdir(parents=True, exist_ok=args.resume)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = root / "config.json"
        if args.resume:
            if read(config) != json.loads(json.dumps(spec)):
                raise ValueError("Changed inputs or experiment settings. Choose a new --output.")
        else:
            save(config, spec)
        todo = []
        for job in jobs:
            path = entry(root, job)
            if path.exists():
                old = read(path)
                if any(old[k] != v for k, v in job.items()):
                    raise ValueError(f"Changed trial identity at {path}")
                if old["status"] == "evaluated":
                    continue
            todo.append(job)
        if (root / "completed.json").exists():
            if todo:
                raise ValueError("Completed archive has missing pairs")
            return
        done = len(jobs) - len(todo)
        print(f"Starting {len(todo)} jobs on {args.workers} CPU workers, PID {os.getpid()}")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
            tasks = {pool.submit(run_pair, j, args.steps, spec["linkage"]): j for j in todo}
            for future in as_completed(tasks):
                job = tasks[future]
                result = future.result()
                save(entry(root, job), result)
                done += 1
                label = result.get("error", result["status"])
                print(f"[{done}/{len(jobs)}] {job['case']} {job['fingers']}f {label} {result['seconds']:.1f}s")
        finish(root, spec)
