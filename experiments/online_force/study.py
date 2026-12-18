"""Paired GPU lifts on the full G cohort or its 17 late contact losses."""

import argparse
import fcntl
import traceback
from dataclasses import asdict
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from experiments.contact_ik.plan import ROOT, entry, key
from experiments.surface_lift.plan import METHOD as SOURCE_METHOD
from experiments.surface_lift.prepare import load_prepared
from video_grasps.compare.full import checkpoint, read
from video_grasps.files import digest, save_npz
from video_grasps.gpu_lift.__main__ import hardware

from . import friction, full_friction
from .design import design
from .planner import Control
from .report import metrics, summarize

SOURCE = ROOT / "runs/surface_lift_G"
OUTPUT = ROOT / "runs/online_force_G_late17"
METHOD = "G_late17_paired_qp_v1"
CONSERVED_OUTPUT = ROOT / "runs/online_force_G_conserved17"
CONSERVED_METHOD = "G_late17_conserved_qp_v1"
ABCD_OUTPUT = ROOT / "runs/online_force_G_ABCD17"
ABCD_METHOD = "G_late17_tracking_factorial_v1"
XY_OUTPUT = ROOT / "runs/online_force_G_XY17"
XY_METHOD = "G_late17_xy_rotation_v1"
FRICTION_OUTPUT = ROOT / "runs/online_force_G_friction17"
FRICTION_METHOD = "G_late17_dot_friction_v1"
FULL_OUTPUT = ROOT / "runs/online_force_G_friction_all"
FULL_METHOD = "G_all_vertical_ac_friction_v1"
# Explicit pairs prevent a recording x finger-count expansion or selection on the new results.
COHORT = (
    ("blue_vase/0", 3),
    ("fruit_cutter_base/0", 5),
    ("green_soap_dispenser/0", 2),
    ("pepper_tuna/0", 4),
    ("pepper_tuna/0", 5),
    ("beige_brush/1", 2),
    ("spicemill/1", 3),
    ("frog_bowl/2", 2),
    ("knife_sharpener/2", 4),
    ("organizer_beige/2", 3),
    ("pepper_tuna/2", 3),
    ("brass_pot/3", 2),
    ("frog_cup/3", 4),
    ("fruit_cutter_base/3", 5),
    ("baby_beaker/4", 4),
    ("brass_pot/4", 3),
    ("lemon_squeezer/5", 3),
)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    comparison = p.add_mutually_exclusive_group()
    comparison.add_argument(
        "--conserve", action="store_true", help="Add a third world with constant total target normal force"
    )
    comparison.add_argument(
        "--abcd",
        action="store_true",
        help="Compare fixed and equal-total QP with and without object tracking",
    )
    comparison.add_argument(
        "--xy",
        action="store_true",
        help="Run A-D plus E/F with horizontal translation only, sharing one launch state",
    )
    comparison.add_argument(
        "--friction",
        action="store_true",
        help="Sweep only DOT-object sliding friction across A-F on the same 17 cases",
    )
    comparison.add_argument(
        "--friction-all",
        action="store_true",
        help="Compare vertical A and C across four friction levels on all archived G placements",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--verbose", action="store_true")
    mode = p.add_mutually_exclusive_group()
    for flag in ("plan", "resume", "status"):
        mode.add_argument("--" + flag, action="store_true")
    args = p.parse_args(argv)
    if args.friction_all:
        args.method, default = FULL_METHOD, FULL_OUTPUT
    elif args.friction:
        args.method, default = FRICTION_METHOD, FRICTION_OUTPUT
    elif args.xy:
        args.method, default = XY_METHOD, XY_OUTPUT
    elif args.abcd:
        args.method, default = ABCD_METHOD, ABCD_OUTPUT
    elif args.conserve:
        args.method, default = CONSERVED_METHOD, CONSERVED_OUTPUT
    else:
        args.method, default = METHOD, OUTPUT
    args.output = (args.output or default).resolve()
    for archive in (
        *({OUTPUT, CONSERVED_OUTPUT, ABCD_OUTPUT, XY_OUTPUT, FRICTION_OUTPUT, FULL_OUTPUT} - {default}),
        SOURCE,
        ROOT / "runs/surface_workspace_FG_all",
        ROOT / "runs/gpu_mesh_G",
        ROOT / "benchmarks",
    ):
        if args.output.is_relative_to(archive) or archive.is_relative_to(args.output):
            p.error("Choose an output separate from the G inputs and the other study")
    return args


def comparison_options(args):
    if args.friction_all:
        return {"ac": True}
    return {
        "conserve": args.conserve,
        "abcd": args.abcd,
        "xy": args.xy or args.friction,
    }


def trial_key(job):
    return (*key(job), job["mu"]) if "mu" in job else key(job)


def trial_path(root, job):
    if "mu" in job:
        root = root / f"mu_{job['mu']:.1f}"
    return entry(root, job)


def plan(args):
    config = read(SOURCE / "config.json")
    sha = digest(SOURCE / "config.json")
    jobs = {key(j): j for j in config["jobs"]}
    if config["method"] != SOURCE_METHOD or len(jobs) != 1336 or len(config["jobs"]) != len(jobs):
        raise ValueError("Use the full archived G cohort")
    if args.friction_all:
        full_friction.validate_source(config, jobs)
    elif len(set(COHORT)) != 17:
        raise ValueError("Expected 17 distinct late drops")
    spec = []
    population = []
    for name, n in jobs if args.friction_all else COHORT:
        job = jobs[name, n]
        if args.friction_all:
            item = {k: job[k] for k in ("case", "fingers", "placed", "balanced", "mass_kg")}
            item.update(placement_status=job["status"], G_dot=False if job["placed"] is False else None)
            population.append(item)
            if not job["placed"]:
                continue
        path = entry(SOURCE / "dot", job)
        archive = read(path)
        row = archive["row"]
        trace = Path(row["traces"])
        trial = Path(name) / f"{n}f"
        if (
            len(trace.parts) != 5
            or not trace.parts[0].startswith("batch_")
            or trace != Path(trace.parts[0]) / "traces" / trial
            or key(row) != (name, n)
            or archive["config"] != sha
            or (not args.friction_all and row.get("dot_gpu") is not False)
            or row["trials"] != 1
            or row["normal_damping"] != "lift"
            or row["preload_n"] != 1.0
            or row["physical_sha256"] != job["physical_sha"]
            or row["stage1_sha256"] != job["target_sha"]
            or row["position_result_sha256"] != job["result_sha"]
        ):
            raise ValueError(f"Inconsistent G source for {name} {n}f")
        folder = Path(trace.parts[0]) / "_prepared" / trial
        selection_sha = digest(SOURCE / folder / "selection.json")
        if row.get("dot_error"):
            # A failed rollout has no archived trajectory. Its original G inputs
            # can still be verified against the placement and force plan.
            if not args.friction_all or row.get("dot_gpu") is not None:
                raise ValueError(f"Contradictory G error record for {name} {n}f")
        elif (
            type(row.get("dot_gpu")) is not bool
            or row["gpu_selected"] != 0
            or selection_sha != archive["files"][str(folder / "selection.json")]
            or digest(SOURCE / trace / "dot/gpu/batch.npz")
            != archive["files"][str(trace / "dot/gpu/batch.npz")]
        ):
            raise ValueError(f"Changed original G result for {name} {n}f")
        case = load_prepared(SOURCE / folder, name, n)
        if (
            case.fingerprint != job["physical_sha"]
            or not np.array_equal(case.loads[0], row["normal_loads_n"])
            or case.report["stage1_sha256"] != job["target_sha"]
            or case.report["pose_result_sha256"] != job["pose_sha"]
            or case.report["position_result_sha256"] != job["result_sha"]
            or case.report["pose_sha256"] != row["pose_sha256"]
            or not np.isclose(case.report["object_mass_kg"], job["mass_kg"], rtol=1.0e-8, atol=0)
        ):
            raise ValueError(f"Changed prepared scene for {name} {n}f")
        if args.friction_all:
            item.update(G_dot=row.get("dot_gpu"), G_error=row.get("dot_error"))
            spec.append(
                {
                    "case": name,
                    "fingers": n,
                    "folder": str(folder),
                    "archive_sha": digest(path),
                    "selection_sha": selection_sha,
                }
            )
            continue
        with np.load(SOURCE / trace / "dot/gpu/batch.npz") as z:
            m = metrics(z, 0, row["weight_n"])
        if not (m["drop"] and not m["strict_8"] and m["hold_start_cm"] >= 8 and (m["loss_ms"] or 0) > 1000):
            raise ValueError(f"Not a late G drop: {name} {n}f")
        spec.append(
            {
                "case": name,
                "fingers": n,
                "folder": str(folder),
                "archive_sha": digest(path),
                "old_loss_ms": m["loss_ms"],
                "old_return_ms": m["return_ms"],
            }
        )
    files = list(Path(__file__).resolve().parent.glob("*.py"))
    for rel, checksum in config["code"].items():
        if (
            rel.startswith(
                ("video_grasps/gpu_lift/", "video_grasps/stage05_lift/", "experiments/surface_lift/")
            )
            and digest(ROOT / rel) != checksum
        ):
            raise ValueError(f"G source changed: {rel}")
    study = {
        "method": args.method,
        "arms": [asdict(a) for a in design(**comparison_options(args))],
        "source_sha": sha,
        "jobs": spec,
        "control": asdict(Control()),
        "code": {p.name: digest(p) for p in files},
        "hardware": hardware(args),
    }
    if args.friction_all:
        study["population"] = population
        study["jobs"] = full_friction.expand(spec)
    elif args.friction:
        study["jobs"] = friction.expand(spec)
    if args.friction or args.friction_all:
        study["planning_mu"] = friction.PLANNING_MU
        study["reference_mu"] = friction.REFERENCE
    return study


def check_targets(batch, result, *, arms):
    """Validate both the double precision QP solution and the target sent to the GPU."""
    budget = result["normal_budget_n"]
    initial = batch["initial_loads_n"]
    gate = int(np.flatnonzero(batch["phases"] == "squeeze")[-1])
    dt = float(batch["time_s"][1] - batch["time_s"][0])
    expected_ticks = np.arange(gate + 1, len(batch["time_s"]), round(Control().period_s / dt))
    for arm in arms:
        if not arm.qp:
            continue
        prefix = arm.prefix
        load = batch[prefix + "qp_normal_n"]
        ticks = batch[prefix + "qp_first_tick"]
        sent = batch[prefix + "qp_setpoint_n"].astype(float)
        if not np.array_equal(ticks, expected_ticks) or not np.array_equal(sent, load.astype(np.float32)):
            raise ValueError("Different update clocks or unexpected GPU setpoint")
        totals = load.sum(axis=1)
        delta = np.abs(np.diff(np.vstack([initial, load]), axis=0))
        error = float(np.abs(sent.sum(axis=1) - budget).max())
        result.update(
            {
                prefix + "min_target_total_n": float(totals.min()),
                prefix + "max_target_total_n": float(totals.max()),
                prefix + "max_target_change_n": float(np.abs(load - initial).max()),
                prefix + "max_total_deviation_n": error,
            }
        )
        if (
            not np.isfinite(load).all()
            or load.min() < 0.15 - 1.0e-6
            or load.max() > 2.5 + 1.0e-6
            or delta.max() > Control().normal_rate_n_s * Control().period_s + 1.0e-6
            or totals.max() > budget + 1.0e-6
            or (arm.force == "conserved" and error > 1.0e-6)
        ):
            raise ValueError(f"Invalid {prefix}QP normal target")


def run_pair(job, folder, *, conserve=False, abcd=False, xy=False, ac=False):
    from .paired import rollout

    prepared = SOURCE / job["folder"]
    if ac and digest(prepared / "selection.json") != job["selection_sha"]:
        raise ValueError("Changed frozen G command")
    case = load_prepared(prepared, *key(job))
    arms = design(conserve=conserve, abcd=abcd, xy=xy, ac=ac)
    batch = rollout(case, conserve=conserve, abcd=abcd, xy=xy, ac=ac, mu=job.get("mu"))
    if batch["arms"].tolist() != [a.tag for a in arms] or not (batch["lift"] == batch["lift"][0]).all():
        raise ValueError("Invalid world order or inconsistent launch")
    weight = float(batch["weight_n"])
    if not np.isclose(weight, case.report["weight_n"], rtol=1.0e-8, atol=0):
        raise ValueError("Weight differs from archived G scene")
    result = {
        "status": "ok",
        "old_loss_ms": job.get("old_loss_ms"),
        "old_return_ms": job.get("old_return_ms"),
        "qp_count": len(batch.get(next(a.prefix for a in arms if a.qp) + "qp_first_tick", [])),
        "normal_budget_n": float(case.loads.sum()),
    }
    for i, tag in enumerate(batch["arms"].tolist()):
        result.update({tag + "_" + k: v for k, v in metrics(batch, i, weight, early_motion=xy).items()})
    if batch["lift"][0]:
        check_targets(batch, result, arms=arms)
    save_npz(folder / "batch.npz", batch)
    return result


def restore(root, verify):
    cfg = read(root / "config.json")
    if cfg["method"] not in (METHOD, CONSERVED_METHOD, ABCD_METHOD, XY_METHOD, FRICTION_METHOD, FULL_METHOD):
        raise ValueError("Not an online G study")
    sha = digest(root / "config.json")
    done = {}
    for j in cfg["jobs"]:
        p = trial_path(root, j)
        if p.exists():
            rec = read(p)
            if rec["config"] != sha or trial_key(rec) != trial_key(j):
                raise ValueError(f"Mismatched online checkpoint at {p}")
            row = rec["result"]
            if (
                verify
                and row["status"] == "ok"
                and digest(root / row["work"] / "batch.npz") != rec["trace_sha"]
            ):
                raise ValueError(f"Modified trace for {key(j)}")
            done[trial_key(j)] = row
    return cfg, done


def run(args):
    root = args.output
    expected = args.method
    options = comparison_options(args)
    arms = design(**options)

    def report(config, done, write=False):
        if args.friction_all:
            full_friction.summarize(root, config, done, write=write)
        elif args.friction:
            friction.summarize(root, config["jobs"], done, write=write)
        else:
            summarize(root, config["jobs"], done, write=write, **options)

    if args.status:
        if not (root / "config.json").exists():
            print(f"No online study at {root}")
            return
        spec, done = restore(root, False)
        if spec["method"] != expected:
            raise ValueError("Study mode differs from the output directory")
        report(spec, done)
        return
    cfg = plan(args)
    count = f"{len(cfg['jobs'])} cases"
    if args.friction_all:
        full_friction.describe(cfg, root)
    elif args.friction:
        count = f"{len(set(map(key, cfg['jobs'])))} cases x {len(friction.LEVELS)} levels"
        print(
            f"DOT-object mu {friction.LEVELS} | QP mu {cfg['planning_mu']} | {len(cfg['jobs']) * len(arms)} trials"
        )
    if not args.friction_all:
        print(f"G held then dropped | {count} | {len(arms)} arms | original DOT success 415/1336 | {root}")
    if args.plan:
        print(" / ".join(a.label for a in arms))
        if args.friction_all:
            return
        for j in cfg["jobs"]:
            if args.friction and j["mu"] != friction.REFERENCE:
                continue
            print(
                f"{j['case']} {j['fingers']}f | loss {j['old_loss_ms']} ms | return {j['old_return_ms']} ms"
            )
        return
    if not args.resume:
        root.mkdir(parents=True, exist_ok=False)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume:
            checkpoint(root / "config.json", cfg)
        saved, done = restore(root, True)
        # A completed archive is immutable. It can be inspected after an upgrade
        # without rewriting old reports or mixing different controller versions.
        if (
            args.resume
            and saved["method"] == expected
            and saved["jobs"] == cfg["jobs"]
            and saved.get("source_sha") == cfg.get("source_sha")
            and len(done) == len(cfg["jobs"])
            and all(r["status"] == "ok" for r in done.values())
            and (root / "comparison.csv").is_file()
            and (root / "comparison.md").is_file()
        ):
            report(saved, done)
            print(root / "comparison.md")
            return
        if saved != cfg:
            raise ValueError("Changed source, code or settings. Choose a fresh --output.")
        sha = digest(root / "config.json")
        import warp as wp

        with wp.ScopedDevice(args.device):
            for index, j in enumerate(cfg["jobs"], 1):
                if done.get(trial_key(j), {}).get("status") == "ok":
                    continue
                level = f" mu={j['mu']:.1f}" if "mu" in j else ""
                print(f"Running {index}/{len(cfg['jobs'])} {j['case']} {j['fingers']}f{level}", flush=True)
                folder = Path(mkdtemp(prefix="pair_", dir=root))
                checksum = None
                try:
                    result = run_pair(j, folder, **options)
                    checksum = digest(folder / "batch.npz")
                except Exception as exc:  # noqa: BLE001 - independent per-pair error log
                    (folder / "error.log").write_text(traceback.format_exc())
                    result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
                    print(result["error"], flush=True)
                result["work"] = folder.name
                p = trial_path(root, j)
                p.parent.mkdir(parents=True, exist_ok=True)
                checkpoint(
                    p,
                    {
                        "case": j["case"],
                        "fingers": j["fingers"],
                        **({"mu": j["mu"]} if "mu" in j else {}),
                        "config": sha,
                        "result": result,
                        "trace_sha": checksum,
                    },
                )
                done[trial_key(j)] = result
                # Checkpoint each pair, but avoid rebuilding 5,344 CSV rows on every GPU call.
                if not args.friction_all or index == 4 or index % 100 == 0:
                    report(cfg, done, write=True)
        report(cfg, done, write=True)
        if any(r["status"] == "error" for r in done.values()):
            raise SystemExit("Inspect comparison.csv and error.log, then use --resume")
        print(root / "comparison.md")
