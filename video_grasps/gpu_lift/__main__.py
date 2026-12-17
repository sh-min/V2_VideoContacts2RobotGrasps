"""Paired native and CUDA lift runs on the 12 archived scenes or frozen Stage 1 sets."""

import argparse
from collections import Counter
from copy import copy
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter

from ..compare.full import checkpoint, read
from ..compare.prepare import CASES
from ..files import digest
from .pilot import load_case
from .force_qp import DAMPING_ARMS, PRELOAD_ARMS
from .report import write_report
from .runner import batched, dot_pair, evaluate


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("smoke", "pilot", "frozen"))
    p.add_argument("--input", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--cases", nargs="+", help="pilot: apple lemon cactus2, frozen: object/episode")
    p.add_argument("--fingers", type=int, choices=range(2, 6), nargs="+", default=[2, 3, 4, 5])
    p.add_argument("--stage", choices=("dot", "hand", "both"), default="both")
    p.add_argument("--device", default="cuda:0")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument(
        "--hybrid", action="store_true", help="Batch frozen DOTs on GPU, run hands on CPU workers"
    )
    p.add_argument("--workers", type=int, default=4, help="CPU hand workers for --hybrid")
    p.add_argument(
        "--hrdex-mass", action="store_true", help="Use reported HRDexDB masses on the matched frozen subset"
    )
    p.add_argument(
        "--force-qp", action="store_true", help="Compare C (120 g) and D (published mass) force plans"
    )
    p.add_argument("--preload", action="store_true", help="Run only E against archived C/D results")
    p.add_argument("--damping", action="store_true", help="Compare normal damping after launch against saved E")
    p.add_argument("--arms", nargs="+", choices=tuple(DAMPING_ARMS), help="Damping arms, default G F H")
    p.add_argument("--preload-baseline", type=Path, help="Saved E root (default runs/gpu_force_qp_preload)")
    p.add_argument("--preload-n", type=float, help="Common soft target per DOT in E (default 1 N)")
    p.add_argument("--qp-baseline", type=Path, help="C/D run used by E (default runs/gpu_force_qp)")
    modes.add_argument("--gpu-only", action="store_true", help="Skip the serial CPU reference timing")
    p.add_argument(
        "--no-settle",
        action="store_true",
        help="Frozen only: start every rollout at the Stage 1 reference pose without waiting for rest",
    )
    p.add_argument("--plan", action="store_true", help="Check inputs without integration")
    p.add_argument(
        "--resume", action="store_true", help="Skip completed pairs, retry errors in fresh folders"
    )
    p.add_argument("--verbose", action="store_true", help="Log Warp compilation details")
    a = p.parse_args(argv)
    if a.damping:
        if not a.force_qp or a.preload:
            p.error("Use bash run_gpu.sh damping separately from preload")
        a.arms = a.arms or list(DAMPING_ARMS)
        if len(a.arms) != len(set(a.arms)):
            p.error("Repeated damping arm")
        a.preload_baseline = (a.preload_baseline or Path("runs/gpu_force_qp_preload")).resolve()
    elif a.arms or a.preload_baseline:
        p.error("--arms and --preload-baseline require damping")
    if a.preload:
        from .force_qp import check_preload

        if not a.force_qp:
            p.error("--preload requires --force-qp")
        if a.preload_n is None:
            a.preload_n = 1.0
        try:
            check_preload(a.preload_n)
        except ValueError as exc:
            p.error(str(exc))
        a.qp_baseline = (a.qp_baseline or Path("runs/gpu_force_qp")).resolve()
    elif a.preload_n is not None or a.qp_baseline is not None:
        p.error("Use bash run_gpu.sh preload to set --preload-n or --qp-baseline")
    if a.force_qp and not a.hrdex_mass:
        p.error("Use bash run_gpu.sh qp with the no-settle hybrid mass comparison")
    if a.hrdex_mass and not (a.no_settle and a.hybrid):
        p.error("Use bash run_gpu.sh mass for the no-settle hybrid mass comparison")
    if a.no_settle and a.mode != "frozen":
        p.error("--no-settle requires frozen Stage 1 inputs")
    if a.workers < 1 or (a.hybrid and (a.mode != "frozen" or a.stage != "both")):
        p.error("--hybrid requires frozen --stage both and positive worker count")
    if a.mode == "frozen" and a.stage == "hand":
        p.error("Frozen cases need a force reference. Use --stage both")
    if a.mode == "smoke" and (
        a.plan or a.resume or a.gpu_only or a.cases or a.input or a.output or a.stage != "both"
    ):
        p.error("smoke is a temporary two-load cube check")
    if len(set(a.fingers)) != len(a.fingers):
        p.error("Repeated finger count")
    if a.mode == "pilot":
        a.cases = a.cases or list(CASES)
        if len(set(a.cases)) != len(a.cases) or not set(a.cases) <= CASES.keys():
            p.error("Choose each of apple, lemon, cactus2 at most once")
    src = "runs/dot_stage1_all" if a.mode == "frozen" else "runs/timestep_check/inputs"
    a.input = (a.input or Path(src)).resolve()
    suffix = "_hybrid" if a.hybrid else "_only" if a.gpu_only else ""
    if a.no_settle:
        suffix += "_no_settle"
    if a.hrdex_mass:
        suffix += "_hrdex_mass"
    default = "gpu_force_qp" if a.force_qp else f"gpu_{a.mode}_{a.stage}{suffix}"
    if a.preload:
        default += "_preload"
    if a.damping:
        default += "_damping"
        if a.arms != list(DAMPING_ARMS):
            default += "_" + "".join(a.arms)
    a.output = (a.output or Path("runs", default)).resolve()
    if a.output.is_relative_to(a.input):
        p.error("Use a fresh output directory outside the input")
    return a


def hardware(args):
    import warp as wp

    packages = {p: version(p) for p in ("mujoco", "mujoco-warp", "warp-lang", "numpy", "scipy")}
    required = {"mujoco": "3.3.7", "mujoco-warp": "0.0.2", "warp-lang": "1.11.0"}
    if not required.items() <= packages.items():
        raise ValueError(f"Expected {required}, found {packages}")
    wp.config.quiet = not args.verbose
    wp.init()
    dev = wp.get_device(args.device)
    if not dev.is_cuda:
        raise ValueError("CUDA device required")
    print(f"{dev.name} ({dev}) | {packages}")
    return {"packages": packages, "device": str(dev), "gpu": dev.name}


def smoke(args):
    from .synthetic import cube

    with TemporaryDirectory() as temp:
        root = Path(temp)
        case = cube(root / "input")
        row = {}
        dot_pair(case, root / "output", args, row)
        if (
            row["trial_agreement"] != 2
            or row["cpu_selected"] != 1
            or not row["dot_gpu"]
            or row["gpu_selected"] != 1
        ):
            raise RuntimeError(f"Cube mismatch: {row}")
        print(f"Cube passed: {row}")


def config(args, pairs, info):
    source = Path(__file__).resolve().parents[1]
    code = {str(p.relative_to(source)): digest(p) for p in sorted(source.rglob("*.py"))}
    if args.mode == "frozen":
        inputs = {"completed.json": digest(args.input / "completed.json")}
        if args.stage != "dot" and 2 in args.fingers:
            linkage = Path("runs/timestep_check/inputs/native_linkage_table.npz")
            expected = read(args.input / "config.json").get("linkage_sha256")
            if not linkage.exists() or digest(linkage) != expected:
                raise ValueError(f"Expected the Stage 1 Robotiq calibration in {linkage}")
    else:
        keys = ("scene.xml", "fit.npz", "targets.npz", "dot/summary.json", "dot/episode.npz", "search.json")
        paths = [f"{name}/{n}f/{file}" for name, n in pairs for file in keys]
        inputs = {key: digest(args.input / key) for key in paths + ["native_linkage_table.npz"]}
    spec = dict(
        **info,
        mode=args.mode,
        stage=args.stage,
        hybrid=args.hybrid,
        gpu_only=args.gpu_only,
        input=str(args.input),
        alpha=0.25,
        hand_substeps=8,
        pairs=[list(p) for p in pairs],
        code=code,
        inputs=inputs,
    )
    if args.mode == "frozen":
        spec["initial_pose"] = "stage1_reference" if args.no_settle else "settled"
    return spec


def before_mass(spec):
    """Allow previous fixed-mass checkpoints only for this exact opt-in extension."""
    upgrade = read(Path(__file__).with_name("object_batch_upgrade.json"))
    spec = before_qp(spec)
    if "mass_source" not in spec and upgrade["mass"].items() <= spec["code"].items():
        code = {k: v for k, v in spec["code"].items() if k not in upgrade["mass"]}
        return dict(spec, code={**code, **upgrade["pre_mass"]})
    return spec


def before_mesh(spec):
    """Preserve legacy single-hull runs across the isolated mesh extension."""
    upgrade = read(Path(__file__).with_name("object_batch_upgrade.json"))
    if spec.get("arm") != "I" and upgrade["mesh"].items() <= spec["code"].items():
        code = {k: v for k, v in spec["code"].items() if k not in upgrade["mesh"]}
        return dict(spec, code={**code, **upgrade["pre_mesh"]})
    return spec


def before_damping(spec):
    """Recognize the exact previous code only for unchanged absolute damping."""
    upgrade = read(Path(__file__).with_name("object_batch_upgrade.json"))
    spec = before_mesh(spec)
    if "damping" not in spec.get("force_qp", {}) and upgrade["damping"].items() <= spec["code"].items():
        code = {k: v for k, v in spec["code"].items() if k not in upgrade["damping"]}
        return dict(spec, code={**code, **upgrade["pre_damping"]})
    return spec


def before_preload(spec):
    """Only the original runners can resume checkpoints from before arm E."""
    upgrade = read(Path(__file__).with_name("object_batch_upgrade.json"))
    spec = before_damping(spec)
    if "preload_n" not in spec.get("force_qp", {}) and upgrade["preload"].items() <= spec["code"].items():
        return dict(spec, code={**spec["code"], **upgrade["pre_preload"]})
    return spec


def before_qp(spec):
    """Only match unchanged legacy paths across the opt-in paired QP extension."""
    upgrade = read(Path(__file__).with_name("object_batch_upgrade.json"))
    spec = before_preload(spec)
    if "force_qp" not in spec and upgrade["qp"].items() <= spec["code"].items():
        code = {k: v for k, v in spec["code"].items() if k not in upgrade["qp"]}
        return dict(spec, code={**code, **upgrade["pre_qp"]})
    return spec


def before_timing(spec):
    """Match only the exact opt-in timing revision for older fixed-time runs."""
    upgrade = read(Path(__file__).with_name("object_batch_upgrade.json"))
    if upgrade["timing"].items() <= spec["code"].items():
        code = {k: v for k, v in spec["code"].items() if k not in upgrade["timing"]}
        return dict(spec, code={**code, **upgrade["pre_timing"]})
    return spec


def resume_config(root, spec, *, check_only):
    """Older frozen runs always used settling. Never share results across initial poses."""
    path = root / "config.json"
    saved = read(path)
    if saved in (spec, before_mesh(spec), before_damping(spec), before_preload(spec), before_qp(spec)):
        return
    if "force_qp" in spec:
        raise ValueError("Different QP configuration, inputs, code or device. Use a fresh --output.")
    upgrade = read(Path(__file__).with_name("object_batch_upgrade.json"))
    pre_mass = before_mass(spec)
    if saved == pre_mass:
        return
    legacy = before_timing(pre_mass).copy()
    if saved == legacy:
        return
    # The tracking runner writes to a separate output. Only recognize the exact
    # source transition where the non-tracking controller is unchanged.
    if upgrade["tracking"].items() <= legacy["code"].items():
        code = {k: v for k, v in legacy["code"].items() if k not in upgrade["tracking"]}
        legacy["code"] = {**code, **upgrade["pre_tracking"]}
    if saved == legacy:
        backup = root / "config.before_tracking.json"
    else:
        code = legacy["code"]
        if (
            legacy.pop("initial_pose", "settled") != "settled"
            or not upgrade["after"].items() <= code.items()
        ):
            raise ValueError("Resume configuration, inputs, device or code differ. Use a fresh --output.")
        if saved == dict(legacy, code={**code, **upgrade["batched"]}):
            backup = root / "config.before_no_settle.json"
        elif saved == dict(legacy, code={**code, **upgrade["before"]}):
            backup = root / "config.before_object_batches.json"
        else:
            raise ValueError("Resume configuration, inputs, device or code differ. Use a fresh --output.")
    if backup.exists() and read(backup) != saved:
        raise ValueError(f"Conflicting configuration backup: {backup}")
    print("Recognized the previous runner. Existing pair results remain valid.")
    if not check_only:
        if not backup.exists():
            checkpoint(backup, saved)
        checkpoint(path, spec)


def completed_pairs(root, pairs):
    done = {}
    for name, n in pairs:
        path = root / "pairs" / name / f"{n}f.json"
        if path.exists():
            row = read(path)
            if (row["case"], row["fingers"]) != (name, n):
                raise ValueError(f"Mismatched checkpoint {path}")
            if not (row.get("dot_error") or row.get("hand_error")):
                done[name, n] = row
    return done


def run(args):
    info = hardware(args)
    if args.mode == "smoke":
        return smoke(args)
    frozen = args.mode == "frozen"
    if frozen:
        from .frozen import frozen_plan

        pairs = frozen_plan(args.input, args.cases, args.fingers)
    else:
        pairs = [(name, n) for name in args.cases for n in args.fingers]
    comparison = None
    if args.damping:
        from .damping import DampingStudy

        comparison = DampingStudy(args, pairs)
        pairs = comparison.pairs
    elif args.force_qp:
        from .qp_study import ForceStudy

        comparison = ForceStudy(args, pairs)
        pairs = comparison.pairs
    elif args.hrdex_mass:
        from .mass import MassComparison

        comparison = MassComparison(args, pairs)
        pairs = comparison.pairs
    spec = config(args, pairs, info)
    if comparison is not None:
        spec["mass_source"] = comparison.metadata
    if args.force_qp:
        spec["force_qp"] = comparison.settings
    root = args.output
    print(f"{args.mode} / {args.stage} | {len(pairs)} pairs | {root}")
    if frozen:
        print(
            "Stage 1 reference pose | no pre-lift rest check"
            if args.no_settle
            else "Settled pose | pre-lift rest check enabled"
        )
    if args.resume:
        resume_config(root, spec, check_only=args.plan)
    elif not args.plan:
        if root.exists():
            raise FileExistsError(f"{root} exists. Use --resume or a fresh --output.")
        root.mkdir(parents=True)
        checkpoint(root / "config.json", spec)

    arms = comparison.run_arms if args.force_qp else (None,)
    records = {}
    for arm in arms:
        folder = root / arm if arm else root
        records[arm] = completed_pairs(folder, pairs) if args.resume else {}
        if arm:
            comparison.register(arm, records[arm])
        elif comparison is not None:
            comparison.validate_resume(records[arm])

    errors = 0
    for arm in arms:
        group = copy(args)
        if arm:
            group.output = root / arm
            if args.damping:
                group.normal_damping = DAMPING_ARMS[arm]
            if not args.plan:
                group.output.mkdir(exist_ok=True)
            print(f"QP {arm} | {group.output}")
        errors += run_group(group, pairs, records[arm], comparison, arm)
    if not args.plan:
        if comparison is not None:
            print(root / ("comparison.md" if args.force_qp else "mass_comparison.md"))
        if errors:
            raise SystemExit(f"Errors or missing: {errors}. Inspect logs and --resume.")


def run_group(args, pairs, done, comparison, arm, *, prepare=None):
    from .frozen import iter_frozen, pending_recordings

    root = args.output
    frozen = args.mode == "frozen"
    todo = [key for key in pairs if key not in done]
    print(f"{len(done)}/{len(pairs)} complete | {len(todo)} remaining")
    batch_objects = frozen and (args.gpu_only or args.hybrid)
    if frozen:
        remaining = pending_recordings(todo, by_object=batch_objects)
        if batch_objects and todo:
            groups = Counter((name.partition("/")[0], n) for name, n in todo)
            objects = len({obj for obj, _ in groups})
            print(
                f"{len(remaining)} recordings / {objects} objects | {len(groups)} object-hand groups "
                f"({min(groups.values())}-{max(groups.values())} recordings each, before pose checks)"
            )
    if args.plan:
        if not frozen:
            trials = sum(len(load_case(args.input, *pair).loads) for pair in pairs)
            print(f"Verified {trials} stored load commands")
        return 0
    counts = Counter(n for _, n in pairs)

    def publish():
        rows = [done[key] for key in pairs if key in done]
        write_report(
            root,
            rows,
            planned=len(pairs),
            hands=counts,
            gpu_only=args.gpu_only,
            frozen=frozen,
            hybrid=args.hybrid,
            no_settle=args.no_settle,
        )
        if comparison is not None:
            comparison.publish(root, done)

    if todo:
        print("CUDA kernel compilation may take minutes on first use.")
        attempt = Path(mkdtemp(prefix="batch_", dir=root))
        if prepare is not None:
            stream = prepare(attempt, remaining, set(todo))
        elif frozen:
            stream = iter_frozen(
                args.input,
                attempt,
                remaining,
                args.fingers,
                pending=set(todo),
                no_settle=args.no_settle,
                **({"masses": comparison.masses} if comparison is not None else {}),
                **({"qp_arm": arm} if arm else {}),
                **({"preload_n": comparison.settings["preload_n"]} if arm in PRELOAD_ARMS else {}),
            )
        else:
            stream = ((name, n, load_case(args.input, name, n), "ready") for name, n in todo)
        if batch_objects:
            results = batched(stream, attempt, args)
        else:
            results = (evaluate(item, attempt, args) for item in stream)
        start = perf_counter()
        for row in results:
            name, n = row["case"], row["fingers"]
            if arm:
                comparison.validate(arm, (name, n), row)
            path = root / "pairs" / name / f"{n}f.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint(path, row)
            done[name, n] = row
            if len(done) <= 12 or len(done) % 8 == 0 or row.get("dot_error") or row.get("hand_error"):
                publish()
            print(
                f"[{len(done)}/{len(pairs)}] {name} {n}f {row['status']} DOT CPU/GPU {row.get('dot_cpu')}/{row.get('dot_gpu')} | "
                f"hand CPU/GPU {row.get('hand_cpu')}/{row.get('hand_gpu')} | {row['elapsed_s']:.2f}s"
            )
        duration = perf_counter() - start
        checkpoint(
            attempt / "timing.json",
            {"wall_s": duration, "planned": len(todo), "workers": args.workers if args.hybrid else 1},
        )
        print(f"Elapsed {duration:.2f}s for {len(todo)} pairs")
    publish()
    errors = sum(bool(r.get("dot_error") or r.get("hand_error")) for r in done.values())
    print(root / "report.md")
    return errors + len(pairs) - len(done)


if __name__ == "__main__":
    run(arguments())
