"""Paired native and CUDA lift runs on the 12 archived scenes or frozen Stage 1 sets."""

import argparse
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter

from ..compare.full import checkpoint, read
from ..compare.prepare import CASES
from ..files import digest
from .pilot import load_case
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
    a.output = (a.output or Path(f"runs/gpu_{a.mode}_{a.stage}{suffix}")).resolve()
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
    if "mass_source" not in spec and upgrade["mass"].items() <= spec["code"].items():
        code = {k: v for k, v in spec["code"].items() if k not in upgrade["mass"]}
        return dict(spec, code={**code, **upgrade["pre_mass"]})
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
    if saved == spec:
        return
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
        from .frozen import frozen_plan, iter_frozen, pending_recordings

        pairs = frozen_plan(args.input, args.cases, args.fingers)
    else:
        pairs = [(name, n) for name in args.cases for n in args.fingers]
    comparison = None
    if args.hrdex_mass:
        from .mass import MassComparison

        comparison = MassComparison(args, pairs)
        pairs = comparison.pairs
    spec = config(args, pairs, info)
    if comparison is not None:
        spec["mass_source"] = comparison.metadata
    root = args.output
    print(f"{args.mode} / {args.stage} | {len(pairs)} pairs | {root}")
    if frozen:
        print(
            "Stage 1 reference pose | no pre-lift rest check"
            if args.no_settle
            else "Settled pose | pre-lift rest check enabled"
        )
    done = {}
    if args.resume:
        resume_config(root, spec, check_only=args.plan)
        done = completed_pairs(root, pairs)
        if comparison is not None:
            comparison.validate_resume(done)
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
        return

    if not args.resume:
        if root.exists():
            raise FileExistsError(f"{root} exists. Use --resume or a fresh --output.")
        root.mkdir(parents=True)
        checkpoint(root / "config.json", spec)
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
        if frozen:
            stream = iter_frozen(
                args.input,
                attempt,
                remaining,
                args.fingers,
                pending=set(todo),
                no_settle=args.no_settle,
                **({"masses": comparison.masses} if comparison is not None else {}),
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
    if comparison is not None:
        print(root / "mass_comparison.md")
    if errors or len(done) != len(pairs):
        raise SystemExit(f"Errors: {errors}, missing: {len(pairs) - len(done)}. Inspect logs and --resume.")


if __name__ == "__main__":
    run(arguments())
