"""Compare F and G on the same recordings, allowing G to select different surface contacts."""

import argparse
import fcntl
import shutil
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from experiments.reachable_dots import study as base
from experiments.workspace_dots import study as workspace
from video_grasps.compare.full import checkpoint, read
from video_grasps.files import digest

METHOD = "surface_workspace_FG"
RUNS = workspace.RUNS
REFERENCE = RUNS / "workspace_dots_CDEF_failures"
SAMPLES = 4096


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=base.SOURCE)
    parser.add_argument("--baseline", type=Path, default=base.OUTPUT)
    parser.add_argument("--reference-c", type=Path, default=workspace.REFERENCE)
    parser.add_argument("--reference-f", type=Path, default=REFERENCE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cohort", choices=("all", "failures"), default="all")
    parser.add_argument("--cases", nargs="+", help="Recording IDs, e.g. banana/0")
    parser.add_argument("--fingers", nargs="+", type=int, choices=range(2, 6))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--f-only", action="store_true", help="Stop after F. Resume without this flag to add G."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Validate the archives and print counts only")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("Use a positive worker count")
    if (args.cases or args.fingers) and not (args.output or args.plan):
        parser.error("Use a separate --output for a subset")
    args.output = (args.output or RUNS / f"{METHOD}_{args.cohort}").resolve()
    args.input, args.baseline, args.reference_c, args.reference_f = (
        p.resolve() for p in (args.input, args.baseline, args.reference_c, args.reference_f)
    )
    for path in (
        args.input,
        args.baseline,
        args.reference_c,
        args.reference_f,
        base.SOURCE,
        base.OUTPUT,
        workspace.REFERENCE,
        REFERENCE,
        RUNS / "projected_dots_C_all",
        RUNS / "workspace_dots_CDEF_all",
    ):
        if args.output.is_relative_to(path.resolve()) or path.resolve().is_relative_to(args.output):
            parser.error("Keep outputs separate from the frozen runs")
    return args


def plan(args):
    # Rebuild the unfiltered roster first. CDEF contains exactly B's failures.
    full = workspace.plan(
        argparse.Namespace(
            input=args.input,
            baseline=args.baseline,
            reference_c=args.reference_c,
            samples=SAMPLES,
            cohort="all",
            cases=None,
            fingers=None,
        )
    )
    failures = [j for j in full["jobs"] if not j["baseline"]["b_placed"]]
    expected = dict(full, cohort="failures", jobs=failures)
    src = args.reference_f
    if read(src / "config.json") != expected:
        raise ValueError("Frozen CDEF differs from the B failure roster, source or settings")
    sha = digest(src / "config.json")
    if read(src / "completed.json") != workspace._manifest(src, expected, sha):
        raise ValueError("Changed or incomplete CDEF run")
    _, missing = workspace._load(src, expected, sha)
    if missing:
        raise ValueError("Missing CDEF results")
    jobs = [
        j
        for j in (full["jobs"] if args.cohort == "all" else failures)
        if (not args.cases or j["case"] in args.cases) and (not args.fingers or j["fingers"] in args.fingers)
    ]
    if not jobs or set(args.cases or ()) - {j["case"] for j in jobs}:
        raise ValueError("No matching recording/hand pair for the requested cohort")
    for path in sorted(Path(__file__).parent.glob("*.py")):
        full["code"][str(path.relative_to(base.ROOT))] = digest(path)
    # --f-only changes which arms are scheduled now, never the experimental setup.
    return dict(
        full,
        method=METHOD,
        cohort=args.cohort,
        jobs=jobs,
        arms={"F": full["arms"]["F"], "G": {"steps": 120, "seed": "surface_workspace"}},
        reference_f=str(src),
        reference_f_manifest=digest(src / "completed.json"),
    )


def _copy_f(root, spec, sha):
    """Publish a local copy of each previously evaluated F payload, never a link."""
    source = Path(spec["reference_f"])
    manifest = source / "completed.json"
    if digest(manifest) != spec["reference_f_manifest"]:
        raise ValueError("Frozen CDEF manifest changed during planning")
    checksums = read(manifest)["results"]
    for job in spec["jobs"]:
        if job["baseline"]["b_placed"]:
            continue
        src, dest = (base.folder(p / "F", job) for p in (source, root))
        path = src / "result.json"
        if digest(path) != checksums[str(path.relative_to(source))]:
            raise ValueError(f"Frozen F result changed at {path}")
        expected = dict(read(path), config_sha256=sha)
        if dest.exists():
            if read(dest / "result.json") != expected:
                raise ValueError(f"F archive mismatch at {dest}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            staging = Path(tmp)
            for name, h in expected["files"].items():
                shutil.copyfile(src / name, staging / name)
                if digest(staging / name) != h:
                    raise ValueError(f"Frozen F payload changed at {src}")
            checkpoint(staging / "result.json", expected)
            staging.rename(dest)


def _trial(root, job, arms, sha, source, source_sha):
    """Share only the measured scene and model data, never F targets or outcomes."""
    n = job["fingers"]
    path = source / "sites/config.json"
    if digest(path) != source_sha or digest(source / "I/pairs" / job["case"] / f"{n}f.json") != job["record"]:
        raise ValueError("Changed recording or source settings during generation")
    config = read(path)
    scene = base.load_scene(source, job["case"], n, config)
    prior = base.prior_for(n, Path(config["reference"]) / "models" / f"fingerprints_{n}.npz")
    for arm in arms:
        if arm == "F":
            from experiments.workspace_dots.generate import generate as generate_f

            report, targets = generate_f(scene, prior, config, arm="F", samples=SAMPLES)
        else:
            from .generate import generate

            report, targets = generate(scene, prior, config)
        base.publish(base.folder(root / arm, job), dict(job, arm=arm), sha, report, targets)


def _load(root, spec, sha, arms):
    from .report import metrics

    records, todo = {}, []
    for job in spec["jobs"]:
        missing = []
        for arm in arms:
            row = base.cached(root / arm, dict(job, arm=arm), sha)
            if row is None:
                missing.append(arm)
                continue
            selection = read(base.folder(root / arm, job) / "selection.json")
            records[job["case"], job["fingers"], arm] = dict(row, **metrics(selection))
        if missing:
            todo.append((job, missing))
    return records, todo


def _log(root, job):
    return root / "errors" / job["case"] / f"{job['fingers']}f.log"


def _execute(args, spec, sha, todo):
    start = perf_counter()
    total = len(spec["jobs"])
    with ProcessPoolExecutor(
        max_workers=min(args.workers, len(todo)), mp_context=get_context("spawn")
    ) as pool:
        futures = {
            pool.submit(_trial, args.output, job, arms, sha, args.input, spec["source_config"]): (job, arms)
            for job, arms in todo
        }
        for i, future in enumerate(as_completed(futures), start=total - len(todo) + 1):
            job, arms = futures[future]
            log = _log(args.output, job)
            try:
                future.result()
            except Exception:  # noqa: BLE001 - Keep per-pair tracebacks for --resume.
                log.parent.mkdir(parents=True, exist_ok=True)
                log.write_text(traceback.format_exc())
                status = f"error {log}"
            else:
                log.unlink(missing_ok=True)
                status = "done"
            print(
                f"[{i}/{total}] {job['case']} {job['fingers']}f {''.join(arms)} "
                f"{status} | elapsed {perf_counter() - start:.1f}s"
            )


def _manifest(root, spec, sha, f_only):
    suffix = "_F" if f_only else ""
    arms = "F" if f_only else "FG"
    results = [base.folder(root / arm, j) / "result.json" for j in spec["jobs"] for arm in arms]
    return {
        "config": sha,
        "summary": digest(root / f"summary{suffix}.csv"),
        "comparisons": digest(root / f"comparisons{suffix}.csv"),
        "results": {str(p.relative_to(root)): digest(p) for p in results},
    }


def _run(args, spec):
    from .report import summarize, write_summary

    root = args.output
    sha = digest(root / "config.json")
    done = root / ("completed_F.json" if args.f_only else "completed.json")
    complete = done.exists()
    for f_only, path in ((True, root / "completed_F.json"), (False, root / "completed.json")):
        if path.exists() and read(path) != _manifest(root, spec, sha, f_only):
            raise ValueError("Changed or incomplete surface workspace run")
    if not args.status and not complete:
        _copy_f(root, spec, sha)
    arms = "F" if args.f_only else "FG"
    records, todo = _load(root, spec, sha, arms)
    if todo and complete:
        raise ValueError("Missing completed results")
    if not args.status and todo:
        pending = Counter(a for _, missing in todo for a in missing)
        print(f"Remaining computations | F {pending['F']} | G {pending['G']}")
        _execute(args, spec, sha, todo)
        records, todo = _load(root, spec, sha, arms)
    errors = [_log(root, j) for j, _ in todo if _log(root, j).exists()]
    summarize(root, spec, records, errors, f_only=args.f_only)
    if args.status or complete:
        return
    if todo:
        raise SystemExit(f"Incomplete arm results. Check {root / 'errors'} and resume with --resume")
    write_summary(root, spec, records, errors, f_only=args.f_only)
    checkpoint(done, _manifest(root, spec, sha, args.f_only))


def run(args):
    root = args.output
    config = root / "config.json"
    spec = read(config) if args.status else plan(args)
    if spec["method"] != METHOD:
        raise ValueError("Expected surface workspace F/G configuration")
    jobs = spec["jobs"]
    reused = sum(not j["baseline"]["b_placed"] for j in jobs)
    print(
        f"B placed {spec['baseline_placed']}/{spec['total_available']} | "
        f"{spec['cohort']} selected {len(jobs)}/{spec['total_available']} | "
        f"hands {dict(sorted(Counter(j['fingers'] for j in jobs).items()))}"
    )
    print(
        f"From frozen CDEF F {reused}/{len(jobs)} | study size beyond archive "
        f"F {len(jobs) - reused} G {0 if args.f_only else len(jobs)} | output {root}"
    )
    if args.plan:
        return
    if args.status:
        return _run(args, spec)
    if args.resume and (not config.is_file() or read(config) != spec):
        raise ValueError("Cannot resume with missing or changed cohort, code, inputs or settings")
    root.mkdir(parents=True, exist_ok=args.resume)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume:
            checkpoint(config, spec)
        _run(args, spec)
