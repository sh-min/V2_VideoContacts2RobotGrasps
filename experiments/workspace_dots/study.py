"""Matched DOT study on an identical roster and initial shortlist for C, D, E and F."""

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

import numpy as np

from experiments.projected_dots import study as projected
from experiments.reachable_dots import study as base
from video_grasps.compare.full import checkpoint, read
from video_grasps.files import digest

from . import ARMS, DEFAULT_SAMPLES

METHOD = "workspace_dots_CDEF"
RUNS = base.ROOT / "runs"
REFERENCE = RUNS / "projected_dots_C_failures"


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=base.SOURCE)
    parser.add_argument("--baseline", type=Path, default=base.OUTPUT)
    parser.add_argument("--reference-c", type=Path, default=REFERENCE)
    parser.add_argument("--cohort", choices=("failures", "all"), default="failures")
    parser.add_argument("--cases", nargs="+", help="Recording IDs, e.g. banana/0")
    parser.add_argument("--fingers", type=int, choices=range(2, 6), nargs="+")
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Check inputs and roster without running IK")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.samples < 64 or args.workers < 1:
        parser.error("Use at least 64 workspace samples and one worker")
    if (args.cases or args.fingers) and not (args.output or args.plan):
        parser.error("Use a separate --output for a subset")
    args.output = (args.output or RUNS / f"{METHOD}_{args.cohort}").resolve()
    args.input, args.baseline, args.reference_c = (
        p.resolve() for p in (args.input, args.baseline, args.reference_c)
    )
    for path in (
        args.input,
        args.baseline,
        args.reference_c,
        base.SOURCE,
        base.OUTPUT,
        REFERENCE,
        RUNS / "projected_dots_C_all",
    ):
        if args.output.is_relative_to(path.resolve()) or path.resolve().is_relative_to(args.output):
            parser.error("Keep outputs separate from G, B and C")
    return args


def plan(args):
    # Reconstruct C's exact failures manifest from the validated complete B
    # roster before filtering. Never select the C successes or failures alone.
    full = projected.plan(
        argparse.Namespace(
            input=args.input,
            baseline=args.baseline,
            branches=3,
            rounds=2,
            steps=40,
            cohort="all",
            cases=None,
            fingers=None,
        )
    )
    archived = [job for job in full["jobs"] if not job["baseline"]["b_placed"]]
    source = args.reference_c
    if read(source / "config.json") != dict(full, cohort="failures", jobs=archived):
        raise ValueError("Frozen C differs from the B failure roster, settings, inputs or code")
    c_sha = projected._completed(source, archived)
    for job in archived:
        base.cached(source, job, c_sha)
    jobs = [
        j
        for j in (archived if args.cohort == "failures" else full["jobs"])
        if (not args.cases or j["case"] in args.cases) and (not args.fingers or j["fingers"] in args.fingers)
    ]
    if not jobs or set(args.cases or ()) - {j["case"] for j in jobs}:
        raise ValueError("No matching recording/hand pair for the requested cohort")
    for path in sorted(Path(__file__).parent.glob("*.py")):
        full["code"][str(path.relative_to(base.ROOT))] = digest(path)
    del full["steps"]  # The budget is defined per arm.
    return dict(
        full,
        method=METHOD,
        arms=ARMS,
        samples=args.samples,
        cohort=args.cohort,
        jobs=jobs,
        reference_c=str(source),
        reference_manifest=digest(source / "completed.json"),
    )


def _copy_c(root, spec, sha):
    """Copy only the validated C payloads. No links into the frozen run."""
    source = Path(spec["reference_c"])
    manifest = source / "completed.json"
    if digest(manifest) != spec["reference_manifest"]:
        raise ValueError("Changed frozen C manifest")
    checksums = read(manifest)["pairs"]
    for job in spec["jobs"]:
        if job["baseline"]["b_placed"]:
            continue
        dest = base.folder(root / "C", job)
        src = base.folder(source, job)
        path = src / "result.json"
        if digest(path) != checksums[str(src.relative_to(source))]:
            raise ValueError(f"Changed frozen C result {path}")
        expected = dict(read(path), job=dict(job, arm="C"), config_sha256=sha)
        if dest.exists():
            if read(dest / "result.json") != expected:
                raise ValueError(f"Archive mismatch at {dest}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            staging = Path(tmp)
            for name, h in expected["files"].items():
                shutil.copyfile(src / name, staging / name)
                if digest(staging / name) != h:
                    raise ValueError(f"Changed frozen C payload at {src}")
            checkpoint(staging / "result.json", expected)
            staging.rename(dest)


def _initial(selection):
    return [
        (t["branch"], t["atlas_index"], t["points_object_m"])
        for t in selection["trials"]
        if t["stage"] == "initial"
    ]


def _match(reference, selection):
    before, after = _initial(reference), _initial(selection)
    if (
        len(before) != len(after)
        or (not before and reference["status"] != selection["status"])
        or any(
            a[:2] != b[:2]
            or np.shape(a[2]) != np.shape(b[2])
            or not np.allclose(a[2], b[2], atol=1e-10, rtol=0)
            for a, b in zip(before, after)
        )
    ):
        raise ValueError("Initial DOTs or atlas indices differ from C")


def _trial(root, job, arms, sha, source, source_sha, samples):
    """One recording/hand per worker task. Only the read-only scene is shared."""
    from .generate import generate

    n = job["fingers"]
    path = source / "sites/config.json"
    if digest(path) != source_sha or digest(source / "I/pairs" / job["case"] / f"{n}f.json") != job["record"]:
        raise ValueError("Changed recording or source settings during generation")
    config = read(path)
    scene = base.load_scene(source, job["case"], n, config)
    prior = base.prior_for(n, Path(config["reference"]) / "models" / f"fingerprints_{n}.npz")
    reference = None if "C" in arms else read(base.folder(root / "C", job) / "selection.json")
    for arm in arms:
        report, targets = generate(scene, prior, config, arm=arm, samples=samples)
        if arm == "C":
            reference = report
        else:
            _match(reference, report)
        base.publish(base.folder(root / arm, job), dict(job, arm=arm), sha, report, targets)


def _load(root, spec, sha, *, live=False):
    from .report import metrics

    records, todo = {}, []
    for job in spec["jobs"]:
        missing = []
        reference = None
        for arm in ARMS:
            row = base.cached(root / arm, dict(job, arm=arm), sha)
            if row is None:
                # A worker may publish subsequent arms while --status is
                # reading. Snapshot this recording at the first missing C.
                if live and arm == "C":
                    missing = list(ARMS)
                    break
                missing.append(arm)
                continue
            selection = read(base.folder(root / arm, job) / "selection.json")
            if arm == "C":
                reference = selection
            elif reference is None:
                raise ValueError("Missing paired C checkpoint")
            else:
                _match(reference, selection)
            records[job["case"], job["fingers"], arm] = dict(row, **metrics(selection))
        if missing:
            todo.append((job, missing))
    return records, todo


def _execute(args, spec, sha, todo):
    start = perf_counter()
    total = len(spec["jobs"])
    with ProcessPoolExecutor(
        max_workers=min(args.workers, len(todo)), mp_context=get_context("spawn")
    ) as pool:
        futures = {
            pool.submit(
                _trial, args.output, job, arms, sha, args.input, spec["source_config"], spec["samples"]
            ): (job, arms)
            for job, arms in todo
        }
        for i, future in enumerate(as_completed(futures), start=total - len(todo) + 1):
            job, arms = futures[future]
            name = f"{job['case']}/{job['fingers']}f"
            log = args.output / "errors" / f"{name}.log"
            try:
                future.result()
            except Exception:  # noqa: BLE001 - Keep the per-pair traceback for --resume.
                log.parent.mkdir(parents=True, exist_ok=True)
                log.write_text(traceback.format_exc())
                status = f"error {log}"
            else:
                log.unlink(missing_ok=True)
                status = "done"
            print(f"[{i}/{total}] {name} {''.join(arms)} {status} | elapsed {perf_counter() - start:.1f}s")


def _manifest(root, spec, sha):
    paths = [base.folder(root / arm, j) / "result.json" for j in spec["jobs"] for arm in ARMS]
    return {
        "config": sha,
        "summary": digest(root / "summary.csv"),
        "comparisons": digest(root / "comparisons.csv"),
        "results": {str(p.relative_to(root)): digest(p) for p in paths},
    }


def _run(args, spec):
    from .report import summarize, write_summary

    root = args.output
    sha = digest(root / "config.json")
    done = root / "completed.json"
    complete = done.exists()
    if not args.status and not complete:
        _copy_c(root, spec, sha)
    records, todo = _load(root, spec, sha, live=args.status and not complete)
    if complete:
        if todo or read(done) != _manifest(root, spec, sha):
            raise ValueError("Changed or incomplete CDEF study")
        return summarize(root, spec, records, [])
    if not args.status and todo:
        _execute(args, spec, sha, todo)
        records, todo = _load(root, spec, sha)
    errors = [p for j, _ in todo if (p := root / "errors" / j["case"] / f"{j['fingers']}f.log").exists()]
    summarize(root, spec, records, errors)
    if args.status:
        return
    if todo:
        raise SystemExit(f"Incomplete arm results. Check {root / 'errors'} and resume with --resume")
    write_summary(root, spec, records, errors)
    checkpoint(done, _manifest(root, spec, sha))


def run(args):
    root = args.output
    config = root / "config.json"
    spec = read(config) if args.status else plan(args)
    if spec["method"] != METHOD or spec["arms"] != ARMS:
        raise ValueError("Expected a CDEF workspace comparison")
    jobs = spec["jobs"]
    reused = sum(not j["baseline"]["b_placed"] for j in jobs)
    print(
        f"B placed {spec['baseline_placed']}/{spec['total_available']} | "
        f"{spec['cohort']} selected {len(jobs)}/{spec['total_available']} | "
        f"hands {dict(sorted(Counter(j['fingers'] for j in jobs).items()))}"
    )
    print(
        f"C reused {reused}/{len(jobs)} | new arm runs {len(ARMS) * len(jobs) - reused} | "
        f"samples {spec['samples']} | output {root}"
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
