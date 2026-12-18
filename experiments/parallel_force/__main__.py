"""Resume the pinned A/C study with one GPU batch per placement."""

import argparse
import fcntl
import multiprocessing as mp
import signal
import traceback
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic

import numpy as np

from experiments.online_force import full_friction, study
from experiments.online_force.design import VERTICAL_AC
from video_grasps.compare.full import checkpoint, read
from video_grasps.files import digest, save_npz


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=study.FULL_OUTPUT)
    p.add_argument(
        "--batch-size", type=int, choices=range(1, 5), default=4, help="Friction levels per GPU launch"
    )
    p.add_argument(
        "--workers", type=int, choices=range(1, 5), default=4, help="CPU workers for the original QP"
    )
    p.add_argument(
        "--retry-errors", action="store_true", help="Re-evaluate recorded errors as well as pending pairs"
    )
    mode = p.add_mutually_exclusive_group(required=True)
    for flag in ("plan", "status", "resume"):
        mode.add_argument("--" + flag, action="store_true")
    opts = p.parse_args(argv)
    opts.output = opts.output.resolve()
    return opts


def pending(jobs, done, size, retry):
    for _, group in groupby(jobs, study.key):
        waiting = []
        for j in group:
            row = done.get(study.trial_key(j))
            if row is None or (retry and row["status"] == "error"):
                waiting.append(j)
        for i in range(0, len(waiting), size):
            yield waiting[i : i + size]


def evaluate(case, mu, batch):
    if isinstance(batch, Exception):
        raise batch
    if batch["arms"].tolist() != ["A", "C"] or batch["lift"][0] != batch["lift"][1]:
        raise ValueError("Different A/C launch states")
    weight = float(batch["weight_n"])
    if not np.isclose(weight, case.report["weight_n"], rtol=1e-8, atol=0):
        raise ValueError("Changed object weight")
    if float(batch["dot_object_mu"]) != mu or not np.all(
        batch["dot_object_pair_friction"][:, :2] == np.float32(mu)
    ):
        raise ValueError("Mismatched friction level")
    row = {
        "status": "ok",
        "normal_budget_n": float(case.loads.sum()),
        "qp_count": len(batch.get("C_qp_first_tick", [])),
    }
    for i, arm in enumerate(VERTICAL_AC):
        row.update({arm.tag + "_" + k: v for k, v in study.metrics(batch, i, weight).items()})
    if batch["lift"][0]:
        study.check_targets(batch, row, arms=VERTICAL_AC)
    return row


def store_pair(root, job, case, batch, levels, config_sha, driver_sha):
    folder = Path(mkdtemp(prefix="pair_", dir=root))
    trace_sha = None
    try:
        row = evaluate(case, job["mu"], batch)
    except (RuntimeError, ValueError, ArithmeticError) as exc:
        (folder / "error.log").write_text(traceback.format_exc())
        row = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        print(f"{study.trial_key(job)} {row['error']}", flush=True)
    else:
        save_npz(folder / "batch.npz", batch)
        trace_sha = digest(folder / "batch.npz")
    row.update(work=folder.name, parallel_sha=driver_sha, gpu_levels=",".join(map(str, levels)))
    path = study.trial_path(root, job)
    path.parent.mkdir(exist_ok=True, parents=True)
    checkpoint(
        path,
        {
            "case": job["case"],
            "fingers": job["fingers"],
            "mu": job["mu"],
            "config": config_sha,
            "result": row,
            "trace_sha": trace_sha,
        },
    )
    return row


def run_group(root, group, pool, config_sha, driver_sha):
    from .batch import rollout

    j = group[0]
    prepared = study.SOURCE / j["folder"]
    if digest(prepared / "selection.json") != j["selection_sha"]:
        raise ValueError("Frozen G inputs changed")
    case = study.load_prepared(prepared, *study.key(j))
    levels = [job["mu"] for job in group]
    batches = rollout(case, levels, pool)
    rows = {}
    for job, batch in zip(group, batches, strict=True):
        rows[study.trial_key(job)] = store_pair(root, job, case, batch, levels, config_sha, driver_sha)
    return rows


def verify(root, opts):
    cfg, done = study.restore(root, True)
    if cfg["method"] != study.FULL_METHOD:
        raise ValueError("Expected an existing full friction study")
    # Recompute all pinned input, controller, code and hardware checks before resuming.
    args = study.arguments(
        ["--friction-all", "--output", str(root), "--device", cfg["hardware"]["device"], "--resume"]
    )
    if study.plan(args) != cfg:
        raise ValueError("Original study code, hardware or inputs changed")
    driver = {
        "config": digest(root / "config.json"),
        "code": {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
    }
    manifest = root / "parallel_config.json"
    if manifest.exists():
        if read(manifest) != driver:
            raise ValueError("Parallel driver changed since the previous batch")
        sha = digest(manifest)
        if any(row.get("parallel_sha", sha) != sha for row in done.values()):
            raise ValueError("Incompatible parallel checkpoint")
    elif any("parallel_sha" in row for row in done.values()):
        raise ValueError("Missing parallel driver manifest")
    queue = list(pending(cfg["jobs"], done, opts.batch_size, opts.retry_errors))
    print(
        f"{len(done)} existing records | {sum(map(len, queue))} pairs pending or selected for retry | "
        f"{len(queue)} batches | up to {opts.batch_size * 2} GPU worlds | {opts.workers} QP workers",
        flush=True,
    )
    return cfg, done, queue, driver


def resume(opts):
    import warp as wp

    root = opts.output
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(
                "기존 실험이 실행 중입니다. 해당 터미널에서 Ctrl+C로 중단한 뒤 재개하세요."
            ) from None
        cfg, done, queue, driver = verify(root, opts)
        if not queue:
            full_friction.summarize(root, cfg, done, write=True)
            return
        manifest = root / "parallel_config.json"
        if not manifest.exists():
            checkpoint(manifest, driver)
        driver_sha = digest(manifest)
        start = monotonic()
        processed = 0
        with (
            wp.ScopedDevice(cfg["hardware"]["device"]),
            ProcessPoolExecutor(
                max_workers=opts.workers,
                mp_context=mp.get_context("spawn"),
                initializer=signal.signal,
                initargs=(signal.SIGINT, signal.SIG_IGN),
            ) as pool,
        ):
            for index, group in enumerate(queue, 1):
                rows = run_group(root, group, pool, driver["config"], driver_sha)
                done.update(rows)
                processed += len(rows)
                elapsed = monotonic() - start
                print(
                    f"{index}/{len(queue)} batches | {study.key(group[0])} | {len(group)} pairs | "
                    f"{processed * 60 / elapsed:.1f} pairs/min | {len(done)}/{len(cfg['jobs'])} recorded",
                    flush=True,
                )
                if index == 1 or index % 25 == 0:
                    full_friction.summarize(root, cfg, done, write=True)
        full_friction.summarize(root, cfg, done, write=True)
        print(root / "comparison.md")
        if any(r["status"] == "error" for r in done.values()):
            print("Some recorded errors remain. See comparison.csv and the corresponding error.log files.")


def main():
    opts = arguments()
    root = opts.output
    if not (root / "config.json").is_file() or read(root / "config.json").get("method") != study.FULL_METHOD:
        raise SystemExit("Expected an existing --friction-all output directory")
    if opts.status:
        cfg, done = study.restore(root, False)
        full_friction.summarize(root, cfg, done)
    elif opts.plan:
        verify(root, opts)
    else:
        try:
            resume(opts)
        except KeyboardInterrupt:
            raise SystemExit("Interrupted. All committed pairs will be reused on --resume.") from None


if __name__ == "__main__":
    main()
