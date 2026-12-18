"""Replay a frozen free-object prefix and regenerate targets only from D's inputs."""

from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.approach_dots import lift, study
from experiments.approach_dots.cohort import key
from experiments.reachable_dots import study as base
from video_grasps.compare.full import read
from video_grasps.files import digest

from .generate import generate


def restore(scene, job):
    path = Path(job["prefix"])
    if digest(path) != job["prefix_sha256"]:
        raise ValueError("Changed D prefix")
    with np.load(path, allow_pickle=False) as saved:
        if not np.array_equal(saved["original_pose"], scene.demo.pose) or job["case"] != scene.item["case"]:
            raise ValueError("Mismatched recording or starting pose")
        identity = (job["case"], scene.audit["physical_object_sha256"], scene.demo.pose.tobytes())
        cache = {identity: (saved["free_state"], saved["free_warmstart"])}
    return lift.settled_scene(scene, cache)


def evaluate(root, job, arm, sha, scene, state, config, device):
    path = base.folder(root / arm, job)
    if path.exists():
        # The parent validated this placement on resume. Only the lift is missing.
        row = read(path / "result.json")["row"]
        with np.load(path / "after.npz", allow_pickle=False) as data:
            targets = dict(data)
    else:
        start = perf_counter()
        selection, targets, path_data = generate(scene, config, arm, device)
        row = study._save_placement(path, job, sha, selection, targets, path_data, perf_counter() - start)
    if row["placed"]:
        row.update(study._save_lift(path, scene, targets, state))
    return row


def recording(root, tasks, sha, source_sha, device, verbose):
    import warp as wp

    wp.config.quiet = not verbose
    wp.init()
    source = base.SOURCE
    config_path = source / "sites/config.json"
    if digest(config_path) != source_sha:
        raise ValueError("Changed scene settings")
    config = read(config_path)
    results = {}
    with wp.ScopedDevice(device):
        for job, arms in tasks:
            try:
                if digest(source / "I/pairs" / f"{key(job)}.json") != job["record"]:
                    raise ValueError("Changed recording")
                original = base.load_scene(source, job["case"], job["fingers"], config)
                scene, state = restore(original, job)
            except Exception:  # noqa: BLE001 - record a retryable input failure for each arm.
                results.update(study._fail(root, job, arm) for arm in arms)
                continue
            for arm in arms:
                try:
                    row = evaluate(root, job, arm, sha, scene, state, config, device)
                    study.error_path(root, job, arm).unlink(missing_ok=True)
                    results[arm, key(job)] = row
                except Exception:  # noqa: BLE001 - preserve the traceback for a single retryable failure.
                    results.update([study._fail(root, job, arm)])
    return results
