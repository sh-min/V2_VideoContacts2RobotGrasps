"""Independent checkpoints for accepted placements and their Q15 simulations."""

import hashlib
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from experiments.reachable_dots import study as base
from video_grasps.compare.full import checkpoint, read
from video_grasps.files import digest, save_npz

from . import lift
from .cohort import key
from .generate import generate


def _save_placement(path, job, sha, report, targets, trajectory, seconds):
    placed = report["status"] == "placed"
    if placed != (trajectory is not None) or (placed and not report["approaches"][-1]["passed"]):
        raise ValueError("Expected a verified approach for every published DOT set")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        folder = Path(temp) / "placement"
        base.publish(folder, job, sha, report, targets)
        result = read(folder / "result.json")
        row = result["row"]
        row.update(
            arm=report["arm"],
            verified_sets=report.get("verified_sets", 0),
            has_pose=bool(report.get("verified_sets")),
            paths_tested=sum(a["tested"] for a in report["approaches"]),
            select_s=seconds,
        )
        row.update({k: v for k, v in report["candidates"].items() if not isinstance(v, (list, dict))})
        if placed:
            selected = report["trials"][report["selected_trial"]]
            row.update(
                direction=report["approaches"][-1]["direction"],
                video_cost=selected["video_cost"],
                **selected["predicted"],
            )
            save_npz(folder / "approach.npz", dict(trajectory, pose_sha256=result["files"]["pose.npz"]))
            result["files"]["approach.npz"] = digest(folder / "approach.npz")
        checkpoint(folder / "result.json", result)
        folder.rename(path)
    return row


def _save_lift(path, scene, targets, state):
    start = perf_counter()
    batch, metrics, qp = lift.run(scene, targets, state)
    metrics["lift_s"] = perf_counter() - start
    metrics["lift_status"] = metrics.pop("status")
    with TemporaryDirectory(dir=path) as temp:
        folder = Path(temp)
        save_npz(folder / "batch.npz", batch)
        checkpoint(folder / "qp.json", qp)
        files = {k: digest(folder / k) for k in ("batch.npz", "qp.json")}
        checkpoint(
            folder / "result.json",
            {"placement": digest(path / "result.json"), "files": files, "row": metrics},
        )
        folder.rename(path / "lift")
    return metrics


def _check(path, result, expected):
    if set(result["files"]) != expected or any(digest(path / k) != v for k, v in result["files"].items()):
        raise ValueError(f"Changed artifacts in {path}")


def cached(root, job, arm, sha):
    path = base.folder(root / arm, job)
    if not path.exists():
        return None
    record = read(path / "result.json")
    row = record["row"]
    if (
        record["job"] != job
        or record["config_sha256"] != sha
        or row["arm"] != arm
        or key(row) != key(job)
        or row["placed"] != (row["status"] == "placed")
    ):
        raise ValueError(f"Invalid checkpoint {path}")
    artifacts = {"after.npz", "pose.npz", "approach.npz"}
    expected = {"selection.json"} | (artifacts if row["placed"] else set())
    _check(path, record, expected)
    if not row["placed"]:
        if any((path / k).exists() for k in artifacts | {"lift"}):
            raise ValueError(f"Unverified DOT output in {path}")
        return row
    if not (path / "lift").exists():
        return None
    saved = read(path / "lift/result.json")
    if saved["placement"] != digest(path / "result.json"):
        raise ValueError(f"Lift used another placement in {path}")
    _check(path / "lift", saved, {"batch.npz", "qp.json"})
    return {**row, **saved["row"]}


def evaluate(root, job, arm, sha, scene, state, config, device):
    path = base.folder(root / arm, job)
    if path.exists():
        # The parent validated the placement checkpoint before scheduling this retry.
        row = read(path / "result.json")["row"]
        with np.load(path / "after.npz", allow_pickle=False) as f:
            targets = dict(f)
    else:
        start = perf_counter()
        report, targets, trajectory = generate(scene, config, arm, device)
        row = _save_placement(path, job, sha, report, targets, trajectory, perf_counter() - start)
    if row["placed"]:
        row.update(_save_lift(path, scene, targets, state))
    return row


def _settle(root, scene, cache):
    # One recording is owned by one worker. Freeze the exact GPU prefix on
    # disk so a resumed arm also starts from the identical state and velocity.
    fingerprint = scene.audit["physical_object_sha256"]
    pose = scene.demo.pose.tobytes()
    name = scene.item["case"]
    identity = (name, fingerprint, pose)
    token = hashlib.sha256(fingerprint.encode() + pose).hexdigest()
    folder = root / "settled" / name / token
    if identity not in cache and folder.exists():
        info = read(folder / "result.json")
        _check(folder, info, {"state.npz"})
        with np.load(folder / "state.npz", allow_pickle=False) as f:
            cache[identity] = f["free_state"], f["free_warmstart"]
    settled, state = lift.settled_scene(scene, cache)
    if not folder.exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder.parent) as temp:
            out = Path(temp)
            save_npz(out / "state.npz", state)
            checkpoint(out / "result.json", {"files": {"state.npz": digest(out / "state.npz")}})
            out.rename(folder)
    return settled, state


def error_path(root, job, arm):
    return root / "errors" / arm / f"{key(job)}.log"


def _fail(root, job, arm):
    path = error_path(root, job, arm)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(traceback.format_exc(), encoding="utf-8")
    return (arm, key(job)), None


def recording(root, tasks, sha, source_sha, device, verbose):
    """One process per recording at a time. No archived outcomes enter this worker."""
    import warp as wp

    wp.config.quiet = not verbose
    wp.init()
    source = base.SOURCE
    config_path = source / "sites/config.json"
    if digest(config_path) != source_sha:
        raise ValueError("Changed scene settings")
    config = read(config_path)
    cache, results = {}, {}
    with wp.ScopedDevice(device):
        for job, arms in tasks:
            try:
                if digest(source / "I/pairs" / f"{key(job)}.json") != job["record"]:
                    raise ValueError("Changed source recording")
                original = base.load_scene(source, job["case"], job["fingers"], config)
                scene, state = _settle(root, original, cache)
            except Exception:  # noqa: BLE001 - preserve per-pair tracebacks for --resume
                results.update(_fail(root, job, arm) for arm in arms)
                continue
            for arm in arms:
                try:
                    row = evaluate(root, job, arm, sha, scene, state, config, device)
                    error_path(root, job, arm).unlink(missing_ok=True)
                    results[arm, key(job)] = row
                except Exception:  # noqa: BLE001 - preserve per-pair tracebacks for --resume
                    results.update([_fail(root, job, arm)])
    return results
