"""Select archived no-starts solely by their A-world raw gate force."""

from collections import Counter
from pathlib import Path

import numpy as np

from experiments.online_force import study as baseline
from video_grasps.compare.full import read
from video_grasps.files import digest

from . import ARMS, MU, SPEED_M_S

METHOD = "G_pre_lift_zero_normal_v1"


def prepared(job):
    folder = baseline.SOURCE / job["folder"]
    if digest(folder / "selection.json") != job["selection_sha"]:
        raise ValueError(f"Changed archived G targets for {baseline.key(job)}")
    return baseline.load_prepared(folder, *baseline.key(job))


def gate_index(data):
    phases = data["phases"]
    times = data["time_s"]
    gate = int(np.flatnonzero(phases == "squeeze")[-1])
    if gate != 375 or not np.isclose(times[gate], 0.75) or not np.allclose(np.diff(times), 0.002):
        raise ValueError("Expected a 750 ms gate and a 2 ms sample period")
    return gate


def select(job, data):
    gate = gate_index(data)
    normal = data["normal"][0]
    if (
        data["arms"][0] != "A"
        or data["lift"][0]
        or not np.isclose(float(data["dot_object_mu"]), MU)
        or normal.shape != (len(data["time_s"]), job["fingers"])
        or not np.isfinite(normal).all()
        or (normal[gate] < 0).any()
    ):
        raise ValueError(f"Bad A reference history for {baseline.key(job)}")
    missing = np.flatnonzero(normal[gate] == 0)
    if not len(missing):
        return None
    never = (normal[data["phases"] == "squeeze"][:, missing] <= 0).all(axis=0)
    return {"missing": missing.tolist(), "never": missing[never].tolist()}


def cohort():
    root = baseline.FULL_OUTPUT
    source = read(root / "config.json")
    sha = digest(root / "config.json")
    if source["method"] != baseline.FULL_METHOD or source["source_sha"] != digest(
        baseline.SOURCE / "config.json"
    ):
        raise ValueError("Expected the archived full G friction experiment")
    jobs = [j for j in source["jobs"] if j["mu"] == MU]
    if (
        len(jobs) != 1281
        or len(set(map(baseline.key, jobs))) != len(jobs)
        or len(source["population"]) != 1336
    ):
        raise ValueError("Incomplete friction cohort")
    selected = []
    valid = success = no_start = 0
    for j in jobs:
        rec = read(baseline.trial_path(root, j))
        if rec["config"] != sha or baseline.trial_key(rec) != baseline.trial_key(j):
            raise ValueError(f"Wrong source checkpoint for {baseline.key(j)}")
        result = rec["result"]
        if result["status"] == "error":
            continue
        if result["status"] != "ok":
            raise ValueError("Unfinished reference run")
        valid += 1
        success += int(result["A_strict_8"])
        if result["A_started"]:
            continue
        no_start += 1
        trace = root / result["work"] / "batch.npz"
        if digest(trace) != rec["trace_sha"]:
            raise ValueError(f"Modified reference trajectory {trace}")
        with np.load(trace, allow_pickle=False) as z:
            labels = select(j, z)
            if labels is None:
                continue
            case = prepared(j)
            if not np.allclose(z["initial_loads_n"], case.loads[0], atol=1e-7, rtol=0) or not np.array_equal(
                z["finger_names"], case.targets["finger_names"]
            ):
                raise ValueError("Archived finger identities or setpoints changed")
        selected.append(dict(j, **labels, reference_sha=rec["trace_sha"]))
    counts = Counter(j["fingers"] for j in selected)
    missing = sum(len(j["missing"]) for j in selected)
    never = sum(len(j["never"]) for j in selected)
    if (valid, success, no_start, missing, never) != (1280, 554, 185, 139, 72) or counts != {
        2: 16,
        3: 21,
        4: 22,
        5: 27,
    }:
        raise ValueError(f"Changed G sample {valid=} {success=} {no_start=} {missing=} {never=} {counts=}")
    return selected, sha


def plan(args):
    jobs, sha = cohort()
    code = {}
    for directory in (
        Path(__file__).resolve().parent,
        baseline.ROOT / "experiments/online_force",
        baseline.ROOT / "experiments/surface_lift",
        baseline.ROOT / "video_grasps/gpu_lift",
        baseline.ROOT / "video_grasps/stage05_lift",
    ):
        for path in sorted(directory.glob("*.py")):
            code[str(path.relative_to(baseline.ROOT))] = digest(path)
    return {
        "method": METHOD,
        "source_sha": sha,
        "arms": list(ARMS),
        "mu": MU,
        "speed_m_s": SPEED_M_S,
        "jobs": jobs,
        "code": code,
        "hardware": baseline.hardware(args),
    }
