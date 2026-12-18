"""Match archived launch states by recording and hand. Never re-fit Q contacts or forces."""

from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from experiments.dot_seating.cohort import gate_index, prepared
from experiments.online_force.study import FULL_OUTPUT, ROOT, entry, key
from experiments.settle_first import MU
from experiments.settle_first import __main__ as source
from experiments.settle_first.placement import local_centers, moved_case
from video_grasps.compare.full import read
from video_grasps.files import digest
from video_grasps.gpu_lift.__main__ import hardware
from video_grasps.stage05_lift import LiftCriteria

from . import ARMS, METHOD, SETTINGS, schedules


def plan(args):
    cfg, done = source.restore(source.FULL, False)
    manifest = FULL_OUTPUT / "config.json"
    if not cfg["all"] or cfg["mu"] != MU or digest(manifest) != cfg["source_sha"]:
        raise ValueError("Different Q source or population")
    population = read(manifest)["population"]
    cases = {key(j): j for j in cfg["jobs"]}
    if (
        len(cases) != 1280
        or set(done) != set(cases)
        or any(r["status"] != "ok" for r in done.values())
        or len(set(map(key, population))) != 1336
        or Counter(p["fingers"] for p in population) != {n: 334 for n in range(2, 6)}
        or not cases.keys() <= set(map(key, population))
    ):
        raise ValueError("Incomplete Q archive or duplicate population")
    jobs, fixed = [], []
    for p in population:
        row = done.get(key(p))
        if not row or not row["Q_started"]:
            if not row:
                reason = "prior_simulation_error" if p["placed"] else p["placement_status"]
            else:
                reason = "no_launch" if row["table_clear"] else "table_blocked"
            fixed.append({"case": p["case"], "fingers": p["fingers"], "status": reason})
            continue
        j = cases[key(p)]
        record = read(entry(source.FULL, j))
        jobs.append(
            dict(
                **j,
                work=row["work"],
                trace_sha=record["trace_sha"],
                placement_sha=record["placement_sha"],
                baseline={
                    k: row["Q_" + k] for k in ("strict_3", "strict_5", "strict_8", "peak_cm", "final_min_cm")
                },
            )
        )
    if len(jobs) != 1239 or [sum(j["baseline"][f"strict_{k}"] for j in jobs) for k in (3, 5, 8)] != [
        765,
        748,
        664,
    ]:
        raise ValueError("Expected the original Q10 launch and height results")
    code = dict(cfg["code"])
    for name, sha in code.items():
        if digest(ROOT / name) != sha:
            raise ValueError(f"Changed Q dependency {name}")
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        code[str(path.relative_to(ROOT))] = digest(path)
    hw = hardware(args)
    schedules(0.002)
    return {
        "method": METHOD,
        "arms": list(ARMS),
        "source_sha": digest(source.FULL / "config.json"),
        "jobs": jobs,
        "fixed": fixed,
        "mu": MU,
        "settings": [asdict(s) for s in SETTINGS],
        "criteria": asdict(LiftCriteria()),
        "code": code,
        "hardware": hw,
    }


def inputs(job):
    folder = source.FULL / job["work"]
    path = folder / "batch.npz"
    if digest(path) != job["trace_sha"] or digest(folder / "placement.json") != job["placement_sha"]:
        raise ValueError(f"Modified Q evidence for {key(job)}")
    original = prepared(job)
    with np.load(path, allow_pickle=False) as b:
        if (
            b["arms"].tolist() != ["A", "P", "Q"]
            or not b["lift"][2]
            or gate_index(b) != 375
            or float(b["dot_object_mu"]) != MU
            or not np.isclose(float(b["weight_n"]), original.report["weight_n"], rtol=1e-8, atol=0)
            or not np.array_equal(b["original_pose"], original.pose)
            or not np.array_equal(b["center_object"], local_centers(original))
            or any(
                not np.array_equal(b[k], original.targets[k])
                for k in ("point_object", "normal_object", "finger_names")
            )
        ):
            raise ValueError(f"Q10 does not match the archived G scene for {key(job)}")
        case = moved_case(original, b["settled_pose"])
        fields = ("position", "rotation", "conditions", "matched", "bottom", "lift")
        ref = {k: b[k][2:3] for k in fields}
        ref.update({k: b[k] for k in ("weight_n", "phases", "time_s")})
        return case, b["initial_loads_n"][2], (b["free_state"], b["free_warmstart"]), ref
