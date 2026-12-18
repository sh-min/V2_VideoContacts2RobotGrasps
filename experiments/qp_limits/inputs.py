"""Use archived E contacts and insertion dynamics, without invoking any new DOT search."""

import csv
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments.approach_dots import ROOT, study
from experiments.approach_dots.cohort import key
from experiments.physical_shortlist import METHOD as SHORTLIST
from experiments.settle_first import MU
from video_grasps.compare.full import read
from video_grasps.files import digest
from video_grasps.gpu_lift.mesh_study import PRELOAD_N

from . import METHOD, PLANS, Q15, SOURCE


def eligible(row):
    return (
        row["arm"] == "E" and row["placed"] and row["started"] and not row["reach_8"] and not row["strict_8"]
    )


def _job(source, old, row, pilot):
    name = key(old)
    folder = source / "E/pairs" / name
    sel = read(folder / "selection.json")
    scene = sel["collision"]
    if not (
        sel["status"] == "placed"
        and sel["pose"]["passed"]
        and sel["approaches"][-1]["passed"]
        and sel["arm"] == "E"
        and sel["item"]["case"] == old["case"]
        and sel["fingers"] == old["fingers"]
    ):
        raise ValueError(f"Missing accepted E approach for {name}")
    root = Path(pilot["source"])
    pair = root / "I/pairs" / f"{name}.json"
    if digest(pair) != old["record"]:
        raise ValueError(f"Changed original scene for {name}")
    batch = Path(read(pair)["traces"]).parts[0]
    xml = root / "I" / batch / "_prepared" / name / "scene.xml"
    geometry = Path(read(root / "sites/inputs" / old["case"] / "source.json")["recording"]) / "geometry.npz"
    files = {
        "xml": (xml, scene["scene_sha256"]),
        "geometry": (geometry, scene["geometry_sha256"]),
        "targets": (folder / "after.npz", read(folder / "result.json")["files"]["after.npz"]),
        "reference": (folder / "lift/batch.npz", read(folder / "lift/result.json")["files"]["batch.npz"]),
    }
    if digest(xml) != scene["scene_sha256"] or digest(geometry) != scene["geometry_sha256"]:
        raise ValueError(f"Physical input changed for {name}")
    return {
        "case": old["case"],
        "fingers": old["fingers"],
        "mass_kg": row["mass_kg"],
        "archived_peak_cm": row["peak_cm"],
        "archived_up_ratio": row["up_ratio"],
        "physical": scene["physical_object_sha256"],
        "files": {tag: [str(path), sha] for tag, (path, sha) in files.items()},
    }


def plan(args):
    manifest = read(SOURCE / "completed.json")
    if (
        digest(SOURCE / "config.json") != manifest["config"]
        or digest(SOURCE / "comparison.csv") != manifest["comparison"]
    ):
        raise ValueError("Changed E source manifest")
    source = read(SOURCE / "config.json")
    if source["method"] != SHORTLIST or source["cohort"] != "under8" or source["arms"].get("E") != 0:
        raise ValueError("Expected the completed nominal E failure study")
    with (SOURCE / "comparison.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    index = {key(r): r for r in rows if r["arm"] == "E"}
    if (
        len(rows) != manifest["pairs"]
        or len(index) != len(source["jobs"])
        or len(index) != sum(r["arm"] == "E" for r in rows)
        or any(r["state"] != "done" for r in rows)
    ):
        raise ValueError("Incomplete or duplicate E records")
    jobs = []
    available = 0
    for old in source["jobs"]:
        name = key(old)
        row = study.cached(SOURCE, old, "E", manifest["config"])
        if row is None or any(index[name].get(k) != ("" if v is None else str(v)) for k, v in row.items()):
            raise ValueError(f"Pilot result mismatch for {name}")
        if not eligible(row):
            continue
        if index[name]["outcome"] != "below_8" or row["peak_cm"] >= 8 or row["status"] != "placed":
            raise ValueError(f"Wrong failure stage for {name}")
        available += 1
        if (args.cases and old["case"] not in args.cases) or (
            args.fingers and old["fingers"] not in args.fingers
        ):
            continue
        jobs.append(_job(SOURCE, old, row, source))
    if not jobs or set(args.cases or ()) - {j["case"] for j in jobs}:
        raise ValueError("No matching failed E recording for that selection")
    code = dict(source["code"])
    if any(digest(ROOT / file) != sha for file, sha in code.items()):
        raise ValueError("Changed code in the original E study")
    for file in sorted(Path(__file__).parent.glob("*.py")):
        code[str(file.relative_to(ROOT))] = digest(file)
    return {
        "method": METHOD,
        "source": str(SOURCE),
        "manifest_sha256": digest(SOURCE / "completed.json"),
        "available": available,
        "e_total": len(index),
        "jobs": jobs,
        "code": code,
        "plans": {tag: asdict(settings) for tag, settings in PLANS.items()},
        "preload_n": PRELOAD_N,
        "simulation_mu": MU,
        "simulation": asdict(Q15),
    }


def load(job):
    paths = {}
    for tag, (filename, expected) in job["files"].items():
        path = Path(filename)
        if digest(path) != expected:
            raise ValueError(f"Changed {tag} for {key(job)}")
        paths[tag] = path
    with np.load(paths["targets"], allow_pickle=False) as data:
        targets = dict(data)
    with np.load(paths["geometry"], allow_pickle=False) as geom:
        vertices = geom["object_vertices"]
    fields = (
        "settled_pose",
        "point_object",
        "normal_object",
        "center_object",
        "finger_names",
        "free_state",
        "free_warmstart",
        "original_pose",
        "com_body",
        "weight_n",
        "initial_loads_n",
        "dot_object_mu",
        "dot_object_pair_friction",
        "lift",
        "goal_at_insertion",
        "insert_qvel",
    )
    with np.load(paths["reference"], allow_pickle=False) as ref:
        frozen = {k: ref[k] for k in fields}
    for src, dst in (
        ("settled_pose", "reference_pose"),
        ("point_object", "point_object"),
        ("normal_object", "normal_object"),
        ("center_object", "aligned_centers_object_m"),
        ("finger_names", "finger_names"),
    ):
        if not np.array_equal(frozen[src], targets[dst]):
            raise ValueError(f"Mismatch in archived {src}")
    if (
        float(frozen["dot_object_mu"]) != MU
        or not frozen["lift"][0]
        or frozen["initial_loads_n"].shape != (1, job["fingers"])
    ):
        raise ValueError("Expected one unchanged Q15 lift from E")
    case = SimpleNamespace(
        xml=paths["xml"],
        targets=targets,
        n=job["fingers"],
        pose=frozen["settled_pose"],
        vertices=vertices,
        offsets=targets["alignment_m"],
        fingerprint=job["physical"],
    )
    return case, frozen
