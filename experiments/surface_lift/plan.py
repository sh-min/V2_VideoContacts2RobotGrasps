"""Pin the measured scenes, verified G contacts and independent I/J comparison labels."""

import csv
from dataclasses import asdict
from math import isclose
from pathlib import Path

from experiments.contact_ik.plan import ROOT, SOURCE_SETTINGS, entry, key
from experiments.dot_reachability.models import CALIBRATION, URDF
from experiments.reachable_dots.study import cached, folder
from experiments.surface_workspace.study import METHOD as PLACEMENT_METHOD
from video_grasps.compare.full import read
from video_grasps.files import digest
from video_grasps.gpu_lift import mass
from video_grasps.gpu_lift.force_qp import ForceSettings

METHOD = "surface_G_native_lift_v1"
BASELINE = ROOT / "benchmarks/contact_studies/lift.csv"
BASELINE_SHA = "26f4f555dfc0344001fa6c535ec6feaea789f715e77e4703764e24f9edfef1c8"


def baseline():
    if digest(BASELINE) != BASELINE_SHA:
        raise ValueError("Changed I/J comparison table")
    boolean = {"True": True, "False": False, "": None}
    with BASELINE.open(encoding="utf-8-sig", newline="") as stream:
        return {
            (r["case"], int(r["fingers"])): (boolean[r["I_dot_gpu"]], boolean[r["J_success"]])
            for r in csv.DictReader(stream)
        }


def placement(root, job, sha, kg):
    """Only explicit upstream errors may lack a G record. Never use another arm."""
    row = cached(root / "G", dict(job, arm="G"), sha)
    if row is None:
        log = root / "errors" / job["case"] / f"{job['fingers']}f.log"
        if not log.is_file() or not log.stat().st_size:
            raise ValueError(f"Missing G placement without an error record for {key(job)}")
        return {"placed": None, "balanced": None, "status": "upstream_error", "upstream_log": digest(log)}
    path = folder(root / "G", job)
    if not isclose(row["mass_kg"], kg, rel_tol=1e-8, abs_tol=1e-12):
        raise ValueError(f"G and I masses differ for {key(job)}")
    fields = {k: row[k] for k in ("placed", "balanced", "status")}
    saved = read(path / "result.json")
    fields.update(result_sha=digest(path / "result.json"))
    if row["placed"]:
        report = read(path / "selection.json")
        if (
            report["pose"]["passed"] is not True
            or report["support"]["balanced"] is not row["balanced"]
            or type(row["balanced"]) is not bool
        ):
            raise ValueError(f"Unverified G pose for {key(job)}")
        fields.update(target_sha=saved["files"]["after.npz"], pose_sha=saved["files"]["pose.npz"])
    return fields


def plan(args, hardware):
    root = args.input
    cfg = read(root / "config.json")
    sha = digest(root / "config.json")
    if cfg["method"] != PLACEMENT_METHOD or "G" not in cfg["arms"]:
        raise ValueError("Expected a surface-dots run containing G")
    source = Path(cfg["source"]).resolve()
    if args.output.is_relative_to(source) or source.is_relative_to(args.output):
        raise ValueError("Keep the lift output separate from the I scenes")
    settings = read(source / "config.json")
    sites = source / "sites"
    qp = asdict(ForceSettings())
    if (
        not SOURCE_SETTINGS.items() <= settings.items()
        or settings["force_qp"] != qp
        or digest(sites / "config.json") != cfg["source_config"]
        or digest(sites / "completed.json") != cfg["source_manifest"]
    ):
        raise ValueError("Expected unchanged I scenes, measured masses and controller")

    # The benchmark roster also constrains input paths to known recording IDs.
    labels = baseline()
    ids = [key(j) for j in cfg["jobs"]]
    if len(set(ids)) != len(ids) or not set(ids) <= labels.keys():
        raise ValueError("Repeated or unknown G recording")
    if cfg["cohort"] == "all" and not args.cases and not args.fingers and set(ids) != labels.keys():
        raise ValueError("Expected the full recording roster. Use --cases or --fingers for a subset.")
    masses = mass.load_masses(ROOT / mass.CATALOG)
    jobs = []
    for j in cfg["jobs"]:
        name, n = key(j)
        if (args.cases and name not in args.cases) or (args.fingers and n not in args.fingers):
            continue
        path = entry(source / "I", j)
        i_dot, j_hand = labels[name, n]
        kg = masses[name.split("/")[0]]
        original = read(path)
        if (
            digest(path) != j["record"]
            or key(original) != (name, n)
            or original["object_mass_kg"] != kg
            or original["dot_gpu"] is not i_dot
            or (j_hand is not None) != i_dot
        ):
            raise ValueError(f"Changed reference or mass for {name} {n}f")
        jobs.append(
            dict(
                case=name,
                fingers=n,
                mass_kg=kg,
                I_dot=i_dot,
                J_hand=j_hand,
                record=j["record"],
                physical_sha=original["physical_sha256"],
                **placement(root, j, sha, kg),
            )
        )
    if not jobs or set(args.cases or ()) - {j["case"] for j in jobs}:
        raise ValueError("No matching G result for the requested recordings")
    if any(j["fingers"] == 2 for j in jobs) and (
        digest(CALIBRATION / "native_linkage_table.npz") != read(sites / "config.json")["linkage_sha256"]
    ):
        raise ValueError("Changed Robotiq calibration")
    if any(j["fingers"] == 3 for j in jobs) and digest(URDF) != cfg["wonik_urdf"]:
        raise ValueError("Changed Wonik URDF")
    modules = list((ROOT / "video_grasps").rglob("*.py"))
    for package in ("surface_lift", "contact_ik", "dot_reachability", "reachable_dots"):
        modules.extend((ROOT / "experiments" / package).glob("*.py"))
    return {
        "method": METHOD,
        "placement": str(root),
        "placement_sha": sha,
        "source": str(source),
        "cases": args.cases,
        "fingers": args.fingers,
        "jobs": jobs,
        "hardware": hardware,
        "baseline_sha": BASELINE_SHA,
        "force_qp": qp,
        "mass_sha": mass.SHA256,
        "controller": {k: settings[k] for k in SOURCE_SETTINGS if k != "arm"},
        "code": {str(p.relative_to(ROOT)): digest(p) for p in sorted(modules)},
    }
