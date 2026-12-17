"""Freeze the cohort and source archives before any condition-J fitting."""

import csv
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

from video_grasps.files import digest

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "runs/gpu_mesh_G"
SOURCE_SETTINGS = {"arm": "I", "alpha": 0.25, "hand_substeps": 8, "damping": "lift", "preload_n": 1.0}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def code_hashes(root):
    return {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob("*.py"))}


def key(job):
    return job["case"], job["fingers"]


def entry(root, job):
    return root / "pairs" / job["case"] / f"{job['fingers']}f.json"


def input_hash(source, row):
    from .replay import input_paths

    paths = input_paths(source, row)
    checksums = {k: digest(v) for k, v in paths.items()}
    checksums["I_pair"] = digest(entry(source, row))
    return hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest()


def select(args, cfg):
    """The regression cohort is fixed before J, using only the paired G and I outcomes."""
    pairs = [tuple(k) for k in cfg["pairs"]]
    if len(set(pairs)) != len(pairs) or any(
        n not in (2, 3, 4, 5)
        or len(Path(name).parts) != 2
        or ".." in Path(name).parts
        or Path(name).is_absolute()
        or str(Path(name)) != name
        for name, n in pairs
    ):
        raise ValueError("Invalid I roster")
    with (args.input / "comparison.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    reference = {(r["case"], int(r["fingers"])): r for r in rows}
    if len(rows) != len(reference) or reference.keys() != set(pairs):
        raise ValueError("Incomplete I comparison or repeated case")
    requested = set(args.cases or ())
    if requested - {name for name, _ in pairs}:
        raise ValueError("Unknown recording in --cases")
    jobs = []
    by_hand = {str(n): 0 for n in range(2, 6)}
    for name, n in pairs:
        r = reference[name, n]
        if r["I_dot_error"] or r["I_hand_error"] or r["I_dot_gpu"] not in ("True", "False"):
            raise ValueError(f"Complete the I runs first, including {name} {n}f")
        by_hand[str(n)] += 1
        if r["I_dot_gpu"] != "True":
            continue
        if r["I_hand_cpu"] not in ("True", "False") or r["I_hand_reference"] != "dot_success":
            raise ValueError(f"Missing paired hand verdict for I {name} {n}f")
        passed = r["I_hand_cpu"] == "True"
        regressed = r["G_dot_gpu"] == r["G_hand_cpu"] == "True" and not passed
        jobs.append(
            {
                "case": name,
                "fingers": n,
                "I_success": passed,
                "regression": regressed,
                "object_mass_kg": float(r["object_mass_kg"]),
            }
        )
    chosen = [
        j
        for j in jobs
        if (not requested or j["case"] in requested)
        and (not args.fingers or j["fingers"] in args.fingers)
        and (args.scope != "regressions" or j["regression"])
        and (args.scope != "failures" or not j["I_success"])
    ]
    if not chosen:
        raise ValueError("No successful I DOT trajectory in the selected scope")
    if requested - {j["case"] for j in chosen}:
        raise ValueError("At least one requested recording has no matching I DOT success")
    return chosen, len(jobs), by_hand


def baseline_row(source, job):
    r = read(entry(source, job))
    if (
        key(r) != key(job)
        or r["arm"] != "I"
        or r["status"] != "ready"
        or r["normal_damping"] != "lift"
        or r["preload_n"] != 1.0
        or r["trials"] != 1
        or r["gpu_selected"] != 0
        or r["dot_gpu"] is not True
        or r["reference_backend"] != "gpu"
        or r["hand_reference"] != "dot_success"
        or r["hand_status"] != "evaluated"
        or r["hand_cpu"] is not job["I_success"]
        or r["object_mass_kg"] != job["object_mass_kg"]
        or r["planner_mass_kg"] != r["object_mass_kg"]
        or r.get("dot_error")
        or r.get("hand_error")
    ):
        raise ValueError(f"Changed I trial or verdict for {key(job)}")
    for field in ("traces", "reference_path"):
        if not (source / r[field]).resolve().is_relative_to(source):
            raise ValueError(f"Unexpected I archive for {key(job)}")
    return r


def plan(args):
    cfg = read(args.input / "config.json")
    if any(cfg.get(k) != v for k, v in SOURCE_SETTINGS.items()):
        raise ValueError("Expected I with G damping, 1 N preload and the original hand controller")
    source = args.input / "I"
    if args.output.is_relative_to(args.input) or args.input.is_relative_to(args.output):
        raise ValueError("Give J a separate output outside the I inputs")
    code = code_hashes(ROOT / "video_grasps")
    if code != cfg["code"]:
        raise ValueError("I replay code has changed. Restore the corresponding video_grasps version.")
    packages = {pkg: version(pkg) for pkg in ("numpy", "scipy", "mujoco")}
    if not packages.items() <= cfg["packages"].items():
        raise ValueError("Expected the same native environment used by I")
    jobs, dot_total, by_hand = select(args, cfg)
    print(
        f"I · DOT {dot_total}/{len(cfg['pairs'])} | selected {len(jobs)} | "
        f"hand successes {sum(j['I_success'] for j in jobs)} | "
        f"failures {sum(not j['I_success'] for j in jobs)} | "
        f"G→I regressions {sum(j['regression'] for j in jobs)}"
    )
    print(f"Checking saved I inputs | J output {args.output}", flush=True)

    def identify(j):
        row = baseline_row(source, j)
        return dict(j, source_sha256=input_hash(source, row))

    with ThreadPoolExecutor(max_workers=min(4, args.workers)) as pool:
        selected = list(pool.map(identify, jobs))
    return {
        "arm": "J",
        "baseline": SOURCE_SETTINGS,
        "source": str(source),
        "scope": args.scope,
        "jobs": selected,
        "planned": len(cfg["pairs"]),
        "by_hand": by_hand,
        "dot_total": dot_total,
        "source_files": {name: digest(args.input / name) for name in ("comparison.csv", "config.json")},
        "code": code_hashes(Path(__file__).parent),
        "native_code": code,
        "packages": packages,
        "python": list(sys.version_info[:3]),
    }
