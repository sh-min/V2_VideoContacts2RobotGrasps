"""Integrate D mesh contacts, bounded Position refinement and G lift control."""

import argparse
import csv
import fcntl
from copy import copy
from dataclasses import asdict
from pathlib import Path

from ..compare.full import checkpoint, read
from ..compare.prepare import ROOT
from ..files import digest
from . import __main__ as gpu
from . import mass, mesh_report, mesh_sites
from .force_qp import ForceSettings
from .frozen import frozen_plan
from .heights import score_trace
from .qp_study import STAGE1

SNAPSHOT = ROOT / "benchmarks/gpu_lift/g_baseline.csv"
SNAPSHOT_SHA256 = "55735b755eedf49ac0a40e188c43ecb0b84f3313ce7af8bb57cba0dd2e5a1cc3"
PRELOAD_N = 1.0


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--input",
        type=Path,
        default=ROOT / "runs/dot_stage1_all",
        help="Stage 1 recording manifest used by G (old DOTs are not reused)",
    )
    p.add_argument("--scope", choices=("all", "under1mm", "direction"), default="all")
    p.add_argument("--cases", nargs="+", help="Object/episode keys, e.g. attached_container/0")
    p.add_argument("--fingers", type=int, choices=range(2, 6), nargs="+")
    p.add_argument("--workers", type=int, default=4, help="CPU workers per phase")
    p.add_argument("--output", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--plan", action="store_true", help="Verify inputs without generating sites or simulating")
    p.add_argument("--status", action="store_true", help="Read progress only")
    p.set_defaults(
        mode="frozen",
        stage="both",
        hybrid=True,
        gpu_only=False,
        no_settle=True,
        hrdex_mass=True,
        normal_damping="lift",
    )
    args = p.parse_args(argv)
    if args.workers < 1:
        p.error("Expected a positive --workers count")
    if (args.cases or args.fingers) and not args.output:
        p.error("Give --output for a custom subset")
    args.fingers = args.fingers or [2, 3, 4, 5]
    suffix = "" if args.scope == "all" else "_" + args.scope
    args.output = (args.output or ROOT / "runs" / ("gpu_mesh_G" + suffix)).resolve()
    args.input = args.input.resolve()
    return args


def baseline():
    """Read G outcomes and the two fixed diagnostic cohorts, never G commands."""
    if digest(SNAPSHOT) != SNAPSHOT_SHA256:
        raise ValueError("G baseline snapshot changed")
    rows = {}
    with SNAPSHOT.open(encoding="utf-8-sig", newline="") as stream:
        for record in csv.DictReader(stream):
            k = (record.pop("case"), int(record.pop("fingers")))
            if k in rows:
                raise ValueError(f"Repeated G baseline key {k}")
            row = {key: {"True": True, "False": False, "": None}.get(v, v) for key, v in record.items()}
            row["object_mass_kg"] = float(row["object_mass_kg"])
            if row["peak_cm"] is not None:
                row["peak_cm"] = float(row["peak_cm"])
            rows[k] = row
    return rows


def select(args):
    if digest(args.input / "completed.json") != read(STAGE1)["original_sha256"]["completed.json"]:
        raise ValueError("Expected the verified Stage 1 recording roster used by G")
    requested = frozen_plan(args.input, args.cases, args.fingers)
    labels = mass.load_masses(mass.CATALOG)
    reference = baseline()
    chosen, masses = {}, {}
    for key in requested:
        obj = key[0].split("/")[0]
        if labels[obj] is None:
            continue
        r = reference[key]
        if r["object_mass_kg"] != labels[obj]:
            raise ValueError(f"G and HRDexDB disagree for {key}")
        if args.scope == "under1mm" and not r["under1_group"]:
            continue
        if args.scope == "direction" and r["under1_group"] != "direction":
            continue
        chosen[key] = r
        masses[obj] = labels[obj]
    if not chosen:
        raise ValueError("No mass-labelled cases in the requested scope")
    return chosen, masses


class MeshStudy:
    def __init__(self, args):
        self.root = args.output
        self.sites = self.root / "sites"
        self.g, self.masses = select(args)
        self.pairs = list(self.g)
        self.cfg = mesh_sites.plan(args.input, self.pairs)
        roster = [(j["item"]["case"], n) for j in self.cfg["jobs"] for n in j["hands"]]
        if len(roster) != len(self.pairs) or set(roster) != self.g.keys():
            raise ValueError("D and G case rosters differ")
        inputs = [args.input, ROOT / "runs/gpu_force_qp_damping", ROOT / "benchmarks"]
        inputs.extend(Path(self.cfg[k]) for k in ("cache", "batch", "reference", "baseline") if k in self.cfg)
        if any(self.root.is_relative_to(src.resolve()) for src in inputs):
            raise ValueError("Choose a separate output outside the inputs and G baseline")
        self.scores = {}

    def prepare(self, attempt, remaining, todo):
        return mesh_sites.iter_mesh(
            self.sites, attempt, remaining, pending=todo, masses=self.masses, preload_n=PRELOAD_N, arm="I"
        )

    def validate(self, arm, key, row):
        if arm != "I" or (row["case"], row["fingers"]) != key or key not in self.g:
            raise ValueError(f"Unpaired mesh lift: {key}")
        if row["status"] != "ready":
            row["height_status"] = "error" if row.get("dot_error") else "unmeasured"
            return
        name, n = key
        result = self.sites / "pairs" / name / f"{n}f" / "result.json"
        saved = read(result)
        kg = self.g[key]["object_mass_kg"]
        if (
            row["arm"] != "I"
            or row["normal_damping"] != "lift"
            or row["object_mass_kg"] != kg
            or row["planner_mass_kg"] != kg
            or row["trials"] != 1
            or row["preload_n"] != PRELOAD_N
            or row["position_result_sha256"] != digest(result)
            or row["stage1_sha256"] != saved["files"]["after.npz"]
            or row["parts"] != saved["row"]["parts"]
            or row["parts"] < 1
            or row["parts_sha256"] != saved["parts_sha256"]
            or not row["physical_sha256"]
        ):
            raise ValueError(f"Changed mesh inputs or controller for {key}")
        if row.get("dot_error"):
            row["height_status"] = "error"
            return
        batch = self.root / arm / Path(row["traces"]).parts[0]
        trace = batch / "traces" / name / f"{n}f"
        if trace != self.root / arm / row["traces"]:
            raise ValueError(f"Unexpected trace path for {key}")
        targets = batch / "_prepared" / name / f"{n}f" / "targets.npz"
        if read(trace / "dot/gpu/summary.json")["targets_sha256"] != digest(targets):
            raise ValueError(f"Changed GPU targets for {key}")
        score_trace(self.root, arm, key, row, "lift")

    def publish(self, folder, records):
        if folder != self.root / "I":
            raise ValueError("Unexpected mesh lift folder")
        mesh_report.publish(self.root, self.g, self.scores, records)

    def check_sites(self, workers):
        rows, pending = mesh_sites.prepare(self.sites, self.cfg, workers, check_only=True)
        self.scores = {(r["case"], r["fingers"]): r for r in rows}
        missing = [(j["item"]["case"], n) for j in pending for n in j["hands"]]
        print(f"Verified mesh sites {len(rows)}/{len(self.pairs)} | remaining {len(missing)}")
        return missing

    def resume(self, workers):
        pending = self.check_sites(workers)
        done = gpu.completed_pairs(self.root / "I", self.pairs)
        if set(done).intersection(pending):
            raise ValueError("Missing position checkpoint for an existing lift")
        for key, row in done.items():
            self.validate("I", key, row)
        print(f"Verified lift checkpoints {len(done)}/{len(self.pairs)}")
        return done


def status(root):
    if not (root / "config.json").exists():
        print(f"No run at {root}")
        return
    spec = read(root / "config.json")
    pairs = spec["pairs"]
    sites = sum((root / "sites/pairs" / name / f"{n}f/result.json").exists() for name, n in pairs)
    processed = [read(f) for f in (root / "I/pairs").glob("*/*/*f.json")]
    errors = sum(bool(r.get("dot_error") or r.get("hand_error")) for r in processed)
    print(f"D + Position {sites}/{len(pairs)} | I processed {len(processed)}/{len(pairs)} | errors {errors}")
    if (root / "comparison.md").exists():
        print(root / "comparison.md")


def run(args):
    root = args.output
    if args.status:
        return status(root)
    study = MeshStudy(args)
    pairs = study.pairs
    imports = study.cfg["imports"]
    print(
        f"{root} | {len(study.masses)} objects | {len(pairs)} pairs | "
        f"D cache {sum(bool(x) for x in imports.values())}/{len(imports)}"
    )
    print(
        "G reference | DOT {}/{} | hand {}/{} | below 1 mm {} | direction {}".format(
            sum(r["dot_gpu"] is True for r in study.g.values()),
            len(pairs),
            sum(r["hand_cpu"] is True for r in study.g.values()),
            len(pairs),
            sum(bool(r["under1_group"]) for r in study.g.values()),
            sum(r["under1_group"] == "direction" for r in study.g.values()),
        )
    )
    spec = gpu.config(args, pairs, gpu.hardware(args))
    spec.update(
        arm="I",
        scope=args.scope,
        g_sha256=SNAPSHOT_SHA256,
        mass_sha256=mass.SHA256,
        sites=study.cfg,
        damping="lift",
        preload_n=PRELOAD_N,
        force_qp=asdict(ForceSettings()),
    )
    if args.resume and (read(root / "config.json") != spec or read(study.sites / "config.json") != study.cfg):
        raise ValueError("Different configuration, code, cache, baseline or device. Use a fresh --output.")
    if args.plan:
        if args.resume:
            study.resume(args.workers)
        return
    if not args.resume:
        if root.exists():
            raise ValueError(f"{root} already exists. Use --resume or a fresh --output.")
        root.mkdir(parents=True, exist_ok=False)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume:
            study.sites.mkdir()
            checkpoint(root / "config.json", spec)
            checkpoint(study.sites / "config.json", study.cfg)
        group = copy(args)
        group.output = root / "I"
        group.output.mkdir(exist_ok=True)
        print("1/2 | D mesh contacts and Position")
        done = study.resume(args.workers) if args.resume else {}
        try:
            if not (study.sites / "completed.json").is_file():
                mesh_sites.prepare(study.sites, study.cfg, args.workers)
                if study.check_sites(args.workers):
                    raise ValueError("Incomplete position stage without documented errors")
        except SystemExit:
            # Only per-case site failures may be carried forward as errors.
            with (study.sites / "errors.csv").open(encoding="utf-8-sig", newline="") as f:
                failed = {(r["case"], int(r["fingers"])) for r in csv.DictReader(f)}
            if not failed or set(study.check_sites(args.workers)) != failed:
                raise
            for name, n in failed:
                row = {
                    "case": name,
                    "fingers": n,
                    "status": "site_error",
                    "elapsed_s": 0.0,
                    "height_status": "error",
                    "dot_error": "Position failed. See sites/errors.csv",
                }
                path = group.output / "pairs" / name / f"{n}f.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                checkpoint(path, row)
                done[name, n] = row
        print("2/2 | Measured mass, QP + preload, GPU DOT with G damping and CPU hand")
        errors = gpu.run_group(group, pairs, done, study, "I", prepare=study.prepare)
        print(root / "comparison.md")
        if errors:
            raise SystemExit(f"{errors} errors or missing cases. Inspect reports and use --resume.")


if __name__ == "__main__":
    run(arguments())
