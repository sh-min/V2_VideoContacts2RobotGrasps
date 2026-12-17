"""Pair the saved L comparison with its original J inputs. No simulations here."""

import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from experiments.contact_ik.plan import (
    ROOT,
    SOURCE_SETTINGS,
    code_hashes,
    entry,
    key,
    read,
)
from experiments.contact_tracking.plan import fingerprints, measured
from experiments.lift_support.controller import Settings
from experiments.lift_support.plan import diagnostics
from experiments.lift_support.study import completed as verified_l
from video_grasps.files import digest

from .replay import input_paths, load_reference


def center_metrics(native, episode, arm):
    """Compare the live material-point centroid with the same DOT rise for L and M."""
    with np.load(native) as z, np.load(episode) as dot:
        first = np.flatnonzero(z["phase"] == "lift")[0]
        samples = z["dot_sample"][first:]
        # DOT probes share a common vertical translation. Match on recorded sample
        # indices, since the hand has an extra approach absent from the DOT clock.
        goal = dot["probe_goal_world_m"][samples, 0, 2]
        height = z[f"{arm}_target_world_m"][first:, :, 2].mean(axis=1)
        rise = goal - goal[0]
        actual = height - height[0]
        error = actual - rise
        if not np.isfinite(error).all():
            raise ValueError(f"Invalid {arm} centroid trajectory")
        result = {
            "center_end_cm": float(100 * actual[-1]),
            "center_error_cm": float(100 * error[-1]),
            "center_rmse_cm": float(100 * np.sqrt(np.mean(error**2))),
        }
        if arm == "M":
            correction = z["M_pivot_z_m"]
            dz = correction[first:]
            wrist = z["M_wrist_delta_m"][first:, 2]
            if np.any(correction[:first]) or not np.allclose(wrist - wrist[0], dz, rtol=0, atol=1e-10):
                raise ValueError("Inconsistent vertical pivot trace")
            result.update(
                pivot_end_cm=float(100 * dz[-1]),
                pivot_peak_cm=float(100 * np.abs(dz).max()),
                pivot_speed_m_s=float(np.max(np.abs(np.diff(dz) / np.diff(z["time_s"][first:])))),
                wrist_min_cm=float(100 * np.min(rise + dz)),
                support_mean_n=float(z["M_support_z_n"][first + 50 : first + 100].sum(axis=1).mean()),
            )
    return result


def select(args, cfg):
    """Select on J failure, never on a future M result."""
    eligible = [j for j in cfg["jobs"] if not j["J"]["success"]]
    if len(eligible) != cfg["failed"] or len({key(j) for j in eligible}) != len(eligible):
        raise ValueError("Expected the complete L comparison on J failures")
    if any(j["K"] is None for j in eligible):
        raise ValueError("L comparison is missing K outcomes")
    records = verified_l(args.input, cfg)
    rows = []
    for job in eligible:
        row = records.get(key(job))
        if not row:
            raise ValueError(f"Missing L trial for {key(job)}")
        if args.scope == "regressions" and (not row["K"]["success"] or row["L"]["success"]):
            continue
        if args.cases and row["case"] not in args.cases:
            continue
        if args.fingers and row["fingers"] not in args.fingers:
            continue
        rows.append(row)
    if not rows or set(args.cases or ()) - {r["case"] for r in rows}:
        raise ValueError("No matching L recording in this scope")
    return rows


def identify(source, l_root, prior):
    row = read(entry(source, prior))
    paths = input_paths(source, row)
    if (
        key(row) != key(prior)
        or row["J"]["success"]
        or fingerprints(source, row, paths) != prior["source_sha256"]
    ):
        raise ValueError(f"Changed J inputs at {key(prior)}")
    summary, *_ = load_reference(paths, row)
    native = l_root / prior["work"] / "native.npz"
    if not native.resolve().is_relative_to(l_root) or summary["weight_n"] != prior["weight_n"]:
        raise ValueError(f"Unpaired L archive at {key(prior)}")
    check = measured(paths["fit"], native, prior["weight_n"])
    check.update(diagnostics(native))
    if not check.items() <= prior["L"].items():
        raise ValueError(f"Changed L metrics at {key(prior)}")
    return {
        **{
            field: prior[field]
            for field in ("case", "fingers", "J", "K", "source_sha256", "object_mass_kg", "weight_n")
        },
        "L": dict(prior["L"], **center_metrics(native, paths["episode"], "L")),
        "l_record_sha256": prior["record_sha256"],
    }


def plan(args):
    l_root = args.input
    cfg = read(l_root / "config.json")
    if cfg["arm"] != "L" or cfg["baseline"] != SOURCE_SETTINGS or cfg["settings"] != asdict(Settings()):
        raise ValueError("Expected the L hand controller and its original settings")
    source = Path(cfg["source"]).resolve()
    roots = [source, l_root]
    if cfg["comparison"]:
        roots.append(Path(cfg["comparison"]).resolve())
    if any(args.output.is_relative_to(r) or r.is_relative_to(args.output) for r in roots):
        raise ValueError("Use a separate M output outside the J/K/L archives")
    if (
        cfg["source_config"] != digest(source / "config.json")
        or cfg["native_code"] != code_hashes(ROOT / "video_grasps")
        or cfg["j_code"] != code_hashes(ROOT / "experiments/contact_ik")
        or cfg["k_code"] != code_hashes(ROOT / "experiments/contact_tracking")
        or cfg["code"] != code_hashes(ROOT / "experiments/lift_support")
        or cfg["packages"] != {pkg: version(pkg) for pkg in ("numpy", "scipy", "mujoco")}
    ):
        raise ValueError("The J configuration, L dependencies or model code changed")
    rows = select(args, cfg)
    print(
        f"DOT {cfg['dot_total']}/{cfg['planned']} | J failures {cfg['failed']}/{cfg['dot_total']} | "
        f"M selected {len(rows)} | output {args.output}",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=min(args.workers, 4)) as pool:
        jobs = list(pool.map(lambda r: identify(source, l_root, r), rows))
    print(
        f"K successes {sum(j['K']['success'] for j in jobs)} | L successes {sum(j['L']['success'] for j in jobs)} "
        f"| K won, L lost {sum(j['K']['success'] and not j['L']['success'] for j in jobs)}",
        flush=True,
    )
    return {
        **{
            k: cfg[k]
            for k in ("baseline", "settings", "planned", "dot_total", "by_hand", "failed", "packages")
        },
        "arm": "M",
        "source": str(source),
        "comparison": str(l_root),
        "scope": args.scope,
        "jobs": jobs,
        "pivot": "signed_commanded_arc_z",
        "code": code_hashes(Path(__file__).parent),
        "python": list(sys.version_info[:3]),
    }
