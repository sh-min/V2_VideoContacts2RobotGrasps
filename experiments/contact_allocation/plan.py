"""Freeze N's paired cohort and audit requested, allocated and realized wrenches."""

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
from experiments.dot_pivot.plan import center_metrics
from experiments.lift_support.controller import Settings
from experiments.lift_support.plan import diagnostics
from experiments.lift_support.study import completed as verify_archive
from video_grasps.files import digest

from .replay import input_paths, load_reference
from .solver import AllocationSettings


def common(row):
    """Cases that never reached 1 mm in any of the four previous arms."""
    return all(row[a]["peak_cm"] < 0.1 for a in "JKLM")


def select(args, cfg):
    records = verify_archive(args.input, cfg)
    if len(records) != len(cfg["jobs"]) or len(records) != cfg["failed"]:
        raise ValueError("Expected M on all J hand failures")
    selected = []
    for job in cfg["jobs"]:
        r = records[key(job)]
        if r["J"]["success"]:
            raise ValueError("Unexpected J success in M comparison")
        if args.scope == "common" and not common(r):
            continue
        if args.cases and r["case"] not in args.cases:
            continue
        if args.fingers and r["fingers"] not in args.fingers:
            continue
        selected.append(r)
    if not selected or set(args.cases or ()) - {r["case"] for r in selected}:
        raise ValueError("No matching M recording in this scope")
    return selected


def transfer_metrics(native, weight, *, allocated):
    """Diagnostic window [100,200) ms. Do not count a seek command as an object force."""
    with np.load(native) as z:
        start = np.flatnonzero(z["phase"] == "lift")[0]
        sl = slice(start + 50, start + 100)
        target = z["target_world_n"][sl]
        strength = np.linalg.norm(target, axis=2)
        loads = z["tip_load_n"]
        up = z["hand_force_world_n"][sl, 2]
        result = {
            "unloaded_target_share": float(strength[loads[sl] <= 1e-6].sum() / strength.sum())
            if strength.sum() > 0
            else None,
            "no_pad_fraction": float(np.mean((loads[sl] <= 1e-6).all(axis=1))),
            "pad_up_ratio": float(z["tip_world_n"][sl, :, 2].sum(axis=1).mean() / weight),
            "negative_up": bool(up.mean() < 0),
        }
        if not allocated:
            return result
        enabled = z["N_enabled"]
        active = z["N_active"]
        f = z["N_allocated_world_n"]
        normal = z["N_normal"]
        mu = z["N_mu"]
        pressure = np.sum(f * normal, axis=2)
        tangent = np.linalg.norm(f - pressure[:, :, None] * normal, axis=2)
        base = z["N_base_effort"]
        if (
            not np.array_equal(enabled[:-1], z["motor_enabled"][1:])
            or enabled[-1]
            or np.any(f[~active])
            or np.any(z["N_seek_world_n"][active])
            or np.any(active & (loads <= 1e-6))
            or np.any(pressure < -1e-7)
            or np.any(tangent > mu * pressure + 2e-7)
            or np.max(np.linalg.norm(f, axis=2)) > AllocationSettings().tip_limit_n + 1e-8
            or not np.allclose(f.sum(axis=1), z["N_wrench"][:, :3], atol=1e-9, rtol=0)
            or not np.allclose(
                (base + z["N_contact_effort"])[enabled],
                z["actuator_effort"][1:][enabled[:-1]],
                rtol=0,
                atol=1e-8,
            )
        ):
            raise ValueError("Inconsistent N allocations, friction, timing or actuator outputs")
        planned = z["N_wrench"][sl]
        force = target.sum(axis=1)
        moment = z["target_moment_world_nm"][sl]
        limited = np.abs(base - z["N_posture_effort"] - z["N_seek_effort"]) > 1e-10
        result.update(
            planned_up_ratio=float(planned[:, 2].mean() / weight),
            planned_force_error_n=float(np.linalg.norm(planned[:, :3] - force, axis=1).mean()),
            planned_moment_error_nm=float(np.linalg.norm(planned[:, 3:] - moment, axis=1).mean()),
            realized_force_error_n=float(np.linalg.norm(z["hand_force_world_n"][sl] - force, axis=1).mean()),
            realized_moment_error_nm=float(
                np.linalg.norm(z["hand_moment_world_nm"][sl] - moment, axis=1).mean()
            ),
            base_limited_frames=int(limited.any(axis=1).sum()),
            max_solver_iterations=int(z["N_iterations"].max()),
        )
        return result


def identify(source, m_root, previous):
    row = read(entry(source, previous))
    paths = input_paths(source, row)
    if key(row) != key(previous) or fingerprints(source, row, paths) != previous["source_sha256"]:
        raise ValueError(f"Changed J input at {key(previous)}")
    summary, *_ = load_reference(paths, row)
    native = m_root / previous["work"] / "native.npz"
    weight = previous["weight_n"]
    if not native.resolve().is_relative_to(m_root) or summary["weight_n"] != weight:
        raise ValueError("Unpaired M trial")
    check = measured(paths["fit"], native, weight)
    check.update(diagnostics(native), **center_metrics(native, paths["episode"], "M"))
    if not check.items() <= previous["M"].items():
        raise ValueError(f"Changed M metrics at {key(previous)}")
    return {
        **{
            k: previous[k]
            for k in ("case", "fingers", "J", "K", "L", "weight_n", "object_mass_kg", "source_sha256")
        },
        "M": dict(previous["M"], **transfer_metrics(native, weight, allocated=False)),
        "common": common(previous),
        "m_record_sha256": previous["record_sha256"],
    }


def plan(args):
    m_root = args.input
    cfg = read(m_root / "config.json")
    if (
        cfg["arm"] != "M"
        or cfg["baseline"] != SOURCE_SETTINGS
        or cfg["settings"] != asdict(Settings())
        or cfg["pivot"] != "signed_commanded_arc_z"
    ):
        raise ValueError("Expected the original M comparison")
    source = Path(cfg["source"]).resolve()
    l_root = Path(cfg["comparison"]).resolve()
    l_cfg = read(l_root / "config.json")
    roots = [source, m_root, l_root, Path(l_cfg["comparison"]).resolve()]
    if any(args.output.is_relative_to(p) or p.is_relative_to(args.output) for p in roots):
        raise ValueError("Choose a separate N output outside J/K/L/M")
    if (
        cfg["code"] != code_hashes(ROOT / "experiments/dot_pivot")
        or l_cfg["native_code"] != code_hashes(ROOT / "video_grasps")
        or l_cfg["j_code"] != code_hashes(ROOT / "experiments/contact_ik")
        or l_cfg["k_code"] != code_hashes(ROOT / "experiments/contact_tracking")
        or l_cfg["code"] != code_hashes(ROOT / "experiments/lift_support")
        or l_cfg["source_config"] != digest(source / "config.json")
        or cfg["packages"] != {p: version(p) for p in ("numpy", "scipy", "mujoco")}
    ):
        raise ValueError("The archived controller, J inputs or simulation packages changed")
    rows = select(args, cfg)
    print(
        f"DOT {cfg['dot_total']}/{cfg['planned']} | J failures {cfg['failed']}/{cfg['dot_total']} | "
        f"N selected {len(rows)} | output {args.output}",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=min(4, args.workers)) as pool:
        jobs = list(pool.map(lambda r: identify(source, m_root, r), rows))
    print(
        f"Under 1 mm in J/K/L/M {sum(j['common'] for j in jobs)} | M successes {sum(j['M']['success'] for j in jobs)}"
    )
    return {
        **{
            k: cfg[k]
            for k in (
                "settings",
                "baseline",
                "planned",
                "dot_total",
                "failed",
                "by_hand",
                "packages",
                "pivot",
            )
        },
        "arm": "N",
        "source": str(source),
        "comparison": str(m_root),
        "scope": args.scope,
        "jobs": jobs,
        "allocation": asdict(AllocationSettings()),
        "code": code_hashes(Path(__file__).parent),
        "python": list(sys.version_info[:3]),
    }
