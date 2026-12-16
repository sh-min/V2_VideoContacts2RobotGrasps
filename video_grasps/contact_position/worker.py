"""One immutable initial KP selection and one position search per recording/hand."""

import traceback
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..compare import decomposition
from ..compare.full import checkpoint, read
from ..dot_stage1 import generate
from ..files import digest, save_npz
from ..hull_abcd import geometry, selection
from ..hull_abcd.worker import hand
from .collision import collider
from .optimize import axis_deficit, optimize


def folder(root, case, n):
    return root / "pairs" / case / f"{n}f"


def cached(root, job, config_hash):
    """Validate committed pairs on resume before scheduling any new work."""
    case = job["item"]["case"]
    source = root / "inputs" / case / "source.json"
    if source.exists():
        generate.verify_inputs(source.parent)
    rows, pending = [], []
    for n in job["hands"]:
        path = folder(root, case, n)
        if not (path / "result.json").is_file():
            pending.append(n)
            continue
        saved = read(path / "result.json")
        row = saved["row"]
        expected = {"selection.json"}
        if row["before_placed"]:
            expected.update(["before.npz", "after.npz"])
        if (
            saved["config_sha256"] != config_hash
            or saved["source_sha256"] != digest(source)
            or (row["case"], row["fingers"]) != (case, n)
            or saved["files"].keys() != expected
            or any(digest(path / name) != sha for name, sha in saved["files"].items())
            or digest(saved["archive"]) != saved["parts_sha256"]
        ):
            raise ValueError(f"Changed position checkpoint: {path}")
        rows.append(row)
    return rows, pending


def measure(targets, report, support, parts):
    row = selection.measure(targets, report, support)
    if targets is None:
        return row
    p, n = targets["point_object"], targets["normal_object"]
    near = decomposition.part_normals(parts, p)
    cos = np.sum(near * n, axis=1)
    angles = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    report["part_angles_deg"] = angles.tolist()
    loads = -np.sum(n * np.asarray(report["support"]["forces_object_n"]), axis=1)
    report["normal_loads_n"] = loads.tolist()
    row.update(
        axis_deficit=axis_deficit(p, n, support),
        max_part_angle_deg=float(angles.max()),
        opposite_part=bool((cos < 0).any()),
        upper_bound_active=bool(
            loads.max() >= support.limit_n / np.sqrt(1 + support.mu**2) - 1.0e-6
        ),
    )
    return row


def record(root, cfg, item, n, demo, sites, placement, parts, audit):
    case = item["case"]
    binding = hand(n)
    initial, kp = selection.select(
        demo, binding, sites, placement, "mesh", dict(item, fingers=n), cfg
    )
    before = measure(initial, kp, placement.support, parts)
    optimized = None
    if initial is None:
        # No location exists to refine. This is a paired placement failure.
        after = before.copy()
        search = {"status": "no_initial_set"}
    else:
        optimized, search = optimize(demo, binding, initial, placement, cfg)
        after = measure(optimized, search, placement.support, parts)
    row = {
        "case": case,
        "object": item["object"],
        "split": item["split"],
        "fingers": n,
        "hand": binding.hand.name,
        "parts": len(parts),
        "omitted_parts": len(audit["omitted_raw_indices"]),
    }
    for label, metrics in (("before", before), ("after", after)):
        row.update({label + "_" + k: v for k, v in metrics.items()})
    if initial is not None:
        row.update(
            mean_move_mm=float(np.mean(search["displacement_mm"])),
            max_move_mm=max(search["displacement_mm"]),
            tested_sets=search["tested_sets"],
        )
    path = folder(root, case, n)
    path.mkdir(parents=True, exist_ok=True)
    checkpoint(
        path / "selection.json",
        {"case": case, "fingers": n, "collision": audit, "before": kp, "after": search},
    )
    files = {"selection.json": digest(path / "selection.json")}
    if initial is not None:
        for label, targets in (("before", initial), ("after", optimized)):
            name = label + ".npz"
            with TemporaryDirectory(dir=path) as tmp:
                staged = Path(tmp) / name
                save_npz(
                    staged,
                    dict(
                        targets,
                        reference_pose=demo.pose,
                        condition=label,
                        selection_sha256=files["selection.json"],
                    ),
                )
                staged.replace(path / name)
            files[name] = digest(path / name)
    checkpoint(
        path / "result.json",
        {
            "row": row,
            "files": files,
            "config_sha256": cfg["config_sha256"],
            "source_sha256": demo.source_sha256,
            "archive": audit["archive"],
            "parts_sha256": audit["parts_sha256"],
        },
    )
    return row


def failure(case, n, stage, exc):
    return {
        "case": case,
        "fingers": n,
        "stage": stage,
        "error": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc(),
    }


def group(root, cfg, job):
    item = job["item"]
    case = item["case"]
    rows, errors = [], []
    stage = "input"
    try:
        (root / "inputs" / case).mkdir(parents=True, exist_ok=True)
        demo = generate.prepare(Path(cfg["batch"]), root / "inputs", item)
        stage = "collision"
        placement, parts, audit = collider(root, cfg, job, demo, hand(job["hands"][0]))
        stage = "observations"
        decomposition.material_observations(demo)
        raw = geometry.samples(demo, cfg["samples"])
        sites = geometry.checked_sites(demo, raw, "mesh", parts, placement)
    except Exception as exc:  # noqa: BLE001 - preserve the traceback for this recording
        return [], [failure(case, n, stage, exc) for n in job["hands"]]
    for n in job["hands"]:
        try:
            rows.append(
                record(root, cfg, item, n, demo, sites, placement, parts, audit)
            )
        except Exception as exc:  # noqa: BLE001 - other hands are independent
            errors.append(failure(case, n, "contact_position", exc))
    return rows, errors
