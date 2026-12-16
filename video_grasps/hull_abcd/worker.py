"""Importable spawned workers, grouped by recording to share collision tests."""

from copy import copy
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..compare import decomposition
from ..compare.fit import make_scene
from ..compare.full import checkpoint, read
from ..compare.inputs import load_hand
from ..compare.placement import DotPlacement
from ..dot_stage1 import generate
from ..files import digest, save_npz
from ..initialization.settling import fingerprint
from . import geometry, selection, solids


@lru_cache(maxsize=4)
def hand(n):
    return load_hand(n)


def collider(config, demo, name, n):
    parts, archive, fragments = None, None, []
    if name == "fine":
        parts, archive, fragments = solids.decompose(
            demo.vertices,
            demo.faces,
            Path(config["cache"]),
            config["decomposition"][name],
        )
    elif name != "hull":
        parts, archive = decomposition.decompose(
            demo.vertices,
            demo.faces,
            Path(config["cache"]),
            config["decomposition"][name],
        )
    # DotPlacement extracts the object and table, removing the hand. Every hand
    # consequently shares the same scene, pose, mass properties and clearance tests.
    with TemporaryDirectory() as tmp:
        xml, model = make_scene(demo, hand(n), Path(tmp))
        if parts is not None:
            model = decomposition.compound_scene(xml, model, parts)
        placement = DotPlacement(xml, demo, check_surface_gap=parts is not None)
        body_hash = fingerprint(model)
    verts = demo.vertices if parts is None else np.vstack([v for v, _ in parts])
    info = {
        "collider": name,
        "parts": 1 if parts is None else len(parts),
        "physical_object_sha256": body_hash,
        "bottom_m": float(demo.world(verts)[:, 2].min()),
        "radius_m": placement.radius_m,
        "alignment_limit_m": placement.alignment_m,
    }
    if archive is not None:
        info.update(parts_file=archive.name, parts_sha256=digest(archive))
    if fragments:
        info.update(fragment_indices=fragments, raw_parts=len(parts) + len(fragments))
    return placement, parts, info


def cache_row(folder, cfg, source, key):
    path = folder / "result.json"
    if not path.is_file():
        return None
    saved = read(path)
    row = saved["row"]
    if (
        saved["config_sha256"] != cfg["config_sha256"]
        or (
            "solid_resume_sha256" in saved
            and saved["solid_resume_sha256"] != cfg.get("solid_resume_sha256")
        )
        or saved["source_sha256"] != source
        or (row["arm"], row["case"], row["fingers"]) != key
        or saved["selection_sha256"] != digest(folder / "selection.json")
    ):
        raise ValueError(f"Changed checkpoint: {folder}")
    if row["placed"] != (folder / "targets.npz").exists() or (
        row["placed"] and saved["targets_sha256"] != digest(folder / "targets.npz")
    ):
        raise ValueError(f"Changed DOTs: {folder}")
    if "parts_file" in saved:
        archive = Path(cfg["cache"]) / saved["parts_file"]
        if digest(archive) != saved["parts_sha256"]:
            raise ValueError(f"Changed collision geometry: {archive}")
    return row


def record(
    folder, demo, item, arm, n, config, placement, info, sites, directions, parts
):
    folder.mkdir(parents=True, exist_ok=True)
    source, normal, _ = config["methods"][arm]
    binding = hand(n)
    roles = binding.hand.entry["human_fingers"]
    matched, opposing = geometry.opposition(directions[normal], roles)
    _, material = geometry.opposition(directions["mesh"], roles)
    _, collision = geometry.opposition(directions[info["collider"]], roles)
    row = {
        "arm": arm,
        "case": item["case"],
        "object": item["object"],
        "episode": item["episode"],
        "split": item["split"],
        "fingers": n,
        "hand": binding.hand.name,
        "projection": source,
        "normals": normal,
        "collider": info["collider"],
        "parts": info["parts"],
        "bottom_m": info["bottom_m"],
        "matched_frames": matched,
        "collision_opposed_frames": collision,
        "mesh_opposed_frames": material,
        "opposed_frames": opposing,
        "observed_opposition": 2 * opposing > matched if matched else None,
    }
    targets, report = selection.select(
        demo, binding, sites, placement, source, dict(item, fingers=n), config
    )
    row.update(selection.measure(targets, report, placement.support))
    if "fragment_indices" in info:
        row["excluded_fragments"] = len(info["fragment_indices"])
    if targets is not None and parts is not None:
        # Contact selection uses the commanded normals. Log any disagreement
        # with the nearest part triangle separately, without changing the target.
        near = decomposition.part_normals(parts, targets["point_object"])
        cosine = np.sum(targets["normal_object"] * near, axis=1)
        angles = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
        row.update(
            max_part_angle_deg=float(angles.max()),
            opposite_part=bool((cosine < 0).any()),
        )
        report.update(
            nearest_part_normals=near.tolist(), part_angles_deg=angles.tolist()
        )
    row.update(
        valid_sites=report["screening"].get("ok", 0),
        shortlist=report.get("shortlist_size", 0),
    )
    report.update(
        info,
        arm=arm,
        case=item["case"],
        fingers=n,
        source_sha256=demo.source_sha256,
        projection=source,
        normals=normal,
        pose_kind="recorded_orientation",
    )
    checkpoint(folder / "selection.json", report)
    saved = {
        "row": row,
        "config_sha256": config["config_sha256"],
        "source_sha256": demo.source_sha256,
        "selection_sha256": digest(folder / "selection.json"),
    }
    if "solid_resume_sha256" in config:
        saved["solid_resume_sha256"] = config["solid_resume_sha256"]
    if "parts_file" in info:
        saved.update(parts_file=info["parts_file"], parts_sha256=info["parts_sha256"])
    if targets is not None:
        targets.update(
            reference_pose=demo.pose,
            arm=arm,
            selection_sha256=saved["selection_sha256"],
        )
        # A worker may have stopped between writing targets and committing the row.
        with TemporaryDirectory(dir=folder) as tmp:
            path = Path(tmp) / "targets.npz"
            save_npz(path, targets)
            path.replace(folder / "targets.npz")
        saved["targets_sha256"] = digest(folder / "targets.npz")
    checkpoint(folder / "result.json", saved)
    return row


def group(root, config, job):
    item = job["item"]
    case = item["case"]
    raw = root / "inputs" / case
    manifest = raw / "source.json"
    if manifest.exists():
        generate.verify_inputs(raw)
    source_hash = digest(manifest) if manifest.exists() else None
    rows, pending = [], {}
    for arm in config["methods"]:
        for n in job["hands"]:
            folder = root / arm / case / f"{n}f"
            row = cache_row(folder, config, source_hash, (arm, case, n))
            if row is None:
                pending.setdefault(arm, []).append(n)
            else:
                rows.append(row)
    if not pending:
        return rows

    raw.mkdir(parents=True, exist_ok=True)
    base = generate.prepare(Path(config["batch"]), root / "inputs", item)
    demos = {"hull": base}
    if any(config["methods"][arm][0] == "mesh" for arm in pending):
        demos["mesh"] = copy(base)
        decomposition.material_observations(demos["mesh"])
    sites = geometry.samples(base, config["samples"])
    obs = geometry.reference_observations(base)
    directions = {"mesh": geometry.direction_counts(base, obs, "mesh", None)}
    colliders = {}
    for arm, hands in pending.items():
        source, normal, name = config["methods"][arm]
        if name not in colliders:
            colliders[name] = collider(config, base, name, hands[0])
        placement, parts, info = colliders[name]
        if name not in directions:
            proxy = "hull" if parts is None else "parts"
            directions[name] = geometry.direction_counts(base, obs, proxy, parts)
        if normal == "parts":
            directions["parts"] = directions[name]
        checked = geometry.checked_sites(base, sites, normal, parts, placement)
        for n in hands:
            folder = root / arm / case / f"{n}f"
            rows.append(
                record(
                    folder,
                    demos[source],
                    item,
                    arm,
                    n,
                    config,
                    placement,
                    info,
                    checked,
                    directions,
                    parts,
                )
            )
    return rows
