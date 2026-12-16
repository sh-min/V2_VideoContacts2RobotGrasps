"""Read the D cache without modifying it. Both conditions share one solid collider."""

import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..compare import decomposition
from ..compare.fit import make_scene
from ..compare.placement import DotPlacement
from ..files import digest, save_npz
from ..hull_abcd import solids
from ..initialization.settling import fingerprint


def input_archive(cfg, job):
    attempt = Path(cfg["batch"]) / job["item"]["source"]
    with np.load(
        attempt / attempt.parent.name / "geometry.npz", allow_pickle=False
    ) as g:
        return solids.archive(
            g["object_vertices"],
            g["object_faces"],
            Path(cfg["cache"]),
            cfg["decomposition"]["fine"],
        )


def source(path):
    matches = [p for p in (path, solids.filtered(path)) if p.is_file()]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous CoACD cache for {path.name}")
    return {"name": matches[0].name, "sha256": digest(matches[0])} if matches else None


def solid(v):
    if v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all():
        raise ValueError("Invalid CoACD vertices")
    # Eight vertices can still form a plane. Test before hull construction,
    # and after conversion to the precision used for collision vertices.
    if len(v) < 4:
        return False
    for points in (v.astype(float), v.astype(np.float32).astype(float)):
        if np.linalg.matrix_rank(points - points[0]) < 3:
            return False
    return True


def read_solids(path):
    with np.load(path, allow_pickle=False) as z:
        count = int(z["count"])
        old = z["fragment_indices"].tolist() if "fragment_indices" in z else []
        raw = int(z["raw_count"]) if "raw_count" in z else count
        ids = [i for i in range(raw) if i not in old]
        if len(ids) != count or len(old) + count != raw:
            raise ValueError(f"Invalid part index mapping in {path}")
        parts, flat = [], []
        for i in range(count):
            v = z[f"v{i}"]
            if not solid(v):
                flat.append(i)
                continue
            f = z[f"f{i}"]
            if (
                f.ndim != 2
                or f.shape[1] != 3
                or len(f) < 4
                or f.dtype.kind not in "iu"
                or f.min() < 0
                or f.max() >= len(v)
            ):
                raise ValueError(f"Invalid triangles in part {i} of {path}")
            parts.append((v, f))
    if not parts:
        raise ValueError(f"No 3D CoACD parts remain in {path}")
    return parts, {
        "raw_parts": raw,
        "parts": len(parts),
        "omitted_in_archive": old,
        "planar_archive_indices": flat,
        "omitted_raw_indices": sorted(old + [ids[i] for i in flat]),
    }


def fresh(v, f, options, path):
    """Prepare an uncached mesh once in the new experiment's private directory."""
    import coacd

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            return
        coacd.set_log_level("error")
        parts = coacd.run_coacd(
            coacd.Mesh(
                np.ascontiguousarray(v, np.float64), np.ascontiguousarray(f, np.int32)
            ),
            **options,
        )
        dropped = [
            i for i, (points, _) in enumerate(parts) if not solid(np.asarray(points))
        ]
        fields = solids.pack([part for i, part in enumerate(parts) if i not in dropped])
        fields.update(
            raw_count=len(parts), fragment_indices=np.asarray(dropped, dtype=int)
        )
        with TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / "parts.npz"
            save_npz(staged, fields)
            staged.replace(path)


def collider(root, cfg, job, demo, binding):
    options = cfg["decomposition"]["fine"]
    path = solids.archive(demo.vertices, demo.faces, Path(cfg["cache"]), options)
    if path.name != job["mesh_key"]:
        raise ValueError("Changed mesh since planning")
    entry = cfg["imports"][path.name]
    if entry is None:
        path = root / "parts" / path.name
        fresh(demo.vertices, demo.faces, options, path)
        archive_hash = digest(path)
    else:
        path = path.with_name(entry["name"])
        archive_hash = digest(path)
        if archive_hash != entry["sha256"]:
            raise ValueError("Changed CoACD archive")
    parts, audit = read_solids(path)
    with TemporaryDirectory() as tmp:
        xml, model = make_scene(demo, binding, Path(tmp))
        model = decomposition.compound_scene(xml, model, parts)
        placement = DotPlacement(xml, demo, check_surface_gap=True)
        audit.update(
            physical_object_sha256=fingerprint(model),
            archive=str(path),
            parts_sha256=archive_hash,
        )
    return placement, parts, audit
