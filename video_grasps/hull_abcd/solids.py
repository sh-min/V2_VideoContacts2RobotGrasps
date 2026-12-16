"""Fine CoACD cache for the hull comparison, including non-solid fragment records."""

import fcntl
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def archive(vertices, faces, cache, options):
    """Use the exact mesh/options hash from compare.decomposition."""
    import numpy as np

    key = hashlib.sha256(json.dumps(options, sort_keys=True).encode())
    key.update(np.ascontiguousarray(vertices, np.float64).tobytes())
    key.update(np.ascontiguousarray(faces, np.int32).tobytes())
    return cache / (key.hexdigest() + ".npz")


def filtered(path):
    # Older readers must never mistake a filtered archive for an unfiltered one.
    return path.with_suffix(".solid-v1.npz")


def pack(parts):
    """Keep every valid solid in CoACD order. Record fragments with <4 vertices."""
    import numpy as np
    import trimesh

    if not parts:
        raise ValueError("CoACD returned no solid collision parts")
    fields, dropped = {}, []
    count = 0
    for index, (vertices, _) in enumerate(parts):
        v = np.asarray(vertices)
        if v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all():
            raise ValueError(f"Invalid CoACD vertices in part {index}")
        if len(v) < 4:
            dropped.append(index)
            fields[f"fragment_{index}"] = v
            continue
        hull = trimesh.convex.convex_hull(v)
        if not hull.is_volume or not np.isfinite(hull.vertices).all():
            raise ValueError(f"Invalid CoACD solid in part {index}")
        fields[f"v{count}"], fields[f"f{count}"] = hull.vertices, hull.faces
        count += 1
    if not count:
        raise ValueError("CoACD returned no solid collision parts")
    if dropped:
        fields.update(fragment_indices=dropped, raw_count=len(parts))
    return dict(count=count, **fields)


def decompose(vertices, faces, cache, options):
    """Share the original lock and reuse every existing unmodified decomposition."""
    import coacd
    import numpy as np

    from ..files import save_npz

    v = np.ascontiguousarray(vertices, np.float64)
    f = np.ascontiguousarray(faces, np.int32)
    path = archive(v, f, cache, options)
    cache.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file() and filtered(path).is_file():
            raise ValueError(f"Ambiguous collision archives for {path.stem}")
        if filtered(path).is_file():
            path = filtered(path)
        if not path.is_file():
            coacd.set_log_level("error")
            fields = pack(coacd.run_coacd(coacd.Mesh(v, f), **options))
            if "fragment_indices" in fields:
                path = filtered(path)
                print(
                    f"{path.name}: excluded non-solid parts {fields['fragment_indices']}"
                    f" of {fields['raw_count']}",
                    flush=True,
                )
            with TemporaryDirectory(dir=cache) as tmp:
                staged = Path(tmp) / "parts.npz"
                save_npz(staged, fields)
                staged.replace(path)
        with np.load(path, allow_pickle=False) as z:
            count = int(z["count"])
            indices = z["fragment_indices"].tolist() if "fragment_indices" in z else []
            if count < 1 or bool(indices) != path.name.endswith(".solid-v1.npz"):
                raise ValueError(f"Invalid fine archive: {path}")
            if indices and int(z["raw_count"]) != count + len(indices):
                raise ValueError(f"Inconsistent CoACD fragment count: {path}")
            parts = [(z[f"v{i}"], z[f"f{i}"]) for i in range(count)]
    return parts, path, indices
