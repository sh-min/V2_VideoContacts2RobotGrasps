"""One atomic checkpoint per four-way replay. The source remains read-only."""

import traceback
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.approach_dots.cohort import key
from experiments.reachable_dots.study import folder
from video_grasps.compare.full import checkpoint, read
from video_grasps.files import digest, save_npz

from . import PLANS, inputs, replay


def error_path(root, job):
    return root / "errors" / f"{key(job)}.log"


def cached(root, job, sha):
    path = folder(root, job)
    if not path.exists():
        return None
    saved = read(path / "result.json")
    if (
        saved["config"] != sha
        or saved["job"] != job
        or set(saved["rows"]) != set(PLANS)
        or set(saved["files"]) != {"batch.npz", "qp.json"}
        or any(digest(path / k) != v for k, v in saved["files"].items())
    ):
        raise ValueError(f"Changed QP limits checkpoint at {path}")
    return saved["rows"]


def process(root, job, sha, device):
    import warp as wp

    log = error_path(root, job)
    try:
        wp.config.quiet = True
        wp.init()
        case, reference = inputs.load(job)
        with wp.ScopedDevice(device):
            batch, plans, rows = replay.run(case, job, reference)
        path = folder(root, job)
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temp:
            staging = Path(temp)
            save_npz(staging / "batch.npz", batch)
            checkpoint(staging / "qp.json", plans)
            files = {k: digest(staging / k) for k in ("batch.npz", "qp.json")}
            checkpoint(staging / "result.json", {"config": sha, "job": job, "files": files, "rows": rows})
            staging.rename(path)
        log.unlink(missing_ok=True)
        return rows
    except Exception:  # noqa: BLE001 - keep the complete error per pair for a retry.
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(traceback.format_exc(), encoding="utf-8")
        return None
