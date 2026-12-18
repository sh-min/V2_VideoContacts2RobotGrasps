"""Bind a verified G contact set to the recorded, measured-mass I scene."""

import traceback
from pathlib import Path
from shutil import copyfile

import numpy as np

from experiments.contact_ik.replay import _Geometry
from experiments.reachable_dots import scene, study
from experiments.surface_workspace.study import METHOD
from video_grasps.compare.full import checkpoint, read
from video_grasps.compare.placement import DotPlacement
from video_grasps.files import digest
from video_grasps.gpu_lift.force_qp import plan_forces
from video_grasps.gpu_lift.mesh_study import PRELOAD_N
from video_grasps.gpu_lift.pilot import PilotCase
from video_grasps.initialization.settling import fingerprint
from video_grasps.stage03_surface_targets.dot_sets import screen, separate


def _copy(src, dst, expected):
    # Sibling hands share the same table-aligned pose and support metadata.
    if not dst.exists():
        copyfile(src, dst)
    if digest(dst) != expected:
        raise ValueError(f"Changed scene or placement file {dst}")


def _contacts(folder, hashes, pose):
    with np.load(folder / "targets.npz", allow_pickle=False) as archive:
        targets = dict(archive)
    with np.load(folder / "pose.npz", allow_pickle=False) as hand:
        if (
            str(targets["condition"]) != "after"
            or str(targets["selection_sha256"]) != hashes["placement_selection_sha256"]
            or str(hand["targets_sha256"]) != hashes["stage1_sha256"]
            or not np.array_equal(hand["finger_names"], targets["finger_names"])
            or not np.array_equal(hand["reference_pose"], pose)
            or not np.array_equal(targets["reference_pose"], pose)
        ):
            raise ValueError("G hand pose and DOT targets must share the original support frame")
    return targets


def _geometry(source, name, folder, audit):
    """Preserve the original vertices used in I's height metric, before MJCF rounding."""
    metadata = source / "sites/inputs" / name / "source.json"
    raw = read(metadata)
    path = Path(raw["recording"]) / "geometry.npz"
    if (
        digest(metadata) != audit["source_sha256"]
        or raw["case"] != name
        or digest(path) != audit["geometry_sha256"]
    ):
        raise ValueError("Changed recording geometry")
    with np.load(path, allow_pickle=False) as geometry:
        vertices, faces = geometry["object_vertices"], geometry["object_faces"]
    saved = folder.parent / "vertices.npy"
    if not saved.exists():
        np.save(saved, vertices, allow_pickle=False)
    elif not np.array_equal(np.load(saved, allow_pickle=False), vertices):
        raise ValueError("Different original vertices for hands in the same recording")
    pose = np.load(folder.parent / "reference_pose.npy", allow_pickle=False)
    return _Geometry(folder, pose, vertices), faces


def _prepare(source, placement, folder, job, site_job, sha, arm):
    name, n = job["case"], job["fingers"]
    placed = placement / "G"
    src = study.folder(placed, job)
    row = study.cached(placed, dict(job, arm="G"), sha)
    if not row or not row["placed"] or digest(source / "I/pairs" / name / f"{n}f.json") != job["record"]:
        raise ValueError("Expected a placed G result and its matching I record")

    # Read only the scene and physical metadata from I. Never use its targets or verdict.
    saved, original, support = scene._archive(source, site_job, n)
    files = read(src / "result.json")["files"]
    selected = read(src / "selection.json")
    audit = selected["collision"]
    if (
        selected["status"] != "placed"
        or not selected["pose"]["passed"]
        or selected["item"] != site_job["item"]
        or any(audit[k] != v for k, v in support.items())
        or audit["parts"] != saved["row"]["parts"]
        or row["mass_kg"] != audit["object_mass_kg"]
        or row["balanced"] != selected["support"]["balanced"]
    ):
        raise ValueError("G placement differs from its measured scene")

    for file in ("support.json", "reference_pose.npy"):
        _copy(original.parent / file, folder.parent / file, digest(original.parent / file))
    if digest(folder.parent / "reference_pose.npy") != audit["pose_sha256"]:
        raise ValueError("Changed table pose")
    _copy(original / "scene.xml", folder / "scene.xml", audit["scene_sha256"])
    _copy(src / "pose.npz", folder / "pose.npz", files["pose.npz"])
    _copy(src / "after.npz", folder / "targets.npz", files["after.npz"])
    demo, faces = _geometry(source, name, folder, audit)
    report = dict(
        support,
        case=name,
        fingers=n,
        parts=audit["parts"],
        scene_sha256=audit["scene_sha256"],
        vertices_sha256=digest(folder.parent / "vertices.npy"),
        geometry_sha256=audit["geometry_sha256"],
        linkage_sha256=audit["linkage_sha256"],
        position_result_sha256=digest(src / "result.json"),
        placement_selection_sha256=files["selection.json"],
        stage1_sha256=files["after.npz"],
        pose_result_sha256=files["pose.npz"],
        support=selected["support"],
    )
    targets = _contacts(folder, report, demo.pose)
    p, normals = targets["point_object"], targets["normal_object"]
    placement_check = DotPlacement(folder / "scene.xml", demo, check_surface_gap=True)
    model = placement_check._model
    samples = {"point": p, "normal": normals, "tri": targets["triangle_id"], "bary": targets["barycentric"]}
    checked = screen(samples, demo.vertices, faces, placement_check)
    if (
        p.shape != (n, 3)
        or any(str(targets[k]) != audit[k] for k in ("geometry_sha256", "haco_sha256", "model_sha256"))
        or str(targets["hand"]) != saved["row"]["hand"]
        or fingerprint(model) != report["physical_object_sha256"]
        or not (checked["reason"] == "ok").all()
        or not separate(p, checked["center"], placement_check.radius_m)
        or not np.allclose(checked["center"], targets["aligned_centers_object_m"], rtol=0, atol=1e-9)
        or not np.allclose(checked["offset"], targets["alignment_m"], rtol=0, atol=1e-9)
    ):
        raise ValueError("Cannot reproduce the frozen G sphere placement")

    # As in I, one QP is solved even for a nonzero static wrench residual.
    kg = report["object_mass_kg"]
    gravity = float(-model.opt.gravity[2])
    loads, qp = plan_forces(
        demo.world(p),
        normals @ demo.rotation.T,
        demo.world(model.body("object").ipos),
        kg,
        gravity,
        preload_n=PRELOAD_N,
    )
    report.update(
        weight_n=kg * gravity,
        initial_probe_outward_offsets_m=targets["alignment_m"].tolist(),
        force_qp=dict(qp, arm=arm),
        commands_n=[loads.tolist()],
    )
    checkpoint(folder / "selection.json", report)
    return PilotCase(folder.parents[2], name, n, demo, targets, loads[None], None, report)


def load_prepared(folder, name, n):
    """Reload a prepared case for a hand worker without rerunning selection or QP."""
    folder = Path(folder)
    report = read(folder / "selection.json")
    if (report["case"], report["fingers"]) != (name, n) or folder != folder.parents[2] / name / f"{n}f":
        raise ValueError("Wrong hand trial directory")
    for path, key in (
        (folder / "scene.xml", "scene_sha256"),
        (folder / "pose.npz", "pose_result_sha256"),
        (folder / "targets.npz", "stage1_sha256"),
        (folder.parent / "vertices.npy", "vertices_sha256"),
        (folder.parent / "reference_pose.npy", "pose_sha256"),
    ):
        if digest(path) != report[key]:
            raise ValueError(f"Changed prepared input {path}")
    pose = np.load(folder.parent / "reference_pose.npy", allow_pickle=False)
    demo = _Geometry(folder, pose, np.load(folder.parent / "vertices.npy", allow_pickle=False))
    targets = _contacts(folder, report, pose)
    loads = np.asarray(report["commands_n"], dtype=float)
    if (
        loads.shape != (1, n)
        or not np.isfinite(loads).all()
        or (loads <= 0).any()
        or not np.array_equal(report["initial_probe_outward_offsets_m"], targets["alignment_m"])
    ):
        raise ValueError("Invalid frozen QP command or probe alignment")
    return PilotCase(folder.parents[2], name, n, demo, targets, loads, None, report)


def iter_surface(source, placement, attempt, cases, *, pending, arm="G"):
    """Stream G placements in recording order, preserving pair-level preparation errors."""
    source, placement, attempt = (Path(p).resolve() for p in (source, placement, attempt))
    if any(attempt.is_relative_to(p) for p in (source, placement)):
        raise ValueError("Use a new lift directory outside both input archives")
    cfg = read(placement / "config.json")
    sha = digest(placement / "config.json")
    if (
        cfg["method"] != METHOD
        or Path(cfg["source"]).resolve() != source
        or digest(source / "sites/config.json") != cfg["source_config"]
        or digest(source / "sites/completed.json") != cfg["source_manifest"]
    ):
        raise ValueError("G and measured scene inputs disagree")
    site_jobs = {j["item"]["case"]: j for j in read(source / "sites/config.json")["jobs"]}
    jobs = {(j["case"], j["fingers"]): j for j in cfg["jobs"]}
    names, pending = list(cases), set(pending)
    if (
        len(names) != len(set(names))
        or not pending <= jobs.keys()
        or not {name for name, _ in pending} <= set(names)
        or any(Path(k).is_absolute() or len(Path(k).parts) != 2 or ".." in Path(k).parts for k in names)
        or any(n not in range(2, 6) for _, n in pending)
    ):
        raise ValueError("Unknown or invalid G recording or hand")
    root = attempt / "_prepared"
    root.mkdir(parents=True, exist_ok=False)
    for name in names:
        for n in range(2, 6):
            if (name, n) not in pending:
                continue
            folder = root / name / f"{n}f"
            folder.mkdir(parents=True)
            try:
                case = _prepare(source, placement, folder, jobs[name, n], site_jobs[name], sha, arm)
            except Exception:  # noqa: BLE001 - errors are individually retryable
                (folder / "prepare_error.log").write_text(traceback.format_exc(), encoding="utf-8")
                yield name, n, None, "prepare_error"
            else:
                yield name, n, case, "ready"
