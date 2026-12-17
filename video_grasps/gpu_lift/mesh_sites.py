"""D mesh contacts and bounded position refinement for measured-mass DOT lifts."""

from pathlib import Path
from xml.etree import ElementTree

import mujoco
import numpy as np

from ..compare import decomposition
from ..compare.fit import make_scene
from ..compare.full import checkpoint, read
from ..compare.inputs import Demo
from ..compare.placement import DotPlacement
from ..contact_position import __main__ as position
from ..contact_position import collision, worker
from ..dot_stage1 import generate
from ..files import digest, save_npz
from ..hull_abcd.worker import hand
from ..initialization import settling
from ..stage03_surface_targets.dot_sets import screen, separate
from ..stage05_lift.tabletop import _numbers
from .force_qp import PlanningError, check_preload, plan_forces
from .pilot import PilotCase


def plan(stage_root, pairs):
    """Bind the standard D + Position settings to the exact Stage 1 cohort."""
    stage_root = Path(stage_root)
    stage = read(stage_root / "config.json")
    manifest = read(stage_root / "completed.json")
    if stage["mode"] != "targets" or manifest["config"] != digest(stage_root / "config.json"):
        raise ValueError("Expected a completed Stage 1 run")
    pairs = list(pairs)
    available = {j["item"]["case"]: j for j in stage["jobs"]}
    if (
        not pairs
        or len(set(pairs)) != len(pairs)
        or any(name not in available or n not in available[name]["hands"] for name, n in pairs)
    ):
        raise ValueError("Expected distinct pairs from the Stage 1 selection")
    args = position.arguments([])
    args.batch, args.reference = Path(stage["batch"]), Path(stage["reference"])
    args.cases = list(dict.fromkeys(name for name, _ in pairs))
    args.fingers = sorted({n for _, n in pairs})
    cfg = position.plan(args)
    for key in ("reference_manifest", "linkage_sha256", "object_folds", "samples"):
        if stage[key] != cfg[key]:
            raise ValueError(f"Changed Stage 1 input: {key}")
    requested = set(pairs)
    for job in cfg["jobs"]:
        name = job["item"]["case"]
        if available[name]["item"] != job["item"]:
            raise ValueError(f"Changed Stage 1 recording for {name}")
        job["hands"] = [n for n in job["hands"] if (name, n) in requested]
        # All hands in a recording share the same pose and observation archive.
        key = f"{name}/{job['hands'][0]}f"
        original = stage_root / "dots" / key / "result.json"
        if digest(original) != manifest["results"][key]:
            raise ValueError(f"Changed Stage 1 result for {key}")
        job["stage1_source_sha256"] = read(original)["source_sha256"]
    if {(j["item"]["case"], n) for j in cfg["jobs"] for n in j["hands"]} != requested:
        raise ValueError("D + Position cohort differs from the requested pairs")
    return cfg


def prepare(root, cfg, workers, *, check_only=False):
    """Share the per-recording CPU queue and the resumable Position archive format."""
    root = Path(root)
    if read(root / "config.json") != cfg:
        raise ValueError("Changed D + Position settings")
    if check_only or (root / "completed.json").is_file():
        rows, pending = position.pending(root, cfg)
        for job in cfg["jobs"]:
            source = root / "inputs" / job["item"]["case"] / "source.json"
            if source.is_file() and digest(source) != job["stage1_source_sha256"]:
                raise ValueError(f"Changed recording since Stage 1: {source}")
        return rows, pending
    position.evaluate(root, cfg, workers)


def _measured_scene(xml, reference, mass_kg):
    """Compound parts are massless. Scale the one explicit rigid-body inertia."""
    original = reference.body("object")
    tree = ElementTree.parse(xml)
    inertial = tree.find("./worldbody/body[@name='object']/inertial")
    if inertial is None or not np.isclose(original.mass[0], 0.12):
        raise ValueError("Expected the 120 g D + Position rigid body")
    inertia = original.inertia * (mass_kg / original.mass[0])
    inertial.set("mass", str(mass_kg))
    inertial.set("diaginertia", _numbers(inertia))
    tree.write(xml, encoding="utf-8")
    model = mujoco.MjModel.from_xml_path(str(xml))
    body = model.body("object")
    if not (
        np.isclose(body.mass[0], mass_kg, rtol=1e-8, atol=1e-12)
        and np.allclose(body.ipos, original.ipos, rtol=0, atol=1e-10)
        and np.allclose(body.iquat, original.iquat, rtol=0, atol=1e-10)
        and np.allclose(body.inertia, inertia, rtol=1e-7, atol=1e-12)
    ):
        raise ValueError("Unexpected compound mass, center or inertia after recompilation")
    return model


def _at_table(folder, demo, model, saved, original_hash):
    """Align the compiled CoACD support to the plane once for all hands, without settling."""
    fingerprint = settling.fingerprint(model)
    if hasattr(demo, "support"):
        if (
            fingerprint != demo.support["physical_object_sha256"]
            or original_hash != demo.support["stage1_physical_object_sha256"]
            or saved["parts_sha256"] != demo.support["parts_sha256"]
        ):
            raise ValueError("Inconsistent compound hand scenes")
        return
    shift = -settling.bottom(settling.collision_vertices(model), demo.pose)
    demo.pose[2, 3] += shift  # demo.origin is a view of demo.pose.
    demo.center[2] += shift
    demo.pose_path = folder / "reference_pose.npy"
    generate.save_pose(demo.pose_path, demo.pose)
    demo.hashes[demo.pose_path.name] = digest(demo.pose_path)
    demo.support = {
        "initialized": True,
        "settling_checked": False,
        "pose_kind": "recorded_orientation",
        "pose_sha256": demo.hashes[demo.pose_path.name],
        "source_sha256": saved["source_sha256"],
        "stage1_physical_object_sha256": original_hash,
        "physical_object_sha256": fingerprint,
        "object_mass_kg": float(model.body("object").mass[0]),
        "parts_sha256": saved["parts_sha256"],
        "table_shift_m": shift,
    }
    checkpoint(folder / "support.json", demo.support)


def _prepare_hand(src, dest, demo, reference_pose, saved, linkage, mass_kg, preload_n, arm):
    row = saved["row"]
    name, n = row["case"], row["fingers"]
    binding = hand(n)
    with np.load(src / "after.npz", allow_pickle=False) as archive:
        targets = dict(archive)
    if (
        str(targets["condition"]) != "after"
        or str(targets["selection_sha256"]) != saved["files"]["selection.json"]
        or str(targets["geometry_sha256"]) != demo.hashes["geometry.npz"]
        or str(targets["haco_sha256"]) != demo.hashes["haco_reference.npz"]
        or str(targets["model_sha256"]) != binding.hand.entry["source"]["model_sha256"]
        or str(targets["hand"]) != binding.hand.name
        or not np.array_equal(targets["reference_pose"], reference_pose)
        or not np.array_equal(targets["finger_names"], binding.finger_names)
        or not np.array_equal(targets["human_fingers"], binding.hand.entry["human_fingers"])
    ):
        raise ValueError(f"Mismatched D + Position targets for {name}/{n}f")

    folder = dest / name / f"{n}f"
    parts, _ = collision.read_solids(Path(saved["archive"]))
    xml, hull = make_scene(demo, binding, folder)
    original = decomposition.compound_scene(xml, hull, parts)
    original_hash = settling.fingerprint(original)
    audit = read(src / "selection.json")["collision"]
    if (
        original_hash != audit["physical_object_sha256"]
        or saved["parts_sha256"] != audit["parts_sha256"]
        or len(parts) != row["parts"]
    ):
        raise ValueError(f"Changed D + Position collider for {name}/{n}f")
    model = _measured_scene(xml, original, mass_kg)
    _at_table(dest / name, demo, model, saved, original_hash)
    placement = DotPlacement(xml, demo, check_surface_gap=True)
    p, normals = targets["point_object"], targets["normal_object"]
    samples = {
        "point": p,
        "normal": normals,
        "tri": targets["triangle_id"],
        "bary": targets["barycentric"],
    }
    checked = screen(samples, demo.vertices, demo.faces, placement)
    if not (checked["reason"] == "ok").all() or not separate(p, checked["center"], placement.radius_m):
        return None, "initial_collision"

    # Only placement gates a lift. Even a residual static wrench gets one measured-mass QP.
    gravity = float(-model.opt.gravity[2])
    try:
        loads, qp = plan_forces(
            demo.world(p),
            normals @ demo.rotation.T,
            demo.world(model.body("object").ipos),
            mass_kg,
            gravity,
            preload_n=preload_n,
        )
    except PlanningError as exc:
        checkpoint(folder / "qp_error.json", {"arm": arm, "error": str(exc)})
        return None, "qp_error"
    loads = loads[None, :]
    report = dict(
        demo.support,
        parts=len(parts),
        geometry_sha256=demo.hashes["geometry.npz"],
        position_result_sha256=digest(src / "result.json"),
        stage1_sha256=saved["files"]["after.npz"],
        linkage_sha256=linkage,
        initial_probe_outward_offsets_m=checked["offset"].tolist(),
        weight_n=mass_kg * gravity,
        support=placement.support.solve(p, normals),
        force_qp=dict(qp, arm=arm),
        commands_n=loads.tolist(),
    )
    checkpoint(folder / "selection.json", report)
    targets.update(
        reference_pose=demo.pose,
        source_reference_pose=reference_pose,
        alignment_m=checked["offset"],
        aligned_centers_object_m=checked["center"],
        selection_sha256=digest(folder / "selection.json"),
    )
    save_npz(folder / "targets.npz", targets)
    return PilotCase(dest, name, n, demo, targets, loads, None, report), "ready"


def iter_mesh(root, attempt, cases, *, pending, masses, preload_n, arm="I"):
    """Stream the requested verified pairs, including explicit placement failures."""
    root, attempt = Path(root).resolve(), Path(attempt).resolve()
    cfg = read(root / "config.json")
    if cfg["mode"] != "contact_position" or arm != "I" or attempt.is_relative_to(root):
        raise ValueError("Expected an independent lift attempt from D + Position")
    check_preload(preload_n)
    config_hash = digest(root / "config.json")
    manifest = read(root / "completed.json") if (root / "completed.json").is_file() else None
    if manifest is not None and manifest["config"] != config_hash:
        raise ValueError("Changed D + Position manifest")
    jobs = {j["item"]["case"]: j for j in cfg["jobs"]}
    names, pending = list(cases), set(pending)
    if (
        len(names) != len(set(names))
        or not set(names) <= jobs.keys()
        or not pending <= {(name, n) for name in names for n in jobs[name]["hands"]}
    ):
        raise ValueError("Unknown or repeated D + Position recording or hand")
    dest = attempt / "_prepared"
    dest.mkdir(parents=True, exist_ok=False)
    for name in names:
        job = jobs[name]
        digits = [n for n in job["hands"] if (name, n) in pending]
        if not digits:
            continue
        item = job["item"]
        mass_kg = masses[item["object"]]
        if mass_kg is None or not np.isfinite(mass_kg) or mass_kg <= 0:
            raise ValueError(f"Missing or invalid measured mass for {name}")
        _, missing = worker.cached(root, dict(job, hands=digits), config_hash)
        if missing:
            raise ValueError(f"Missing D + Position results for {name}: {missing}")
        inputs = root / "inputs" / name
        source = read(inputs / "source.json")
        demo = Demo.from_recording(Path(source["recording"]), inputs / "reference_pose.npy", item["episode"])
        if (
            digest(inputs / "source.json") != job["stage1_source_sha256"]
            or source["case"] != name
            or demo.hashes != source["files"]
            or source["pose_kind"] != "recorded_orientation"
        ):
            raise ValueError(f"Changed recording for {name}")
        reference_pose = demo.pose.copy()
        (dest / name).mkdir(parents=True)
        for n in digits:
            src = worker.folder(root, name, n)
            key = f"{name}/{n}f"
            if manifest is not None and digest(src / "result.json") != manifest["pairs"][key]:
                raise ValueError(f"Changed D + Position result for {key}")
            saved = read(src / "result.json")
            if not saved["row"]["after_placed"]:
                yield name, n, None, "no_stage1_targets"
                continue
            case, status = _prepare_hand(
                src, dest, demo, reference_pose, saved, cfg["linkage_sha256"], mass_kg, preload_n, arm
            )
            yield name, n, case, status
