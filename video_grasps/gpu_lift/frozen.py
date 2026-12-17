"""Prepare matched DOT-only rollouts from completed Stage 1 targets."""

from pathlib import Path
from xml.etree import ElementTree

import mujoco
import numpy as np

from ..compare.dots import load_candidates
from ..compare.fit import make_scene
from ..compare.full import checkpoint, read
from ..compare.inputs import HANDS, Demo, load_hand
from ..compare.placement import DotPlacement
from ..dot_stage1 import generate, lift
from ..files import digest, save_npz
from ..initialization import settling
from ..stage03_surface_targets.dot_sets import screen, separate
from .force_qp import PRELOAD_ARMS, PlanningError, plan_forces, planning_mass
from .pilot import PilotCase


def _schedule(root, cases, hands):
    cfg = read(root / "config.json")
    manifest = read(root / "completed.json")
    if cfg["mode"] != "targets" or manifest["config"] != digest(root / "config.json"):
        raise ValueError("Expected a completed Stage 1 run")
    available = {}
    for job in cfg["jobs"]:
        item, digits = job["item"], job["hands"]
        name = item["case"]
        if (
            name in available
            or name != f"{item['object']}/{item['episode']}"
            or Path(name).parts != (item["object"], str(item["episode"]))
            or item["object"] == ".."
            or type(item["episode"]) is not int
            or not digits
            or len(set(digits)) != len(digits)
            or not set(digits) <= HANDS.keys()
        ):
            raise ValueError(f"Invalid Stage 1 job {name}")
        available[name] = job
    results = manifest["results"]
    expected = {f"{name}/{n}f" for name, job in available.items() for n in job["hands"]}
    if not expected or results.keys() != expected:
        raise ValueError("Stage 1 manifest does not match the case list")
    names = list(available) if cases is None else list(cases)
    if not names or len(names) != len(set(names)) or not set(names) <= available.keys():
        raise ValueError("Unknown, repeated or empty Stage 1 case selection")
    jobs = []
    for name in names:
        job = available[name]
        digits = job["hands"] if hands is None else list(hands)
        if not digits or len(set(digits)) != len(digits) or not set(digits) <= set(job["hands"]):
            raise ValueError(f"Invalid hand selection for {name}")
        jobs.append((job["item"], digits))
    return cfg, results, jobs


def frozen_plan(root: Path, cases=None, hands=None):
    """Check the manifest and list all requested pairs without starting physics."""
    _, _, jobs = _schedule(Path(root), cases, hands)
    return [(item["case"], n) for item, digits in jobs for n in digits]


def pending_recordings(todo, *, by_object):
    """Keep report order independent of the consecutive objects required by runner.batched."""
    names = list(dict.fromkeys(name for name, _ in todo))
    if by_object:
        # Sort only the recording IDs. Loading all demos before grouping exhausts RAM.
        names.sort(key=lambda name: name.partition("/")[0])
    return names


def _reference_demo(src, dest, item):
    """Load the verified, height-corrected Stage 1 pose without stepping the object."""
    folder = src.parent
    record = read(folder / "source.json")
    pose = folder / "reference_pose.npy"
    demo = Demo.from_recording(Path(record["recording"]), pose, item["episode"])
    if (
        record["case"] != item["case"]
        or record["pose_kind"] != "recorded_orientation"
        or demo.hashes != record["files"]
    ):
        raise ValueError(f"Changed Stage 1 recording for {item['case']}")
    # All hand scenes must reproduce the same physical object as the first verified hand.
    demo.support = {
        "initialized": True,
        "settling_checked": False,
        "pose_kind": record["pose_kind"],
        "pose_sha256": demo.hashes[pose.name],
        "source_sha256": digest(folder / "source.json"),
        "physical_object_sha256": read(src / "selection.json")["physical_object_sha256"],
    }
    checkpoint(dest / item["case"] / "support.json", demo.support)
    return demo


def _apply_mass(xml, reference, mass_kg):
    """Change only a freshly generated, verified Stage 1 scene. Recompile its inertia."""
    if not np.isfinite(mass_kg) or mass_kg <= 0:
        raise ValueError("Missing or invalid object mass")
    original = reference.body("object")
    tree = ElementTree.parse(xml)
    geom = tree.find("./worldbody/body[@name='object']/geom[@name='object_collision']")
    if geom is None or float(geom.get("mass")) != 0.12 or not np.isclose(original.mass[0], 0.12):
        raise ValueError("Expected the frozen 120 g scene")
    geom.set("mass", str(mass_kg))
    tree.write(xml, encoding="utf-8")
    model = mujoco.MjModel.from_xml_path(str(xml))
    body = model.body("object")
    if not (
        np.isclose(body.mass[0], mass_kg, rtol=1e-8, atol=1e-12)
        and np.allclose(body.ipos, original.ipos, rtol=0, atol=1e-10)
        and np.allclose(body.inertia, original.inertia * mass_kg / 0.12, rtol=1e-7, atol=1e-12)
    ):
        raise ValueError("Unexpected object mass, center or inertia after recompilation")
    return model


def _prepare_hand(
    src, dest, name, n, old, demo, binding, linkage_sha256, mass_kg=None, qp_arm=None, preload_n=None
):
    # Recheck the frozen sites at the selected initial pose. No IK or hand replay.
    folder = dest / name / f"{n}f"
    xml, model = make_scene(demo, binding, folder)
    fingerprint = settling.fingerprint(model)
    original = read(src / "selection.json")
    source_fingerprint = demo.support.get(
        "stage1_physical_object_sha256", demo.support["physical_object_sha256"]
    )
    if not fingerprint == original["physical_object_sha256"] == source_fingerprint:
        raise ValueError(f"Changed physical object for {name}/{n}f")
    if mass_kg is not None:
        model = _apply_mass(xml, model, mass_kg)
        fingerprint = settling.fingerprint(model)
        if "stage1_physical_object_sha256" not in demo.support:
            demo.support.update(
                stage1_physical_object_sha256=source_fingerprint,
                physical_object_sha256=fingerprint,
                object_mass_kg=mass_kg,
            )
            checkpoint(dest / name / "support.json", demo.support)
        elif fingerprint != demo.support["physical_object_sha256"]:
            raise ValueError(f"Inconsistent mass-adjusted hand scenes for {name}")
    with np.load(src / "targets.npz", allow_pickle=False) as saved:
        targets = dict(saved)
    roles = binding.hand.entry["human_fingers"]
    if (
        str(targets["selection_sha256"]) != old["selection_sha256"]
        or str(targets["geometry_sha256"]) != demo.hashes["geometry.npz"]
        or str(targets["model_sha256"]) != binding.hand.entry["source"]["model_sha256"]
        or not np.array_equal(targets["finger_names"], binding.finger_names)
        or not np.array_equal(targets["human_fingers"], roles)
    ):
        raise ValueError(f"Mismatched hand or targets for {name}/{n}f")
    placement = DotPlacement(folder / "scene.xml", demo)
    p, normals = targets["point_object"], targets["normal_object"]
    samples = {
        "point": p,
        "normal": normals,
        "tri": targets["triangle_id"],
        "bary": targets["barycentric"],
    }
    checked = screen(samples, demo.vertices, demo.faces, placement)
    if not (checked["reason"] == "ok").all() or not separate(p, checked["center"], placement.radius_m):
        if demo.support.get("settling_checked") is False:
            return None, "initial_collision"
        return None, "resting_collision"

    # Expand every candidate so CPU and GPU compare the same per-load decisions.
    com = demo.world(model.body("object").ipos)
    weight_n = float(-model.body_subtreemass[model.body("object").id] * model.opt.gravity[2])
    world = demo.world(p), normals @ demo.rotation.T, com
    if qp_arm is None:
        options = {} if mass_kg is None else {"weight_n": weight_n}
        loads = np.stack(list(load_candidates(*world, roles.index(0), **options)))
    else:
        # The scene and scoring always use the published mass, including arm C.
        try:
            loads, plan = plan_forces(
                *world, planning_mass(qp_arm, mass_kg), -model.opt.gravity[2], preload_n=preload_n
            )
        except PlanningError as exc:
            checkpoint(folder / "qp_error.json", {"arm": qp_arm, "error": str(exc)})
            return None, "qp_error"
        loads = loads[None, :]
    report = {
        "physical_object_sha256": fingerprint,
        "initial_probe_outward_offsets_m": checked["offset"].tolist(),
        "stage1_sha256": old["targets_sha256"],
        "linkage_sha256": linkage_sha256,
        "support": placement.support.solve(p, normals),
        "commands_n": loads.tolist(),
    }
    if mass_kg is not None:
        report.update(
            object_mass_kg=mass_kg,
            weight_n=weight_n,
            stage1_physical_object_sha256=original["physical_object_sha256"],
        )
    if qp_arm is not None:
        report["force_qp"] = dict(plan, arm=qp_arm)
    checkpoint(folder / "selection.json", report)
    targets.update(
        alignment_m=checked["offset"],
        aligned_centers_object_m=checked["center"],
        selection_sha256=digest(folder / "selection.json"),
    )
    save_npz(folder / "targets.npz", targets)
    return PilotCase(dest, name, n, demo, targets, loads, None, report), "ready"


def iter_frozen(
    root: Path,
    out: Path,
    cases=None,
    hands=None,
    *,
    pending=None,
    no_settle=False,
    masses=None,
    qp_arm=None,
    preload_n=None,
):
    """Yield one case or explicit skip per key. Reject corrupt data before simulation."""
    root, out = Path(root).resolve(), Path(out).resolve()
    cfg, results, jobs = _schedule(root, cases, hands)
    if masses is not None and not no_settle:
        raise ValueError("Mass comparisons start from the frozen reference pose")
    if qp_arm is not None and (qp_arm not in ("C", "D", *PRELOAD_ARMS) or masses is None):
        raise ValueError("Force QP requires a valid arm and HRDexDB simulation masses")
    if (qp_arm in PRELOAD_ARMS) != (preload_n is not None):
        raise ValueError("E and its damping variants require a normal preload")
    inputs = [root, *(Path(cfg[k]).resolve() for k in ("batch", "reference", "baseline") if k in cfg)]
    if any(out.is_relative_to(path) for path in inputs):
        raise ValueError("Use an output directory outside the Stage 1 inputs")
    dest = out / "_prepared"
    dest.mkdir(parents=True, exist_ok=False)
    bindings = {}
    for item, digits in jobs:
        name = item["case"]
        if pending is not None:
            digits = [n for n in digits if (name, n) in pending]
            if not digits:
                continue
        generate.verify_inputs(root / "dots" / name)
        records = {}
        for n in digits:
            key = f"{name}/{n}f"
            src = root / "dots" / key
            if digest(src / "result.json") != results[key]:
                raise ValueError(f"Changed Stage 1 result for {key}")
            old = read(src / "result.json")
            if (old["case"], old["fingers"], old["hand"]) != (name, n, HANDS[n]):
                raise ValueError(f"Mismatched Stage 1 result for {key}")
            lift.verify(src, old)
            records[n] = src, old

        (dest / name).mkdir(parents=True)
        if no_settle:
            demo = _reference_demo(records[digits[0]][0], dest, item)
        else:
            demo = lift.prepare(root / "dots", dest, item, config={"settling": settling.DEFAULTS})
        mass_kg = None
        if masses is not None:
            mass_kg = masses[item["object"]]
            if mass_kg is None:
                raise ValueError(f"Missing mass for {name}")
        for n, (src, old) in records.items():
            if not old["selection"]["placed"]:
                yield name, n, None, "no_stage1_targets"
            elif not demo.support["initialized"]:
                yield name, n, None, "unsettled"
            else:
                if n not in bindings:
                    bindings[n] = load_hand(n)
                case, status = _prepare_hand(
                    src,
                    dest,
                    name,
                    n,
                    old,
                    demo,
                    bindings[n],
                    cfg.get("linkage_sha256"),
                    mass_kg,
                    qp_arm,
                    preload_n,
                )
                yield name, n, case, status
