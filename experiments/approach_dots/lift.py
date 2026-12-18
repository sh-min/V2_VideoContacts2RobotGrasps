"""Settle the bare object first, then evaluate newly verified contacts with Q15."""

from copy import copy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from experiments.lift_distance import SETTINGS, report
from experiments.settle_first.placement import command, local_centers
from video_grasps.compare.placement import DotPlacement
from video_grasps.gpu_lift.heights import LEVELS
from video_grasps.initialization import settling
from video_grasps.stage03_surface_targets.dot_sets import screen, separate

Q15 = SETTINGS[1]


def _physical_scene(scene):
    key = scene.audit["physical_object_sha256"]
    if settling.fingerprint(scene.model) != key or not np.isclose(
        scene.model.body("object").mass[0], scene.audit["object_mass_kg"], atol=1e-12, rtol=1e-8
    ):
        raise ValueError("Physical scene or measured mass changed")
    return SimpleNamespace(xml=scene.xml, pose=scene.demo.pose, fingerprint=key)


def settled_scene(scene, cache=None):
    """Run the isolated CUDA prefix once per physical input, including G failures.

    Keep the input frame intact. Material observations and mesh witnesses are
    object-local. Table clearance, alignment, gravity and hand poses are not.
    """
    from experiments.settle_first import isolated

    original = _physical_scene(scene)
    key = (scene.item["case"], original.fingerprint, original.pose.tobytes())
    if cache is None:
        cache = {}
    if key not in cache:
        cache[key] = isolated.run(original, scene.model)
    history, warm = cache[key]
    if (
        history.shape != (151, 14)
        or warm.shape != (6,)
        or not np.isfinite(history).all()
        or not np.isfinite(warm).all()
        or not np.allclose(isolated.poses(history[:1])[0], original.pose, atol=1e-6, rtol=0)
    ):
        raise ValueError("Invalid free trajectory or initial pose")
    state = {
        "original_pose": original.pose.copy(),
        "free_state": history.copy(),
        "free_warmstart": warm.copy(),
    }

    demo = copy(scene.demo)
    demo.pose = isolated.poses(history[-1:])[0]
    demo.rotation, demo.origin = demo.pose[:3, :3], demo.pose[:3, 3]
    demo.center = demo.world(demo.vertices[demo.hull_ids]).mean(axis=0)
    demo.hashes = scene.demo.hashes.copy()
    placement = DotPlacement(scene.xml, demo, check_surface_gap=True)
    if settling.fingerprint(placement._model) != original.fingerprint:
        raise ValueError("Different physical model during post-settle screening")
    # Re-test *every* G site, including any previously rejected by the table.
    material = {k: scene.sites[k].copy() for k in ("point", "normal", "tri", "bary", "is_face")}
    sites = screen(material, demo.vertices, demo.faces, placement)
    return replace(scene, demo=demo, placement=placement, sites=sites, audit=scene.audit.copy()), state


def _verified_case(scene, targets):
    case = _physical_scene(scene)
    case.demo, case.report = scene.demo, scene.audit
    case.vertices, case.n = scene.demo.vertices, len(scene.binding.finger_names)
    case.targets, case.offsets = targets, targets["alignment_m"]
    if not np.array_equal(targets["finger_names"], scene.binding.finger_names) or not np.array_equal(
        targets["reference_pose"], case.pose
    ):
        raise ValueError("Expected the verified hand and settled target pose")
    sites = {
        "point": targets["point_object"],
        "normal": targets["normal_object"],
        "tri": targets["triangle_id"],
        "bary": targets["barycentric"],
    }
    checked = screen(sites, case.vertices, case.demo.faces, scene.placement)
    if (
        checked["point"].shape != (case.n, 3)
        or not np.all(checked["reason"] == "ok")
        or not separate(checked["point"], checked["center"], Q15.radius_m)
        or not np.allclose(checked["center"], local_centers(case), rtol=0, atol=1e-9)
    ):
        raise ValueError("Settled DOT sites or alignment changed after verification")
    return case


def _metrics(batch, vertices):
    from experiments.lift_distance.gpu import top_heights

    ix = report.samples(batch, 0, Q15)
    rot, pos = batch["rotation"][:, ix], batch["position"][:, ix]
    top = top_heights(vertices, rot, pos[:, :, 2])
    com = pos[0, :, 2] + rot[0, :, 2] @ batch["com_body"]
    batch["eval_indices"], batch["eval_top_z_m"] = ix[None], top
    metrics = report.score(batch, 0, ix, top[0], com)
    if not metrics["started"]:
        metrics.update(peak_cm=None, final_min_cm=None, table_return=False)
        for cm in LEVELS:
            for stage in ("reach", "hold", "strict"):
                metrics[f"{stage}_{cm}"] = False
    return metrics


def run(scene, targets, state):
    """Evaluate one path-verified set. The caller owns the hand and path checks."""
    from .lift_gpu import rollout

    case = _verified_case(scene, targets)
    # Q15 changes only the motion. Preserve the archived Q planner's 0.6 m/s²
    # target acceleration and measured mass when recomputing the new loads.
    loads, qp = command(case, scene.model)
    batch = rollout(case, loads, (state["free_state"], state["free_warmstart"]))
    weight = -scene.audit["object_mass_kg"] * scene.model.opt.gravity[2]
    if not np.isclose(float(batch["weight_n"]), weight, atol=0, rtol=1e-8):
        raise ValueError("Simulated weight does not match the measured input")
    batch.update(
        **{k: v.copy() for k, v in state.items()},
        settled_pose=case.pose.copy(),
        point_object=targets["point_object"].copy(),
        normal_object=targets["normal_object"].copy(),
        center_object=targets["aligned_centers_object_m"].copy(),
    )
    return batch, _metrics(batch, case.vertices), qp
