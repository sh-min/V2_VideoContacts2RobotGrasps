"""Common-wrist DOT search with independent tilt-shift and lift-ranking arms."""

from dataclasses import replace
from time import perf_counter

import numpy as np

from experiments.reachable_dots.proposals import (
    FIELDS,
    Proposal,
    attention,
    equilibrium,
)
from experiments.surface_workspace.match import match
from experiments.surface_workspace.search import (
    WRISTS_PER_GUIDE,
    _diverse_branches,
    _evidence,
    _guides,
    _join,
    _wrists,
)
from experiments.surface_workspace.seeds import Pose, mismatch

from .physics import batch_lift_scores, offset_mm, wrist_shift


def _hypotheses(seeds, points, normals, guides, shift, log, world):
    """Keep G's per-guide budget and change wrist hypotheses only, never surface points."""
    if not shift:
        return _wrists(seeds, points, normals, guides)
    rotations, translations = [], []
    for ids in guides:
        rots, origins = _wrists(seeds, points, normals, [ids])
        if not len(rots):
            continue
        delta = wrist_shift(seeds.scene.placement.support, points[ids], normals[ids], **world)
        distance = float(np.linalg.norm(delta))
        log["guide_shift_mm"].append(1000 * distance)
        scales = (0.0, 0.5, 1.0, 2.0) if distance > 1e-6 else (0.0,)
        # Interleave offsets in order of the collision-screened wrist fits.
        for j in range(min(WRISTS_PER_GUIDE, len(rots) * len(scales))):
            i, k = divmod(j, len(scales))
            rotations.append(rots[i])
            translations.append(origins[i] + scales[k] * delta)
            log["shifted_wrists"] += int(k > 0)
    return np.asarray(rotations), np.asarray(translations)


def _groups(seeds, rotations, shifts, sites, costs, log):
    """Yield verified combinations grouped by their common sampled wrist."""
    placement, ws = seeds.scene.placement, seeds.workspace
    p, n = sites["point"], sites["normal"]
    support = placement.support
    moments = np.cross(p - support.com, n) / support.length_m
    for w, choices in match(ws, rotations, shifts, p, n, costs):
        log["eligible_wrists"] += 1
        wrist = {"index": int(w), "valid_sets": 0, "workspace_rejected": 0, "min_offset_mm": None}
        log["wrists"].append(wrist)
        ids, rows = _join(ws.bank.groups, choices, sites, placement.radius_m)
        if not len(ids):
            continue
        local, axes = ws._local(rows)
        right = rotations[w].T
        ok, reach = mismatch(local @ right + shifts[w], axes @ right, p[ids], n[ids])
        # A single inconsistent assignment must neither become a DOT proposal
        # nor discard other witnesses for the same scene or wrist (also arm A).
        wrist["workspace_rejected"] = int((~ok).sum())
        log["workspace_rejected"] += wrist["workspace_rejected"]
        ids, rows, reach = ids[ok], rows[ok], reach[ok]
        if not len(ids):
            continue
        log["valid_sets"] += len(ids)
        closest = float(offset_mm(support, p[ids], seeds.scene.demo.rotation).min())
        wrist.update(valid_sets=len(ids), min_offset_mm=closest)
        if log["min_offset_mm"] is None or closest < log["min_offset_mm"]:
            log["min_offset_mm"] = closest
        temporal = costs[np.arange(len(costs)), ids].mean(1)
        balance = np.linalg.norm(n[ids].mean(1), axis=1) + np.linalg.norm(moments[ids].mean(1), axis=1)
        score = temporal + 0.5 * (reach + balance)
        yield w, ids, rows, reach, temporal, score


def _rank(seeds, groups, rotations, shifts, sites, torque, device, world, log):
    """Batch QPs across all wrists before applying G's top-three limit per wrist."""
    p, n = sites["point"], sites["normal"]
    penalty = np.zeros(log["valid_sets"])
    if torque:
        start = perf_counter()
        ids, inverse = np.unique(np.concatenate([g[1] for g in groups]), axis=0, return_inverse=True)
        scores = batch_lift_scores(seeds.scene.placement.support, p[ids], n[ids], device=device, **world)
        penalty = scores[inverse.reshape(-1)]
        log.update(
            lift_scored=len(ids), lift_score_min=float(scores.min()), lift_score_s=perf_counter() - start
        )
    unique = {}
    offset = 0
    for w, ids, rows, reach, temporal, score in groups:
        lift = penalty[offset : offset + len(ids)]
        offset += len(ids)
        score = score + lift
        for j in np.argsort(score, kind="stable")[:3]:
            pose = Pose(rotations[w], shifts[w], rows[j])
            _, _, collision = seeds.measure(pose, p[ids[j]], n[ids[j]])
            key = tuple(ids[j])
            value = float(score[j]) + collision
            if key not in unique or value < unique[key][0]:
                unique[key] = (
                    value,
                    pose,
                    ids[j],
                    float(temporal[j]),
                    float(reach[j]) + collision,
                    float(lift[j]),
                )
    return sorted(unique.values(), key=lambda x: x[0])


def initial_sets(seeds, config, log, *, torque=True, shift=True, device="cuda:0"):
    """Apply E_lift only during shortlisting. The subsequent IK and pose cost stay fixed."""
    scene = seeds.scene
    demo, support = scene.demo, scene.placement.support
    roles = scene.binding.hand.entry["human_fingers"]
    valid = np.flatnonzero(scene.sites["reason"] == "ok")
    log.update(
        surface_sites=len(valid),
        wrist_count=0,
        eligible_wrists=0,
        valid_sets=0,
        kp_scored=0,
        shifted_wrists=0,
        guide_shift_mm=[],
        workspace_rejected=0,
        lift_scored=0,
        lift_score_min=None,
        lift_score_s=0.0,
        screened_unique_sets=0,
        min_offset_mm=None,
        wrists=[],
    )
    missing = [int(r) for r in roles if not len(demo.clouds[r][0])]
    if missing:
        log["missing_roles"] = missing
        return [], "missing_evidence"
    if not len(valid):
        return [], "missing_site"

    sites = {k: scene.sites[k][valid] for k in FIELDS}
    p, n = sites["point"], sites["normal"]
    costs, frames, options = _evidence(scene, roles, sites)
    guides = _guides(p, n, costs, options)
    world = {"rotation": demo.rotation, "gravity": float(-scene.model.opt.gravity[2])}
    rotations, shifts = _hypotheses(seeds, p, n, guides, shift, log, world)
    log["wrist_count"] = len(rotations)
    groups = list(_groups(seeds, rotations, shifts, sites, costs, log))
    if not groups:
        return [], "no_workspace_set"
    ranked = _rank(seeds, groups, rotations, shifts, sites, torque, device, world, log)
    log["screened_unique_sets"] = len(ranked)
    proposals = []
    penalties = {}
    for _, pose, ids, temporal, reach, penalty in ranked[: config["budget"]]:
        selected = {k: sites[k][ids] for k in FIELDS}
        selected["frame"] = frames[np.arange(len(roles)), ids]
        result, physics = equilibrium(support, p[ids], n[ids])
        index = seeds.add(pose)
        proposals.append(Proposal(selected, index, temporal, reach, result, physics, np.zeros(len(roles))))
        penalties[index] = penalty
    attention(scene, config, proposals)
    log.update(kp_scored=len(proposals), fold=config["object_folds"][scene.item["object"]])
    by_index = {q.atlas_index: q for q in proposals}
    shortlist = [replace(q, physics=q.physics + penalties[q.atlas_index]) for q in proposals]
    ordered = _diverse_branches(shortlist, seeds)
    log["initial_order"] = [
        {
            "workspace_index": q.atlas_index,
            "cost": q.cost,
            "lift_penalty": penalties[q.atlas_index],
            "offset_mm": offset_mm(support, q.sites["point"], demo.rotation),
        }
        for q in ordered
    ]
    return [by_index[q.atlas_index] for q in ordered], None
