"""Preserve low wrench error during the two cuts before D's frozen KP ranking."""

from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np

from experiments.approach_dots import BRANCHES
from experiments.approach_dots.physics import offset_mm
from experiments.approach_dots.search import _groups, _hypotheses
from experiments.reachable_dots.proposals import (
    FIELDS,
    Proposal,
    attention,
    equilibrium,
)
from experiments.surface_workspace.search import _diverse_branches, _evidence, _guides
from experiments.surface_workspace.seeds import Pose

from . import ARMS, uncertainty


def pareto_indices(cost, error, budget):
    """Minimize both objectives. Truncate the last front by crowding distance.

    Keep both endpoints if two slots remain. Stable ties favor lower physical
    error, then D cost, then original index. Input sizes are at most 48 or 192.
    """
    cost, error = np.asarray(cost, float), np.asarray(error, float)
    if cost.ndim != 1 or cost.shape != error.shape or budget < 1 or not np.isfinite([cost, error]).all():
        raise ValueError("Expected two finite cost vectors and a positive budget")
    better = (cost[:, None] < cost) | (error[:, None] < error)
    dominates = better & (cost[:, None] <= cost) & (error[:, None] <= error)
    remaining = dominates.sum(axis=0)
    keep = []
    while len(keep) < min(budget, len(cost)):
        front = np.flatnonzero(remaining == 0)
        if not len(front):
            raise RuntimeError("Inconsistent dominance order")
        slots = budget - len(keep)
        if len(front) > slots:
            # Equal objective pairs share a location. Give its first representative
            # priority before any duplicates in the partial front.
            xy, first = np.unique(np.stack([cost[front], error[front]], axis=1), axis=0, return_index=True)
            diversity = np.full(len(front), -1.0)
            diversity[first] = 0
            if len(first) > 1:
                # Sorted cost increases as error decreases on a two-dimensional front.
                diversity[first[[0, -1]]] = np.inf
                span = np.abs(xy[-1] - xy[0])
                diversity[first[1:-1]] = np.sum(np.abs(xy[2:] - xy[:-2]) / span, axis=1)
            order = np.lexsort((front, cost[front], error[front], -diversity))
            front = front[order[:slots]]
        keep.extend(front.tolist())
        remaining[front] = -1
        remaining -= dominates[front].sum(axis=0)
    ids = np.asarray(keep, dtype=int)
    # D order for the downstream scorer and its tie breaks.
    return ids[np.lexsort((ids, cost[ids]))]


@dataclass
class Match:
    cost: float
    pose: Pose
    ids: np.ndarray
    temporal: float
    reach: float
    nominal: float
    error: float


def _screen(seeds, groups, rotations, shifts, sites, budget, centers, log, world, device):
    p, n = sites["point"], sites["normal"]
    start = perf_counter()
    ids, inverse = np.unique(np.concatenate([g[1] for g in groups]), axis=0, return_inverse=True)
    values = uncertainty.scores(
        seeds.scene.placement.support, p[ids], n[ids], centers, **world, device=device
    )
    inverse = inverse.reshape(-1)
    worst = values.max(axis=1)
    log.update(
        lift_scored=len(ids),
        qp_count=values.size,
        best_pool=float(worst.min()),
        lift_score_s=perf_counter() - start,
    )
    unique = {}
    offset = 0
    for wrist, index, rows, reach, temporal, base in groups:
        subset = inverse[offset : offset + len(index)]
        offset += len(index)
        nominal = values[subset, 0]
        error = worst[subset]
        cost = base + nominal
        for j in pareto_indices(cost, error, 3):
            pose = Pose(rotations[wrist], shifts[wrist], rows[j])
            _, _, collision = seeds.measure(pose, p[index[j]], n[index[j]])
            value = float(cost[j] + collision)
            key = tuple(index[j])
            if key not in unique or value < unique[key].cost:
                unique[key] = Match(
                    value,
                    pose,
                    index[j],
                    float(temporal[j]),
                    float(reach[j] + collision),
                    float(nominal[j]),
                    float(error[j]),
                )
    pool = list(unique.values())
    selected = pareto_indices([q.cost for q in pool], [q.error for q in pool], budget)
    ranked = [pool[i] for i in selected]
    log.update(screened_unique_sets=len(pool), best_24=min(q.error for q in ranked))
    if log["best_24"] != log["best_pool"]:
        raise ValueError("Best physical candidate lost before the KP shortlist")
    return ranked


def initial_sets(seeds, config, log, arm, device):
    scene = seeds.scene
    demo, support = scene.demo, scene.placement.support
    roles = scene.binding.hand.entry["human_fingers"]
    valid = np.flatnonzero(scene.sites["reason"] == "ok")
    if config["budget"] != 24:
        raise ValueError("Expected the pilot's 24-set budget")
    centers = uncertainty.scenarios(support, demo.vertices, ARMS[arm])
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
        min_offset_mm=None,
        wrists=[],
        scenario_count=len(centers),
        centers_object_m=centers.tolist(),
        best_pool=None,
        best_24=None,
        best_3=None,
        best_verified=None,
        selected_error=None,
        nominal_selected=None,
        worst_selected=None,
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
    world = {"rotation": demo.rotation, "gravity": float(-scene.model.opt.gravity[2])}
    rotations, shifts = _hypotheses(seeds, p, n, _guides(p, n, costs, options), True, log, world)
    log["wrist_count"] = len(rotations)
    groups = list(_groups(seeds, rotations, shifts, sites, costs, log))
    if not groups:
        return [], "no_workspace_set"
    ranked = _screen(seeds, groups, rotations, shifts, sites, config["budget"], centers, log, world, device)
    # Freeze every choice after the 24-set cut, including D's nominal lift penalty.
    proposals, matches = {}, {}
    for entry in ranked:
        index = seeds.add(entry.pose)
        selected = {k: sites[k][entry.ids] for k in FIELDS}
        selected["frame"] = frames[np.arange(len(roles)), entry.ids]
        result, physics = equilibrium(support, p[entry.ids], n[entry.ids])
        proposals[index] = Proposal(
            selected, index, entry.temporal, entry.reach, result, physics, np.zeros(len(roles))
        )
        matches[index] = entry
    attention(scene, config, list(proposals.values()))
    shortlist = [replace(q, physics=q.physics + matches[i].nominal) for i, q in proposals.items()]
    ordered = _diverse_branches(shortlist, seeds)
    log.update(
        kp_scored=len(proposals),
        fold=config["object_folds"][scene.item["object"]],
        best_3=min(matches[q.atlas_index].error for q in ordered[:BRANCHES]),
    )
    log["initial_order"] = [
        {
            "workspace_index": q.atlas_index,
            "cost": q.cost,
            "lift_penalty": matches[q.atlas_index].nominal,
            "physical_error": matches[q.atlas_index].error,
            "d_cost": matches[q.atlas_index].cost,
            "offset_mm": offset_mm(support, q.sites["point"], demo.rotation),
        }
        for q in ordered
    ]
    return [proposals[q.atlas_index] for q in ordered], None
