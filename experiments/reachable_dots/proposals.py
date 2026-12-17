"""Generate ordered sets from per-digit video evidence and refine them on the mesh."""

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from experiments.dot_reachability.solver import TARGET
from video_grasps.compare import recovery, refine_sites, surface_sites
from video_grasps.contact_position.optimize import axis_deficit, neighborhood
from video_grasps.hull_abcd.selection import anchors
from video_grasps.stage03_surface_targets import fingerprint_attention as fk
from video_grasps.stage03_surface_targets.dot_sets import _options, separate
from video_grasps.stage03_surface_targets.learned_dots import physics_tokens, score_sets

FIELDS = ("point", "normal", "tri", "bary", "center", "offset")


@dataclass
class Proposal:
    sites: dict
    atlas_index: int
    temporal: float
    reach: float
    support: dict
    physics: float
    move: np.ndarray
    attention: float = 0.0

    @property
    def cost(self):
        # Same dimensionless terms for all hands. A feasible static wrench
        # is preferred in final selection, never required for a DOT to exist.
        return self.attention + self.physics + 0.25 * self.reach + 0.05 * float(self.move.mean())


def attention(scene, config, proposals):
    """The original frozen KP scores, kept for every branch rather than only argmin."""
    import torch

    binding = scene.binding
    n = len(binding.finger_names)
    name = scene.item["object"]
    fold = config["object_folds"][name]
    k, p, atlas, held, trained = recovery.frozen(Path(config["reference"]) / "models", n, fold)
    entry = binding.hand.entry
    if (
        name in trained
        or (name not in held and name not in config.get("unranked_objects", ()))
        or entry["source"]["model_sha256"] != str(atlas["model_sha256"])
        or not np.array_equal(binding.finger_names, atlas["finger_names"])
        or not np.array_equal(entry["human_fingers"], atlas["human_fingers"])
    ):
        raise ValueError("Unverified KP fold or hand")
    points = np.stack([x.sites["point"] for x in proposals])
    normals = np.stack([x.sites["normal"] for x in proposals])
    costs = fk.predict_cost(torch, k, fk.contact_tokens(points, normals), atlas["atlas_tokens"])
    with torch.inference_mode():
        tokens = physics_tokens(points, normals, scene.placement.support)
        wrench = p(torch.from_numpy(tokens)).numpy()
    video = np.array([x.temporal for x in proposals])
    values = score_sets(costs.min(1), wrench, video, config["weight"])["KP"]
    for proposal, score in zip(proposals, values, strict=True):
        proposal.attention = float(score)


def equilibrium(support, points, normals):
    result = support.solve(points, normals)
    cap = support.limit_n / np.sqrt(1 + support.mu**2)
    cost = result["residual"] + 0.25 * result["peak_normal_n"] / cap
    if not result["balanced"]:
        cost += axis_deficit(points, normals, support)
    return result, float(cost)


def initial_sets(scene, prior, config, log):
    """Screen all separated combinations before truncating to the attention budget."""
    demo, binding, placement = scene.demo, scene.binding, scene.placement
    roles = binding.hand.entry["human_fingers"]
    log["missing_roles"] = [int(r) for r in roles if not len(demo.clouds[r][0])]
    if log["missing_roles"]:
        return [], "missing_evidence"
    if not np.any(scene.sites["reason"] == "ok"):
        return [], "missing_site"
    material = anchors(demo, binding, scene.sites, "mesh")
    pool = surface_sites.digit_pool(demo, scene.sites, roles, demo.variant_weights, placement.radius_m)
    choices = [
        _options(pool, i, placement.radius_m, anchor, config["options"]) for i, anchor in enumerate(material)
    ]
    log["options"] = [len(ix) for ix, _ in choices]
    if not min(log["options"]):
        return [], "missing_site"
    ids = np.array(list(product(*(ix for ix, _ in choices))))
    cost = np.array(list(product(*(c for _, c in choices)))).mean(axis=1)
    keep = separate(pool["point"][ids], pool["center"][ids], placement.radius_m)
    log.update(combinations=len(ids), separated=int(keep.sum()))
    if not keep.any():
        return [], "overlap"
    ids, cost = ids[keep], cost[keep]
    points, normals = pool["point"][ids], pool["normal"][ids]
    possible, reach, index = prior.evaluate(points, normals)
    log["within_bounds"] = int(possible.sum())
    if not possible.any():
        return [], "outside_hand_bounds"

    support = placement.support
    moment = np.cross(points - support.com, normals) / support.length_m
    balance = np.linalg.norm(normals.mean(axis=1), axis=1) + np.linalg.norm(moment.mean(axis=1), axis=1)
    short_cost = cost + 0.5 * reach + 0.5 * balance
    valid = np.flatnonzero(possible)
    short = valid[np.argsort(short_cost[valid], kind="stable")[: config["budget"]]]
    proposals = []
    for j in short:
        sites = {k: pool[k][ids[j]] for k in (*FIELDS, "frame")}
        result, physics = equilibrium(support, points[j], normals[j])
        proposals.append(
            Proposal(
                sites, int(index[j]), float(cost[j]), float(reach[j]), result, physics, np.zeros(len(roles))
            )
        )
    attention(scene, config, proposals)
    log.update(kp_scored=len(proposals), fold=config["object_folds"][scene.item["object"]])
    return sorted(proposals, key=lambda p: p.cost), None


def refine(scene, prior, config, parent, pose):
    """Bounded coordinate beam search guided by the shared fitted hand and static wrench."""
    demo, binding, placement = scene.demo, scene.binding, scene.placement
    initial = refine_sites.targets(demo, binding, parent.sites)
    radius = config["radius_m"]
    pool, slots = neighborhood(demo, initial, placement, radius)
    p, n = pool["point"], pool["normal"]
    roles = binding.hand.entry["human_fingers"]
    count = len(roles)
    start = tuple(range(count))
    if not np.array_equal(slots[:count], np.arange(count)):
        raise ValueError("Unexpected neighborhood ordering")
    # A moved site must retain the original digit's source frame association.
    frames = np.empty(len(p), dtype=parent.sites["frame"].dtype)
    evidence = np.zeros(len(p))
    for i, role in enumerate(roles):
        same = slots == i
        evidence[same], frames[same] = demo.site_costs(role, p[same], n[same], demo.variant_weights)
    frames[:count] = parent.sites["frame"]
    # Transform the *same* closed hand back to the object frame for every proposal.
    on_pad = (np.asarray(pose["pad_point_world_m"]) - demo.pose[:3, 3]) @ demo.rotation
    axis = np.asarray(pose["pad_normal_world"]) @ demo.rotation
    pad_cost = np.linalg.norm(p - on_pad[slots], axis=1) / TARGET
    pad_cost += np.linalg.norm(n + axis[slots], axis=1)
    moves = np.linalg.norm(p - p[slots], axis=1) / radius
    video_delta = (evidence - evidence[slots]) / radius
    scores, proposals = {}, {}

    def score_batch(keys):
        fresh = [key for key in keys if key not in scores]
        if not fresh:
            return
        scores.update(dict.fromkeys(fresh, np.inf))
        ids = np.array(fresh)
        valid = separate(p[ids], pool["center"][ids], placement.radius_m)
        ids = ids[valid]
        if not len(ids):
            return
        possible, reach, index = prior.evaluate(p[ids], n[ids])
        for j in np.flatnonzero(possible):
            ix = ids[j]
            key = tuple(ix)
            result, physics = equilibrium(placement.support, p[ix], n[ix])
            sites = {k: pool[k][ix] for k in FIELDS}
            sites["frame"] = frames[ix]
            temporal = max(0.0, parent.temporal + float(video_delta[ix].mean()))
            option = Proposal(sites, int(index[j]), temporal, float(reach[j]), result, physics, moves[ix])
            proposals[key] = option
            scores[key] = option.cost + 0.25 * (temporal + float(pad_cost[ix].max()))

    beam = [start]
    for _ in range(config["passes"]):
        old = beam
        for slot in range(count):
            candidates = sorted(
                {
                    key[:slot] + (int(i),) + key[slot + 1 :]
                    for i in np.flatnonzero(slots == slot)
                    for key in beam
                }
            )
            score_batch(candidates)
            beam = sorted((k for k in candidates if k in proposals), key=lambda k: (scores[k], k))[
                : config["beam_width"]
            ]
            if not beam:
                raise ValueError("Lost the screened parent in neighborhood search")
        if old == beam:
            break
    # Always schedule the best distinct moved proposal in addition to the parent,
    # independently of whether the parent passed IK.
    other = [k for k in proposals if k != start]
    best = min(other, key=lambda k: (scores[k], k)) if other else None
    return proposals.get(best), {"tested": len(scores), "feasible_bounds": len(proposals)}
