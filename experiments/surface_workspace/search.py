"""Propose common wrists from video evidence, then choose DOTs within each wrist."""

from itertools import product

import numpy as np

from experiments.dot_reachability.solver import TARGET, collision_depths
from experiments.reachable_dots.proposals import FIELDS, Proposal, attention, equilibrium
from video_grasps.compare.surface_sites import digit_pool
from video_grasps.hull_abcd.selection import anchors
from video_grasps.stage03_surface_targets.dot_sets import _options, separate

from .match import match
from .seeds import Pose, mismatch

GUIDES = 4
WRISTS_PER_GUIDE = 16
BEAM = 48


def _evidence(scene, roles, sites):
    """Evaluate F's frame-weighted video cost on the entire screened surface."""
    demo = scene.demo
    radius = scene.placement.radius_m
    material = anchors(demo, scene.binding, scene.sites, "mesh")
    pool = digit_pool(demo, scene.sites, roles, demo.variant_weights, radius)
    frames = pool["frame"].reshape(len(roles), -1)
    quality = pool["quality"].reshape(len(roles), -1)
    p, n = sites["point"], sites["normal"]
    costs, options = [], []
    for i, anchor in enumerate(material):
        _, inverse, freq = np.unique(frames[i], return_inverse=True, return_counts=True)
        q = quality[i]
        w = q / freq[inverse]
        w /= w.sum()
        distance = np.linalg.norm(p - anchor, axis=1)
        scale = max(2 * radius, float(w @ distance))
        costs.append(np.log1p(distance / scale) - np.log(q / q.max()) + 0.25 * (1 - n @ (w @ n)))
        # These sparse points guide the wrist search only. The matcher below
        # can select ANY screened site for each assigned human finger.
        ids, _ = _options(pool, i, radius, anchor, 6)
        options.append(ids - i * len(p))
    return np.asarray(costs), frames, options


def _guides(points, normals, costs, options):
    """Select varied approach regions without requiring a known grasp."""
    ids = np.asarray(list(product(*options)), dtype=int)
    p, n = points[ids], normals[ids]
    score = costs[np.arange(len(options)), ids].mean(1) + 0.5 * np.linalg.norm(n.mean(1), axis=1)
    if len(options) == 2:
        score[np.linalg.norm(p[:, 0] - p[:, 1], axis=1) < 1e-6] = np.inf
    nearest = np.full(len(ids), np.inf)
    for _ in range(GUIDES):
        j = int(np.argmin(score - np.minimum(1, nearest)))
        if not np.isfinite(score[j]):
            break
        yield ids[j]
        displacement = np.linalg.norm(p - p[j], axis=2).mean(1) / (2 * TARGET)
        direction = (1 - (n * n[j]).sum(2)).mean(1)
        nearest = np.minimum(nearest, displacement + 0.25 * direction)
        score[nearest < 1e-6] = np.inf


def _wrists(seeds, points, normals, guides):
    """Return wrist hypotheses in object coordinates. No finger rows are fixed yet."""
    demo, geo = seeds.scene.demo, seeds.fitter.geo
    rotations, translations = [], []
    for ids in guides:
        poses = seeds.workspace.candidates(demo.world(points[ids]), normals[ids] @ demo.rotation.T)
        scores = poses.costs.copy()
        for i, ctrl in enumerate(poses.controls):
            wrist = np.eye(4)
            wrist[:3, :3], wrist[:3, 3] = poses.rotations[i], poses.translations[i]
            geo.place(wrist, (ctrl - geo.lo) / geo.span, np.zeros(3))
            scores[i] += sum(collision_depths(geo).values()) / TARGET
        # A best fit to the video alone can bury the palm in the object.
        # Also query a retracted wrist, letting each finger extend via FK.
        # For the one-motor gripper the whole pad can only move along its linkage.
        offsets = (0.0, 2 * TARGET) if len(seeds.workspace.bank.groups) > 1 else (0.0,)
        for _ in range(WRISTS_PER_GUIDE // len(offsets)):
            j = int(np.argmin(scores))
            if not np.isfinite(scores[j]):
                break
            r, t = poses.rotations[j], poses.translations[j]
            retreat = t - demo.world(points[ids].mean(0))
            retreat /= max(1e-10, np.linalg.norm(retreat))
            for distance in offsets:
                rotations.append(demo.rotation.T @ r)
                translations.append((t + distance * retreat - demo.origin) @ demo.rotation)
            shift = np.linalg.norm(poses.translations - t, axis=1)
            rotation = np.linalg.norm(poses.rotations - r, axis=(1, 2))
            scores[(shift < 0.003) & (rotation < 0.06)] = np.inf
    return np.asarray(rotations), np.asarray(translations)


def _diverse_branches(proposals, seeds):
    """Spend the three IK branches on different wrist or contact arrangements."""
    ordered = sorted(proposals, key=lambda item: item.cost)
    chosen, deferred = [], []
    for candidate in ordered:
        pose = seeds.poses[candidate.atlas_index]
        for other in chosen:
            ref = seeds.poses[other.atlas_index]
            shift = np.linalg.norm(pose.translation - ref.translation)
            angle = np.linalg.norm(pose.rotation - ref.rotation)
            motion = np.linalg.norm(candidate.sites["point"] - other.sites["point"], axis=1)
            if shift < TARGET and angle < 0.2 and motion.mean() < TARGET:
                deferred.append(candidate)
                break
        else:
            chosen.append(candidate)
    return chosen + deferred


def _join(groups, options, sites, radius):
    """Combine groups at a single wrist, pruning overlapping DOTs at every step."""
    ids = np.full((1, sum(map(len, groups))), -1, dtype=int)
    rows = np.empty((1, 0), dtype=int)
    scores = np.zeros(1)
    used = []
    for digits, choices in zip(groups, options, strict=True):
        cost, index, row = map(np.asarray, zip(*choices))
        old, new = np.indices((len(ids), len(choices))).reshape(2, -1)
        ids = ids[old]
        ids[:, list(digits)] = index[new]
        used.extend(digits)
        partial = ids[:, used]
        valid = separate(sites["point"][partial], sites["center"][partial], radius)
        scores = scores[old] + cost[new] * len(digits)
        keep = np.flatnonzero(valid)
        keep = keep[np.argsort(scores[keep], kind="stable")[:BEAM]]
        ids, rows, scores = ids[keep], np.column_stack((rows[old[keep]], row[new[keep]])), scores[keep]
        if not len(ids):
            break
    return ids, rows


def initial_sets(seeds, config, log):
    scene = seeds.scene
    demo, placement, ws = scene.demo, scene.placement, seeds.workspace
    roles = scene.binding.hand.entry["human_fingers"]
    valid = np.flatnonzero(scene.sites["reason"] == "ok")
    log.update(surface_sites=len(valid), wrist_count=0, eligible_wrists=0, valid_sets=0, kp_scored=0)
    missing = [int(r) for r in roles if not len(demo.clouds[r][0])]
    if missing:
        log["missing_roles"] = missing
        return [], "missing_evidence"
    if not len(valid):
        return [], "missing_site"

    sites = {k: scene.sites[k][valid] for k in FIELDS}
    p, n = sites["point"], sites["normal"]
    costs, frames, options = _evidence(scene, roles, sites)
    rotations, shifts = _wrists(seeds, p, n, _guides(p, n, costs, options))
    log["wrist_count"] = len(rotations)
    support = placement.support
    moments = np.cross(p - support.com, n) / support.length_m
    ranked = []
    for w, choices in match(ws, rotations, shifts, p, n, costs):
        log["eligible_wrists"] += 1
        ids, rows = _join(ws.bank.groups, choices, sites, placement.radius_m)
        if not len(ids):
            continue
        local, axes = ws._local(rows)
        right = rotations[w].T
        ok, reach = mismatch(local @ right + shifts[w], axes @ right, p[ids], n[ids])
        if not ok.all():
            raise ValueError("Workspace matcher returned inconsistent finger assignments")
        temporal = costs[np.arange(len(roles)), ids].mean(1)
        balance = np.linalg.norm(n[ids].mean(1), axis=1) + np.linalg.norm(moments[ids].mean(1), axis=1)
        score = temporal + 0.5 * (reach + balance)
        log["valid_sets"] += len(ids)
        # Check several distinct configurations at every feasible wrist. The
        # matching FK configuration is also the first actual IK start.
        for j in np.argsort(score, kind="stable")[:3]:
            pose = Pose(rotations[w], shifts[w], rows[j])
            ranked.append((float(score[j]), pose, ids[j], float(temporal[j]), float(reach[j])))
    if not ranked:
        return [], "no_workspace_set"

    # Give contact and collision quality a vote before spending the frozen KP
    # and static-wrench budget. Deduplicate the same ordered set across wrists.
    unique = {}
    for score, pose, ids, temporal, reach in ranked:
        _, _, collision = seeds.measure(pose, p[ids], n[ids])
        key = tuple(ids)
        value = score + collision
        if key not in unique or value < unique[key][0]:
            unique[key] = (value, pose, ids, temporal, reach, collision)
    log["screened_unique_sets"] = len(unique)
    proposals = []
    for _, pose, ids, temporal, reach, collision in sorted(unique.values(), key=lambda x: x[0])[
        : config["budget"]
    ]:
        selected = {k: sites[k][ids] for k in FIELDS}
        selected["frame"] = frames[np.arange(len(roles)), ids]
        support_result, physics = equilibrium(support, p[ids], n[ids])
        proposals.append(
            Proposal(
                selected,
                seeds.add(pose),
                temporal,
                reach + collision,
                support_result,
                physics,
                np.zeros(len(roles)),
            )
        )
    attention(scene, config, proposals)
    log.update(kp_scored=len(proposals), fold=config["object_folds"][scene.item["object"]])
    return _diverse_branches(proposals, seeds), None
