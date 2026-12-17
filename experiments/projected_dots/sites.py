"""Move ordered material DOTs towards the separated pads of one fitted hand."""

from functools import lru_cache
from itertools import product

import numpy as np
from trimesh.triangles import closest_point

from experiments.dot_reachability.solver import TARGET
from experiments.dot_reachability.surface import triangles
from experiments.reachable_dots.proposals import FIELDS, Proposal, attention, equilibrium
from video_grasps.compare.decomposition import closest
from video_grasps.hull_abcd.geometry import face_normals
from video_grasps.stage02_fingertips.pads import _geom_rotation
from video_grasps.stage03_surface_targets.dot_sets import screen, separate
from video_grasps.stage05_lift.contacts import collision_ids


@lru_cache(maxsize=1)
def _collider(model):
    """Compiled MuJoCo convex pieces, expressed in the object's body frame."""
    faces, normals, hulls = [], [], []
    for g in collision_ids(model, model.geom("object_collision").id):
        tri = triangles(model, g) @ _geom_rotation(model, g).T + model.geom_pos[g]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        keep = np.linalg.norm(n, axis=1) > 1e-16
        tri, n = tri[keep], n[keep]
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        n[((tri[:, 0] - tri.mean(axis=(0, 1))) * n).sum(1) < 0] *= -1
        hulls.append((tri.min((0, 1)), tri.max((0, 1)), n, (tri[:, 0] * n).sum(1)))
        faces.append(tri)
        normals.append(n)
    faces = np.vstack(faces)
    return faces, np.vstack(normals), faces.min(1), faces.max(1), hulls


def _project(collider, query, base, axis, radius):
    """Closest local triangle projection with an exposed outward side."""
    faces, normals, lo, hi, hulls = collider
    local = (hi >= base - radius).all(1) & (lo <= base + radius).all(1)
    ids = np.flatnonzero(local & (normals @ axis > 0.25))
    if not len(ids):
        return None
    # Work in mm to keep small triangles above trimesh's geometric tolerances.
    q = np.broadcast_to(1000 * query, (len(ids), 3))
    points = closest_point(1000 * faces[ids], q) / 1000
    eligible = np.flatnonzero(np.linalg.norm(points - base, axis=1) <= radius)
    order = np.argsort(np.linalg.norm(points[eligible] - query, axis=1), kind="stable")
    for j in eligible[order]:
        n = normals[ids[j]]
        # A part's own closest point can be on a seam inside another solid.
        probe = points[j] + 1e-7 * n
        if not any(
            (probe >= low).all() and (probe <= high).all() and (a @ probe <= b + 1e-9).all()
            for low, high, a, b in hulls
        ):
            return points[j], n
    return None


def _pool(scene, parent, current, pads, radius):
    """Full and half steps, always bounded relative to the original material DOT."""
    demo, placement = scene.demo, scene.placement
    collider = _collider(scene.model)
    base, axes = parent.sites["point"], parent.sites["normal"]
    start = current.sites["point"]
    delta = pads - base
    goal = base + delta * (radius / np.maximum(radius, np.linalg.norm(delta, axis=1)))[:, None]
    hits = []
    for i in range(len(base)):
        for query in (goal[i], (goal[i] + start[i]) * 0.5):
            hit = _project(collider, query, base[i], axes[i], radius + placement.alignment_m)
            if hit is not None:
                hits.append((i, *hit))

    slots = np.arange(len(base))
    pool = {k: current.sites[k] for k in FIELDS}
    if hits:
        digit, surface, outward = map(np.asarray, zip(*hits))
        point, tri, bary, dist = closest(surface, demo.vertices, demo.faces)
        normal = face_normals(demo.vertices, demo.faces[tri])
        local = (
            (dist <= placement.alignment_m + 1e-9)
            & (np.linalg.norm(point - base[digit], axis=1) <= radius + 1e-9)
            & (np.linalg.norm(point - start[digit], axis=1) > 1e-6)
            & ((normal * axes[digit]).sum(1) > 0.25)
            & ((normal * outward).sum(1) > 0.25)
        )
        raw = {"point": point, "tri": tri, "bary": bary, "normal": normal}
        checked = screen(raw, demo.vertices, demo.faces, placement)
        valid = np.flatnonzero(local & (checked["reason"] == "ok"))
        unique = {}
        for j in valid:
            unique.setdefault((digit[j], *point[j].round(10), tri[j]), j)
        keep = list(unique.values())
        slots = np.r_[slots, digit[keep]]
        pool = {k: np.concatenate((v, checked[k][keep])) for k, v in pool.items()}
    return pool, slots


def update(scene, prior, config, parent, current, pose):
    """Propose a distinct screened set for the next IK round when possible."""
    demo, placement = scene.demo, scene.placement
    radius = config["radius_m"]
    world = np.asarray(pose["separated_pad_world_m"])
    pads = (world - demo.pose[:3, 3]) @ demo.rotation
    directions = np.asarray(pose["pad_normal_world"]) @ demo.rotation
    pool, slots = _pool(scene, parent, current, pads, radius)
    p, n = pool["point"], pool["normal"]
    roles = scene.binding.hand.entry["human_fingers"]
    count = len(roles)
    options = [np.flatnonzero(slots == i) for i in range(count)]
    # The first row is the unchanged, previously screened set.
    ids = np.asarray(list(product(*options)))
    ok = separate(p[ids], pool["center"][ids], placement.radius_m)
    if not ok[0]:
        raise ValueError("Overlapping input DOTs")
    ids = ids[ok]
    stats = {
        "candidates_per_finger": np.bincount(slots).tolist(),
        "separated": len(ids),
        "tested": 0,
        "feasible_bounds": 0,
        "changed": False,
    }
    if len(ids) == 1:
        return current, stats

    frames = np.empty(len(p), dtype=current.sites["frame"].dtype)
    delta = np.empty(len(p))
    for i, role in enumerate(roles):
        ix = options[i]
        points = np.vstack([parent.sites["point"][i], p[ix]])
        normals = np.vstack([parent.sites["normal"][i], n[ix]])
        costs, source = demo.site_costs(role, points, normals, demo.variant_weights)
        delta[ix] = (costs[1:] - costs[0]) / radius
        frames[ix] = source[1:]
    frames[:count] = current.sites["frame"]
    temporal = np.maximum(0.0, parent.temporal + delta[ids].mean(1))
    moves = np.linalg.norm(p - parent.sites["point"][slots], axis=1) / radius
    mismatch = np.linalg.norm(p - pads[slots], axis=1) / TARGET + np.linalg.norm(
        n + directions[slots], axis=1
    )
    pad_cost = mismatch[ids].mean(1) + mismatch[ids].max(1)
    # Keep the current set for comparison. Evaluate KP in one batch for new sets.
    order = np.argsort((pad_cost + 0.25 * temporal)[1:], kind="stable")[: config["budget"]] + 1
    possible, reach, atlas = prior.evaluate(p[ids[order]], n[ids[order]])
    stats.update(tested=len(order), feasible_bounds=int(possible.sum()))
    changed = []
    for j in np.flatnonzero(possible):
        row = order[j]
        ix = ids[row]
        sites = {k: pool[k][ix] for k in FIELDS}
        sites["frame"] = frames[ix]
        support, physics = equilibrium(placement.support, p[ix], n[ix])
        changed.append(
            Proposal(sites, int(atlas[j]), float(temporal[row]), float(reach[j]), support, physics, moves[ix])
        )
    if not changed:
        return current, stats
    attention(scene, config, changed)
    # The current set has already had an IK evaluation. Compare it against
    # the moved set *after* that set gets a chance to fit the whole hand.
    scores = np.array([option.cost for option in changed]) + 0.25 * pad_cost[order[possible]]
    winner = int(np.argmin(scores))
    stats.update(
        changed=True, cost_before=float(current.cost + 0.25 * pad_cost[0]), cost_after=float(scores[winner])
    )
    return changed[winner], stats
