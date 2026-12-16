"""Deterministic contact search on the original triangle mesh at a fixed pose."""

from itertools import combinations

import numpy as np

from ..compare import decomposition, refine_sites
from ..hull_abcd.geometry import face_normals
from ..stage03_surface_targets.dot_sets import screen, separate


def plane_sites(triangles, face_ids, start, com, plane):
    """Nearest points of triangle segments cut by a plane through the weight line."""
    line = plane / np.linalg.norm(plane)
    values = (triangles - com) @ line
    edge = np.eye(3)
    hits = []
    for t, face, signed in zip(triangles, face_ids, values, strict=True):
        if signed.min() > 0 or signed.max() < 0:
            continue
        corners = [edge[i] for i in range(3) if signed[i] == 0]
        for i, j in ((0, 1), (1, 2), (2, 0)):
            if signed[i] * signed[j] < 0:
                u = signed[i] / (signed[i] - signed[j])
                corners.append((1 - u) * edge[i] + u * edge[j])
        if len(corners) != 2:
            continue
        a, b = corners
        delta = (b - a) @ t
        if delta @ delta < 1.0e-24:
            continue
        alpha = np.clip((start - a @ t) @ delta / (delta @ delta), 0.0, 1.0)
        bary = a + alpha * (b - a)
        gap = np.linalg.norm(bary @ t - start)
        if gap > 1.0e-6:
            hits.append((gap, face, bary))
    return sorted(hits, key=lambda x: x[0])[:2]


def neighborhood(demo, initial, placement, radius):
    p, n = initial["point_object"], initial["normal_object"]
    count = len(p)
    u = np.cross(n, np.eye(3)[np.argmin(abs(n), axis=1)])
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(n, u)
    theta = np.arange(8)[:, None] * np.pi / 4
    ring = u[:, None] * np.cos(theta) + v[:, None] * np.sin(theta)
    queries = p[:, None] + radius * np.concatenate(
        [ring * scale for scale in (0.25, 0.5, 1.0)], axis=1
    )
    _, tri, bary, _ = decomposition.closest(
        queries.reshape(-1, 3), demo.vertices, demo.faces
    )
    slots = np.repeat(np.arange(count), queries.shape[1])
    # A second observation and the weight line define a plane in which the
    # two-point axis has zero gravitational moment. Sample it for every pair.
    support = placement.support
    extra = []
    for i in range(count):
        ids = np.unique(np.r_[initial["triangle_id"][i], tri[slots == i]])
        triangles = demo.vertices[demo.faces[ids]].astype(float)
        for j in range(count):
            plane = np.cross(p[j] - support.com, support.weight_up)
            if i == j or np.linalg.norm(plane) < 1.0e-12:
                continue
            for _, face, b in plane_sites(triangles, ids, p[i], support.com, plane):
                extra.append((i, face, b))
    if extra:
        indices, faces, weights = zip(*extra, strict=True)
        slots = np.r_[slots, indices]
        tri = np.r_[tri, faces]
        bary = np.vstack([bary, weights])
    points = np.einsum("ij,ijk->ik", bary, demo.vertices[demo.faces[tri]])
    normals = face_normals(demo.vertices, demo.faces[tri])
    distance = np.linalg.norm(points - p[slots], axis=1)
    nearby = (
        (distance > 1.0e-6)
        & (distance <= radius + 1.0e-9)
        & ((normals * n[slots]).sum(1) > 0.25)
    )
    # The initial sites are always in the same pool, including for balanced grasps.
    pool = {
        "point": np.vstack([p, points[nearby]]),
        "normal": np.vstack([n, normals[nearby]]),
        "tri": np.r_[initial["triangle_id"], tri[nearby]],
        "bary": np.vstack([initial["barycentric"], bary[nearby]]),
    }
    slots = np.r_[np.arange(count), slots[nearby]]
    checked = screen(pool, demo.vertices, demo.faces, placement)
    valid = checked["reason"] == "ok"
    if not valid[:count].all() or not np.allclose(
        checked["center"][:count],
        initial["aligned_centers_object_m"],
        atol=1.0e-9,
        rtol=0,
    ):
        raise ValueError("Initial contacts no longer match the collision check")
    keep = []
    seen = set()
    for i in np.flatnonzero(valid):
        key = (slots[i], *checked["point"][i].round(10), *checked["normal"][i].round(8))
        if key not in seen:
            keep.append(i)
            seen.add(key)
    return {k: v[keep] for k, v in checked.items()}, slots[keep]


def axis_deficit(points, normals, support):
    """Largest unavoidable moment about any contact pair, in units of weight × radius."""
    i, j = np.asarray(list(combinations(range(len(points)), 2))).T
    axes = points[j] - points[i]
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    demand = np.sum(np.cross(support.com - points[i], support.weight_up) * axes, axis=1)
    levers = np.cross(
        axes[:, None] * np.sign(demand)[:, None, None], points[None] - points[i, None]
    )
    inward = -normals
    u = np.cross(inward, np.eye(3)[np.argmin(abs(inward), axis=1)])
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    theta = np.arange(8)[:, None] * np.pi / 4
    rays = inward[:, None] + support.mu * (
        u[:, None] * np.cos(theta) + np.cross(inward, u)[:, None] * np.sin(theta)
    )
    best = np.einsum("aid,ird->air", levers, rays).max(axis=2)
    cap = support.limit_n / np.sqrt(1 + support.mu**2)
    possible = np.where(best > 0, cap * best, support.min_normal_n * best).sum(axis=1)
    scale = np.linalg.norm(support.weight_up) * support.length_m
    return float(np.maximum(abs(demand) - possible, 0.0).max() / scale)


def search(pool, slots, placement, radius, passes, width):
    """Beam coordinate search with a fixed per-contact displacement bound."""
    support = placement.support
    start = tuple(range(int(slots.max()) + 1))
    base = pool["point"][list(start)]
    cap = support.limit_n / np.sqrt(1 + support.mu**2)
    scores = {}

    def score(ids):
        if ids not in scores:
            p = pool["point"][list(ids)]
            n = pool["normal"][list(ids)]
            result = support.solve(p, n)
            move = np.linalg.norm(p - base, axis=1).mean() / radius
            # All six equilibrium equations and both load bounds are fixed.
            # The axis bound distinguishes poor lever arms among infeasible sets.
            cost = (
                result["peak_normal_n"] / cap
                if result["balanced"]
                else result["residual"] + axis_deficit(p, n, support)
            )
            scores[ids] = (
                not result["balanced"],
                float(cost + 0.05 * move),
                float(move),
                ids,
            )
        return scores[ids]

    beam = [start]
    if not separate(base, pool["center"][list(start)], placement.radius_m):
        raise ValueError("Overlapping initial contacts")
    for _ in range(passes):
        previous = beam
        for slot in range(len(start)):
            choices = np.flatnonzero(slots == slot).tolist()
            proposals = sorted(
                {
                    ids[:slot] + (idx,) + ids[slot + 1 :]
                    for ids in beam
                    for idx in choices
                }
            )
            ids = np.array(proposals)
            ok = separate(pool["point"][ids], pool["center"][ids], placement.radius_m)
            beam = sorted(
                [q for q, valid in zip(proposals, ok, strict=True) if valid], key=score
            )[:width]
        if previous == beam:
            break
    return np.array(beam[0]), len(scores)


def optimize(demo, binding, initial, placement, config):
    radius = config["radius_m"]
    pool, slots = neighborhood(demo, initial, placement, radius)
    ids, tested = search(
        pool, slots, placement, radius, config["passes"], config["beam_width"]
    )
    sites = {k: v[ids] for k, v in pool.items()}
    frames = initial["source_frame_ids_per_finger"].copy()
    for i, role in enumerate(binding.hand.entry["human_fingers"]):
        if ids[i] != i:
            _, nearest = demo.site_costs(
                role,
                sites["point"][i : i + 1],
                sites["normal"][i : i + 1],
                demo.variant_weights,
            )
            frames[i] = nearest[0]
    sites["frame"] = frames
    check = placement.check(sites["point"], sites["normal"])
    movement = np.linalg.norm(sites["point"] - initial["point_object"], axis=1)
    if (
        not np.array_equal(slots[ids], np.arange(len(ids)))
        or not check["valid"].all()
        or not np.allclose(
            check["centers_object_m"], sites["center"], atol=1.0e-9, rtol=0
        )
        or not separate(sites["point"], sites["center"], placement.radius_m)
        or np.any(movement > radius + 1.0e-9)
    ):
        raise ValueError("Invalid optimized contact set")
    return refine_sites.targets(demo, binding, sites), {
        "displacement_mm": (movement * 1000).tolist(),
        "tested_sets": tested,
        "candidates_per_finger": np.bincount(slots).tolist(),
    }
