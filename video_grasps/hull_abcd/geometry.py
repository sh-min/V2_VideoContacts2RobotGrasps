"""Keep material witnesses, their normals and collision checks distinct."""

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

from ..compare import decomposition, surface_sites
from ..compare.recovery import evidence
from ..stage03_surface_targets.dot_sets import screen


def face_normals(vertices, faces):
    a, b, c = vertices[faces].transpose(1, 0, 2)
    vectors = np.cross(b - a, c - a)
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    # Keep invalid normals zero so screen() rejects the affected sites.
    return np.divide(
        vectors, lengths, out=np.zeros_like(vectors), where=lengths > 1e-14
    )


def samples(demo, count):
    """Identical positions for A through D. Vertex samples are original mesh vertices."""
    interior = surface_sites.face_samples(
        demo.vertices, demo.faces, demo.hull_planes, count
    )
    ids = demo.hull_ids
    tri, bary = demo.hull_witnesses(np.arange(len(ids)))
    corners = {
        "point": demo.vertices[ids],
        "normal": demo.normals,
        "tri": tri,
        "bary": bary,
    }
    out = {k: np.concatenate((v, interior[k])) for k, v in corners.items()}
    out["is_face"] = np.arange(len(out["point"])) >= len(ids)
    return out


def material_normals(demo, sites):
    # A hull vertex has many incident triangles. Average their actual mesh normals,
    # rather than choosing the arbitrary first face used to store its barycentrics.
    normals = face_normals(demo.vertices, demo.faces)
    vertex = np.zeros(demo.vertices.shape, dtype=float)
    for i in range(3):
        np.add.at(vertex, demo.faces[:, i], normals)
    vertex = vertex[demo.hull_ids]
    lengths = np.linalg.norm(vertex, axis=1, keepdims=True)
    vertex = np.divide(
        vertex, lengths, out=np.zeros_like(vertex), where=lengths > 1e-10
    )
    output = normals[sites["tri"]].copy()
    output[~sites["is_face"]] = vertex
    return output


def checked_sites(demo, sites, normal_source, parts, placement):
    if normal_source == "hull":
        normals = sites["normal"]
    elif normal_source == "parts":
        normals = decomposition.part_normals(parts, sites["point"])
    elif normal_source == "mesh":
        normals = material_normals(demo, sites)
    else:
        raise ValueError(normal_source)
    return screen(dict(sites, normal=normals), demo.vertices, demo.faces, placement)


def reference_observations(demo):
    """Independent direction audit using the same MANO vertices for every arm.

    Same-frame opposition is only a diagnostic. It never gates candidate generation.
    """
    with (
        np.load(demo.folder / "geometry.npz") as g,
        np.load(demo.folder / "haco_reference.npz") as h,
    ):
        pose = g["object_pose_cv"]
        local = (g["raw_mano_cv"] - pose[:, None, :3, 3]) @ pose[:, :3, :3]
        labels = g["finger_labels"]
        hull = g["contact_points_object"]
        distance = np.linalg.norm(local - hull, axis=-1)
        active, _ = evidence(
            "D", None, None, h["probabilities"], distance, g["moved_vertices"]
        )
        t, j = np.nonzero(h["contact_mask"] & active & (labels >= 0))
    if not len(t):
        return {"frames": t, "count": len(pose)}
    points, tri, _, dist = decomposition.closest(local[t, j], demo.vertices, demo.faces)
    normals = face_normals(demo.vertices, demo.faces)[tri]
    valid = (dist <= 0.006) & (np.linalg.norm(normals, axis=1) > 0.99)
    return {
        "frames": t[valid],
        "roles": labels[j[valid]],
        "point": points[valid],
        "normal": normals[valid],
        "hull": hull[t[valid], j[valid]],
        "count": len(pose),
    }


def direction_counts(demo, obs, source, parts):
    """Per-frame sums of unit normals, shared by all hands with the same normal source."""
    vectors = np.zeros((obs["count"], 5, 3))
    counts = np.zeros((obs["count"], 5), dtype=int)
    if len(obs["frames"]):
        if source == "mesh":
            normals = obs["normal"]
        elif source == "parts":
            normals = decomposition.part_normals(parts, obs["point"])
        elif source == "hull":
            hull = ConvexHull(demo.vertices)
            _, which, _, _ = decomposition.closest(
                obs["hull"], demo.vertices, hull.simplices
            )
            normals = hull.equations[which, :3]
        else:
            raise ValueError(source)
        index = obs["frames"], obs["roles"]
        np.add.at(vectors, index, normals)
        np.add.at(counts, index, 1)
    return vectors, counts


def opposition(stats, roles):
    vectors, counts = stats
    others = [i for i in roles if i != 0]
    valid = (counts[:, :1] > 0) & (counts[:, others] > 0)
    dots = (vectors[:, :1] * vectors[:, others]).sum(axis=2)
    return int(valid.any(1).sum()), int(((dots < 0) & valid).any(1).sum())


def direction_feasibility(points, normals, support):
    """Nonnegative span tests without load bounds, after the final KP choice."""
    inward = -normals
    u = np.cross(inward, np.eye(3)[np.argmin(abs(inward), axis=1)])
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(inward, u)
    angles = np.arange(8)[:, None] * (np.pi / 4.0)
    rays = inward[:, None] + support.mu * (
        np.cos(angles) * u[:, None] + np.sin(angles) * v[:, None]
    )
    torque = np.cross((points - support.com)[:, None], rays) / support.length_m
    columns = np.concatenate((rays, torque), axis=2).reshape(-1, 6).T
    up = support.weight_up / np.linalg.norm(support.weight_up)
    target = np.r_[up, np.zeros(3)]

    def feasible(dim):
        # An L1 residual gives a feasible, bounded LP even for deficient contact sets.
        mat = np.column_stack((columns[:dim], np.eye(dim), -np.eye(dim)))
        cost = np.r_[np.zeros(columns.shape[1]), np.ones(dim * 2)]
        result = linprog(cost, A_eq=mat, b_eq=target[:dim], method="highs")
        if not result.success:
            raise RuntimeError(result.message)
        return bool(result.fun <= 1e-6)

    force = feasible(3)
    return force, force and feasible(6)
