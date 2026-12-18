"""Predict Q's upward force and tilt moment at settled object poses."""

import numpy as np

from video_grasps.gpu_lift.force_qp import ForceSettings, PlanningError, plan_forces
from video_grasps.gpu_lift.mesh_study import PRELOAD_N


def offset_mm(support, points, rotation):
    """XY distance from the COM to each contact convex hull. Diagnostic only."""
    xy = ((np.asarray(points, dtype=float) - support.com) @ np.asarray(rotation).T)[..., :2]
    if xy.ndim not in (2, 3) or xy.shape[-2] < 2:
        raise ValueError("Expected one or more sets with at least two contacts each")
    # The origin is inside iff no open half-plane through it contains all
    # contacts. Test that by finding the largest circular gap in directions.
    angle = np.sort(np.arctan2(xy[..., 1], xy[..., 0]), axis=-1)
    gaps = np.diff(angle, append=angle[..., :1] + 2 * np.pi, axis=-1)
    inside = gaps.max(axis=-1) <= np.pi
    # For an exterior point the closest hull point lies on a segment between
    # two contacts. Enumerating all pairs also handles lines and repeated sites.
    i, j = np.triu_indices(xy.shape[-2], 1)
    start = xy[..., i, :]
    edge = xy[..., j, :] - start
    length2 = (edge * edge).sum(-1)
    t = np.divide(-(start * edge).sum(-1), length2, out=np.zeros_like(length2), where=length2 > 0)
    nearest = start + t.clip(0, 1)[..., None] * edge
    distance = np.linalg.norm(nearest, axis=-1).min(axis=-1)
    result = np.where(inside, 0.0, 1000 * distance)
    return result if result.ndim else float(result)


def _world(support, points, normals, rotation, gravity):
    weight = float(np.linalg.norm(support.weight_up))
    if weight <= 0 or support.length_m <= 0 or gravity <= 0:
        raise ValueError("Positive weight, object radius and gravity required")
    if rotation is None:
        z = support.weight_up / weight
        y = np.cross(z, np.eye(3)[np.argmin(np.abs(z))])
        y /= np.linalg.norm(y)
        rotation = np.stack((np.cross(y, z), y, z))
    rotation = np.asarray(rotation, dtype=float)
    if not np.allclose(rotation @ support.weight_up, [0, 0, weight], atol=1e-8):
        raise ValueError("Object rotation is inconsistent with support weight")
    return (points - support.com) @ rotation.T, normals @ rotation.T, rotation, weight


def _predict(support, points, normals, rotation, gravity):
    p, n, rotation, weight = _world(support, points, normals, rotation, gravity)
    _, plan = plan_forces(p, n, np.zeros(3), weight / gravity, gravity, preload_n=PRELOAD_N)
    forces = np.asarray(plan["predicted_forces_world_n"])
    force = forces.sum(0)
    torque = np.cross(p, forces).sum(0)
    tilt = np.linalg.norm(torque[:2])
    details = {
        "score": float(np.hypot(plan["force_residual_n"], tilt / support.length_m) / weight),
        "up_ratio": float(force[2] / weight),
        "torque_mm": float(1000 * tilt / weight),
    }
    # Translating an application point by delta changes moment by delta x F.
    # Only the wrist hypothesis moves. The contact sites will be found afresh.
    delta = np.zeros(3)
    if force[2] > 0:
        delta[:2] = np.array([torque[1], -torque[0]]) / max(weight, force[2])
    return details, rotation.T @ delta


def wrist_shift(support, points, normals, *, rotation=None, gravity=9.81):
    """One horizontal tilt correction, expressed in object coordinates (metres)."""
    return _predict(support, points, normals, rotation, gravity)[1]


def lift_details(support, points, normals, *, rotation=None, gravity=9.81):
    """Return E_lift, Fz/(mg) and horizontal moment/(mg) in millimetres."""
    return _predict(support, points, normals, rotation, gravity)[0]


def lift_score(support, points, normals, *, rotation=None, gravity=9.81):
    return lift_details(support, points, normals, rotation=rotation, gravity=gravity)["score"]


def _faces(settings):
    # Match plan_forces' inscribed octagon and the two normal load bounds.
    angles = (np.arange(8) + 0.5) * np.pi / 4
    cone = np.column_stack(
        (np.full(8, -settings.friction * np.cos(np.pi / 8)), np.cos(angles), np.sin(angles), np.zeros(8))
    )
    return np.vstack(([1, 0, 0, settings.max_normal_n], [-1, 0, 0, -settings.min_normal_n], cone))


def batch_lift_scores(support, points, normals, *, rotation=None, gravity=9.81, device="cuda:0"):
    """Score every complete reachable combination before pruning to three per wrist."""
    p, n, _, weight = _world(support, points, normals, rotation, gravity)
    if p.ndim != 3 or p.shape != n.shape or not 2 <= p.shape[1] <= 5 or p.shape[2] != 3:
        raise ValueError("Expected (sets, 2..5 contacts, 3) points and normals")
    if len(p) == 0:
        return np.empty(0)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    if not np.isfinite(p).all() or not np.allclose(norm, 1, atol=1e-5, rtol=0):
        raise ValueError("Expected finite contacts and unit normals")
    if device == "cpu":
        return np.asarray(
            [
                lift_score(support, a, b, rotation=rotation, gravity=gravity)
                for a, b in zip(points, normals, strict=True)
            ]
        )

    from .search_kernel import cuda_solve

    # Q scales moments by the RMS contact radius inside the QP. The ranking
    # uses the same object radius across all candidates, not the QP's scale.
    n /= norm
    u = np.cross(n, np.eye(3)[np.argmin(np.abs(n), axis=-1)])
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    basis = np.stack((-n, u, np.cross(n, u)), axis=2)
    length = np.maximum(np.sqrt(np.mean((p * p).sum(-1), axis=1)), 1e-3)
    moments = np.cross(p[:, :, None, :], basis)
    matrix = np.concatenate((basis, moments / length[:, None, None, None]), axis=3)
    matrix = np.ascontiguousarray(matrix.reshape(len(p), -1, 6).transpose(0, 2, 1))
    settings = ForceSettings()
    required = weight / gravity * (gravity + settings.peak_accel_m_s2)
    faces = _faces(settings)
    x, pivots = cuda_solve(matrix, faces, settings.effort_weight, PRELOAD_N, required, device)
    if (
        (pivots <= 0).any()
        or not np.isfinite(x).all()
        or np.max(x.reshape(-1, 3) @ faces[:, :3].T - faces[:, 3]) > 1e-8
    ):
        raise PlanningError("CUDA contact QP did not converge within constraints")
    result = (matrix @ x[..., None])[..., 0]
    force_error = np.linalg.norm(result[:, :3] - [0, 0, required], axis=1)
    tilt = np.linalg.norm(result[:, 3:5], axis=1) * length
    return np.hypot(force_error, tilt / support.length_m) / weight
