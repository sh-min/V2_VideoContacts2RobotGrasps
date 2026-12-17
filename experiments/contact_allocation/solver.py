"""Small convex force allocation problem. All vectors are in the world frame."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from video_grasps.compare.transfer import TIP_LIMIT_N


@dataclass(frozen=True)
class AllocationSettings:
    prior_weight: float = 0.10
    continuity_weight: float = 0.02
    min_length_m: float = 0.015
    tip_limit_n: float = TIP_LIMIT_N
    tolerance: float = 1e-8
    iterations: int = 60


_ANGLES = (np.arange(8) + 0.5) * np.pi / 4
_COS = np.cos(_ANGLES)[:, None]
_SIN = np.sin(_ANGLES)[:, None]
_CONE_SCALE = np.cos(np.pi / 8)


def _friction_rows(normals, friction):
    """Eight planes bounding an inscribed friction pyramid per compressive contact."""
    u = np.cross(normals, np.eye(3)[np.argmin(np.abs(normals), axis=1)])
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(normals, u)
    facets = friction[:, None, None] * _CONE_SCALE * normals[:, None] - _COS * u[:, None] - _SIN * v[:, None]
    # Include the unilateral plane separately so zero sliding friction is well defined.
    planes = np.concatenate((normals[:, None], facets), axis=1)
    count = len(normals)
    return (np.eye(count)[:, None, :, None] * planes[:, :, None, :]).reshape(9 * count, 3 * count)


def wrench_matrix(arms):
    """Map stacked forces to net force and moment about the actual object COM."""
    bases = np.broadcast_to(np.eye(3), (len(arms), 3, 3))
    return np.concatenate((bases, np.cross(arms[:, None], bases)), axis=2).reshape(-1, 6).T


def allocate(
    arms, normals, friction, goal, prior, previous, motor, base, limits, scale, settings=AllocationSettings()
):
    """Minimize wrench error with bounded effort, even when exact matching is impossible.

    The input contains only loaded pads. A zero new force is always admissible
    because base already reserves the feasible posture and approach commands.
    """
    n = len(arms)
    if n == 0:
        return np.empty((0, 3)), 0
    s = settings
    if (
        not np.allclose(np.linalg.norm(normals, axis=1), 1.0, rtol=0, atol=1e-7)
        or not np.isfinite(friction).all()
        or np.any(friction < 0)
        or np.any(base < limits[:, 0])
        or np.any(base > limits[:, 1])
    ):
        raise ValueError("Invalid compressive contacts or reserved actuator effort")

    mapping = wrench_matrix(arms)
    length = max(scale, s.min_length_m)
    mapping[3:] /= length
    target = np.array(goal, dtype=float, copy=True)
    target[3:] /= length
    h = mapping.T @ mapping + (s.prior_weight + s.continuity_weight) * np.eye(3 * n)
    b = mapping.T @ target + s.prior_weight * prior.ravel() + s.continuity_weight * previous.ravel()
    # Standardize the actuator inequalities into force units for the optimizer.
    relevant = np.linalg.norm(motor, axis=1) > 1e-12
    gain = motor[relevant]
    slope = np.linalg.norm(gain, axis=1)
    gain = gain / slope[:, None]
    rows = _friction_rows(normals, friction)
    linear = np.vstack((rows, gain, -gain))
    slack = np.concatenate(
        (
            np.zeros(len(rows)),
            (base[relevant] - limits[relevant, 0]) / slope,
            (limits[relevant, 1] - base[relevant]) / slope,
        )
    )
    diagonal = -2 * np.eye(n)[:, :, None]

    def constraints(x):
        f = x.reshape(n, 3)
        return np.concatenate((linear @ x + slack, s.tip_limit_n**2 - np.einsum("ij,ij->i", f, f)))

    def gradient(x):
        return np.vstack((linear, (diagonal * x.reshape(n, 3)).reshape(n, -1)))

    def cost(x):
        hx = h @ x
        return (0.5 * hx - b) @ x

    result = minimize(
        cost,
        previous.ravel(),
        jac=lambda x: h @ x - b,
        method="SLSQP",
        constraints={"type": "ineq", "fun": constraints, "jac": gradient},
        options={"ftol": s.tolerance, "maxiter": s.iterations},
    )
    x = result.x
    if (
        not result.success
        or not np.isfinite(x).all()
        or constraints(x).min() < -1e-7
        or np.any(base + motor @ x < limits[:, 0] - 1e-8)
        or np.any(base + motor @ x > limits[:, 1] + 1e-8)
    ):
        raise RuntimeError(f"Contact allocation failed ({n} pads): {result.message}")
    # Remove roundoff at the sphere boundary with a common contraction. The
    # friction cones and the motor box containing base both remain feasible.
    f = x.reshape(n, 3)
    return f / max(1.0, np.linalg.norm(f, axis=1).max() / s.tip_limit_n), int(result.nit)
