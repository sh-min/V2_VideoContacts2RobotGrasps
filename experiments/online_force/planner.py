"""Small soft-wrench QP with a fixed normal-force budget and bounded command changes."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import LinearConstraint, minimize

from video_grasps.gpu_lift.force_qp import ForceSettings, PlanningError


@dataclass(frozen=True)
class Control:
    period_s: float = 0.010
    normal_rate_n_s: float = 10.0
    tangent_gain: float = 0.25
    tangent_limit_n: float = 0.30
    change_cost: float = 0.025
    reference_cost: float = 0.005
    friction_cost: float = 0.04
    measured_cost: float = 0.01


def redistribute(
    points, inward, com, measured, loads, initial, previous, required_up, control=Control(), *, conserve=False
):
    """All vectors are in world coordinates. Inactive contacts cannot supply a planned wrench."""
    s = ForceSettings()
    n = len(initial)
    if not all(
        np.isfinite(x).all() for x in (points, inward, com, measured, loads, initial, previous, required_up)
    ):
        raise PlanningError("Nonfinite contact observation or command")
    if (
        not np.allclose(np.linalg.norm(inward, axis=1), 1, atol=1e-5)
        or (initial < s.min_normal_n).any()
        or (initial > s.max_normal_n).any()
        or (loads < 0).any()
        or required_up <= 0
    ):
        raise PlanningError("Invalid contact frame, force budget or weight")
    # Use the measured center and load-weighted inward normal of each contact patch.
    normal = inward / np.linalg.norm(inward, axis=1, keepdims=True)
    t = np.cross(normal, np.eye(3)[np.argmin(np.abs(normal), axis=1)])
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    basis = np.stack((normal, t, np.cross(normal, t)), axis=1)
    local = np.einsum("ijk,ik->ij", basis, measured)
    # Reduce the wrench attributed to a contact that is barely loaded.
    confidence = np.clip(loads / 0.05, 0.0, 1.0)
    arms = points - com
    length = max(1.0e-3, float(np.sqrt(np.mean(np.sum(arms**2, axis=1)))))
    wrench = np.concatenate((basis, np.cross(arms[:, None, :], basis) / length), axis=2)
    A = (confidence[:, None, None] * wrench).reshape(-1, 6).T
    goal = np.array([0.0, 0.0, required_up, 0.0, 0.0, 0.0])

    # Same inscribed octagon and normal limits as G. No increase of the total setpoint.
    angle = (np.arange(8) + 0.5) * np.pi / 4
    facets = np.column_stack((np.full(8, -s.friction * np.cos(np.pi / 8)), np.cos(angle), np.sin(angle)))
    total = np.zeros(3 * n)
    total[::3] = 1
    cone = np.kron(np.eye(n), facets)
    budget = float(initial.sum())
    if conserve:
        # Keep equality and inequality constraints separate for SLSQP. The
        # initial sum is constant even after temporary loss of a contact.
        constraints = (
            LinearConstraint(cone, -np.inf, 0.0),
            LinearConstraint(total[None, :], budget, budget),
        )
    else:
        constraints = LinearConstraint(np.vstack([cone, total]), -np.inf, np.r_[np.zeros(8 * n), budget])
    delta = control.normal_rate_n_s * control.period_s
    lo = np.maximum(previous - delta, s.min_normal_n)
    hi = np.minimum(previous + delta, s.max_normal_n)
    bounds = [(lo[i // 3], hi[i // 3]) if i % 3 == 0 else (None, None) for i in range(3 * n)]

    # A heavily used friction cone makes tangential load more expensive there.
    # Simultaneously bias that normal towards supporting the measured tangential force.
    tangent = np.linalg.norm(local[:, 1:], axis=1)
    demand = tangent / s.friction
    usage = np.minimum(demand / np.maximum(loads, 0.05), 2.0) * confidence
    cost = np.zeros((n, 3))
    cost[:, 0] = control.change_cost + control.reference_cost
    target = np.zeros_like(cost)
    target[:, 0] = control.change_cost * previous + control.reference_cost * initial
    reserve = control.friction_cost * np.clip(usage - 1, 0, 1)
    cost[:, 0] += reserve
    target[:, 0] += reserve * np.minimum(demand, s.max_normal_n)
    cost[:, 1:] = (control.measured_cost + control.friction_cost * usage**2)[:, None]
    target[:, 1:] = control.measured_cost * local[:, 1:] * confidence[:, None]

    H = A.T @ A + np.diag(cost.ravel())
    b = A.T @ goal + target.ravel()
    x0 = np.zeros(3 * n)
    x0[::3] = previous
    result = minimize(
        lambda x: (0.5 * x @ (H @ x) - b @ x, H @ x - b),
        x0,
        jac=True,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1.0e-9, "maxiter": 150},
    )
    x = result.x
    if (
        not result.success
        or not np.isfinite(x).all()
        or (cone @ x).max() > 1.0e-7
        or total @ x > budget + 1.0e-7
        or (conserve and total @ x < budget - 1.0e-7)
        or np.any(x[::3] < lo - 1.0e-7)
        or np.any(x[::3] > hi + 1.0e-7)
    ):
        raise PlanningError(f"Redistribution QP failed: {result.message}")
    new = x[::3].copy()
    plan = np.einsum("ij,ijk->ik", x.reshape(n, 3), basis) * confidence[:, None]
    residual = A @ x - goal
    residual[3:] *= length
    return new, plan, residual, usage
