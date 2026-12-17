"""One bounded soft-wrench QP per frozen contact set, before any simulation."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import LinearConstraint, minimize

from ..stage05_lift.normal_lift import Settings


DAMPING_ARMS = {"G": "lift", "F": "off", "H": "object"}
PRELOAD_ARMS = ("E", *DAMPING_ARMS)


@dataclass(frozen=True)
class ForceSettings:
    # Same conservative planning friction and normal bounds as the old LP.
    friction: float = 0.62
    min_normal_n: float = 0.15
    max_normal_n: float = 2.5
    effort_weight: float = 1.0e-3
    # Peak positive acceleration of the existing cubic vertical trajectory.
    peak_accel_m_s2: float = 6 * Settings().commanded_lift_m / Settings().lift_s ** 2


class PlanningError(RuntimeError):
    """A numerical failure is a retryable error, distinct from a residual wrench."""


def planning_mass(arm, physical_kg):
    if arm not in ("C", "D", *PRELOAD_ARMS) or not np.isfinite(physical_kg) or physical_kg <= 0:
        raise ValueError("Expected a force study arm and a positive physical mass")
    return 0.12 if arm == "C" else physical_kg


def check_preload(preload_n, settings=ForceSettings()):
    if not settings.min_normal_n <= preload_n <= settings.max_normal_n:
        raise ValueError(
            f"Expected a preload between {settings.min_normal_n} and {settings.max_normal_n} N"
        )


def plan_forces(points, normals, com, mass_kg, gravity, settings=ForceSettings(), *, preload_n=None):
    """Fit 3-D contact forces in world coordinates. Only normal loads drive the DOT servo."""
    p, n, center = (np.asarray(x, dtype=float) for x in (points, normals, com))
    s = settings
    if (
        p.ndim != 2
        or not 2 <= len(p) <= 5
        or p.shape[1] != 3
        or n.shape != p.shape
        or center.shape != (3,)
        or not np.isfinite(p).all()
        or not np.isfinite(center).all()
        or not np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-5, rtol=0)
        or not np.isfinite([mass_kg, gravity, *vars(s).values()]).all()
        or min(mass_kg, gravity, s.friction, s.effort_weight) <= 0
        or s.peak_accel_m_s2 < 0
        or not 0 < s.min_normal_n < s.max_normal_n <= Settings().force_limit_n
    ):
        raise ValueError("Invalid frozen contacts, physical parameters or force bounds")

    # x_i = (normal, tangent_1, tangent_2) in an orthonormal basis at each DOT.
    count = len(p)
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    u = np.cross(n, np.eye(3)[np.argmin(np.abs(n), axis=1)])
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    basis = np.stack((-n, u, np.cross(n, u)), axis=1)
    arms = p - center
    length = max(float(np.sqrt(np.mean(np.sum(arms**2, axis=1)))), 1.0e-3)
    moments = np.cross(arms[:, None, :], basis)
    matrix = np.concatenate((basis, moments / length), axis=2).reshape(-1, 6).T
    upward = float(mass_kg * (gravity + s.peak_accel_m_s2))
    target = np.array([0.0, 0.0, upward, 0.0, 0.0, 0.0])

    # Eight inscribed facets, with the two axial normal bounds per contact.
    angles = (np.arange(8) + 0.5) * np.pi / 4
    facets = np.column_stack(
        (np.full(8, -s.friction * np.cos(np.pi / 8)), np.cos(angles), np.sin(angles))
    )
    rows = np.vstack(([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], facets))
    cap = np.tile([s.max_normal_n, -s.min_normal_n, *np.zeros(8)], count)
    constraints = LinearConstraint(np.kron(np.eye(count), rows), -np.inf, cap)

    # E shifts only the normal components of the regularizer. The tangential
    # penalty, force bounds, wrench target and feasible initial point stay fixed.
    reference = np.zeros(3 * count)
    if preload_n is not None:
        check_preload(preload_n, s)
        reference[::3] = preload_n

    def objective(x):
        error = matrix @ x - target
        delta = x - reference
        cost = (error @ error + s.effort_weight * (delta @ delta)) / 2
        return cost, matrix.T @ error + s.effort_weight * delta

    x0 = np.tile([s.min_normal_n, 0.0, 0.0], count)
    result = minimize(
        objective,
        x0,
        jac=True,
        method="SLSQP",
        constraints=constraints,
        options={"ftol": 1.0e-11, "maxiter": 200},
    )
    if (
        not result.success
        or not np.isfinite(result.x).all()
        or np.max(constraints.A @ result.x - cap) > 1.0e-8
    ):
        raise PlanningError(f"Contact QP did not converge within constraints: {result.message}")
    local = result.x.reshape(count, 3)
    loads = local[:, 0].clip(s.min_normal_n, s.max_normal_n)
    forces = np.einsum("ij,ijk->ik", local, basis)
    error = matrix @ result.x - target
    plan = {
        "planner_mass_kg": float(mass_kg),
        "required_up_n": upward,
        "predicted_forces_world_n": forces.tolist(),
        "force_residual_n": float(np.linalg.norm(error[:3])),
        "torque_residual_nm": float(length * np.linalg.norm(error[3:])),
        "lever_scale_m": length,
        "normal_at_cap": int(np.count_nonzero(loads >= s.max_normal_n - 1e-7)),
        "normal_total_n": float(loads.sum()),
    }
    if preload_n is not None:
        plan.update(
            preload_n=float(preload_n),
            normal_at_floor=int(np.count_nonzero(loads <= s.min_normal_n + 1e-7)),
        )
    return loads, plan
