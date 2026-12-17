"""Constrained closed-pose IK on the measured compound collision shape."""

import mujoco as mj
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from experiments.contact_ik.solver import LENGTH, _skew
from experiments.dot_reachability.solver import GAP, INTERFERENCE, TARGET
from experiments.reachable_dots.fit import Fitter

# Aim just inside the final limit so boundary rounding cannot reject a fit.
SOLVER_LIMIT = GAP - 1e-6


def separation(gap, dg):
    """World-space correction at each pad's deepest contact (metres).

    A pure wrist translation moves every pad by the same amount. The first
    three columns of the signed-distance Jacobian therefore give the outward
    unit normals, including the sign reversal of a penetrating witness pair.
    """
    normal = dg[:, :3] / LENGTH
    return np.maximum(-gap, 0.0)[:, None] * normal


class _BudgetReached(Exception):
    """SLSQP may request several line-search evaluations per iteration."""


class ProjectedFitter(Fitter):
    def fit(self, points, normals, start, steps):
        if steps < 4:
            raise ValueError("Need at least four evaluations for alignment and projection")
        # Every seed takes the same path. The initial alignment is never
        # published without a new constrained solve and an exact pose check.
        seed = super().fit(points, normals, start, steps // 2)
        pose = self.project(
            points, normals, (seed["wrist"], seed["controls"]), steps - seed["nfev"], origin=start[0]
        )
        pose["projection"]["alignment_evals"] = seed["nfev"]
        pose["nfev"] += seed["nfev"]
        return pose

    def project(self, points, normals, start, budget, *, origin=None):
        """Solve for one wrist and native motor vector under g_i >= -SOLVER_LIMIT.

        The local separation condition is dg_i @ dx >= -gap_i - SOLVER_LIMIT.
        The objective targets zero signed gap. Recompute the active pad,
        compound part and surface correspondences at every nonlinear trial.
        """
        if budget < 1:
            raise ValueError("Positive projection budget required")
        geo = self.geo
        aligned, u = self._pose(*start)
        wrist0 = aligned if origin is None else np.asarray(origin, float)
        anchors, axes, *patch = self._targets(points, normals)
        # Keep B's wrist bounds relative to the original seed through both
        # phases, including when alignment ended near one of those bounds.
        translation = (aligned[:3, 3] - wrist0[:3, 3]) / LENGTH
        rotation = Rotation.from_matrix(wrist0[:3, :3].T @ aligned[:3, :3]).as_rotvec()
        x0 = np.r_[translation, rotation, u]
        # A unit solver step is roughly 1 mm, 0.01 radians or 1% motor range.
        units = np.r_[np.full(3, GAP / LENGTH), np.full(len(u) + 3, 0.01)]
        lower = (np.r_[np.full(6, -2.0), np.zeros_like(u)] - x0) / units
        upper = (np.r_[np.full(6, 2.0), np.ones_like(u)] - x0) / units
        best, cached_y, cached, nfev = None, None, None, 0

        def evaluate(y):
            nonlocal best, cached_y, cached, nfev
            # The objective, inequalities and both Jacobians share one
            # MuJoCo evaluation, even when SLSQP calls them out of order.
            if np.array_equal(y, cached_y):
                return cached
            if nfev >= budget:
                raise _BudgetReached
            nfev += 1
            x = x0 + units * np.clip(y, lower, upper)
            wrist = wrist0.copy()
            wrist[:3, 3] += LENGTH * x[:3]
            wrist[:3, :3] = wrist0[:3, :3] @ Rotation.from_rotvec(x[3:6]).as_matrix()
            geo.place(wrist, x[6:], x[3:6])
            witness = self._witness(anchors, axes, *patch)
            pad, normal, obj, outward, _, _ = witness
            gap, excess, dg, de = geo.distances()
            score = max(self._grade(anchors, witness, gap)[0].values())
            if best is None or score < best[0]:
                best = score, wrist, geo.lo + x[6:] * geo.span, separation(gap, dg)

            # Differentiate the current surface pair with respect to native
            # controls. The local correspondence changes on the next call.
            dp = np.empty((geo.n, 3, len(x)))
            dn = np.empty_like(dp)
            for i, body in enumerate(geo.bodies):
                mj.mj_jac(geo.m, geo.d, geo.jp, geo.jr, pad[i], body)
                dp[i] = geo.jp @ geo.mapping
                dn[i] = -_skew(normal[i]) @ geo.jr @ geo.mapping
            jp, jn = dp.reshape(-1, len(x)), dn.reshape(-1, len(x))
            r = np.concatenate(
                [
                    ((pad - obj) / GAP).ravel(),
                    ((pad - anchors) / TARGET).ravel(),
                    (normal + axes).ravel(),
                    (normal + outward).ravel(),
                    gap / GAP,
                    excess / INTERFERENCE,
                ]
            )
            jac = np.vstack([jp / GAP, jp / TARGET, jn, jn, dg / GAP, de / INTERFERENCE])
            # Keep all finger inequalities separate. No cancellation between
            # a pad in air and an opposing pad inside the object.
            cost = 0.5 * (r @ r + 1e-4 * (y @ y))
            gradient = (r @ jac) * units + 1e-4 * y
            cached_y = y.copy()
            cached = cost, gradient, (gap + SOLVER_LIMIT) / GAP, dg * units / GAP
            return cached

        y0 = np.zeros_like(x0)
        initial_gap = evaluate(y0)[2] * GAP - SOLVER_LIMIT
        try:
            result = minimize(
                lambda y: evaluate(y)[:2],
                y0,
                method="SLSQP",
                jac=True,
                bounds=list(zip(lower, upper)),
                constraints={
                    "type": "ineq",
                    "fun": lambda y: evaluate(y)[2],
                    "jac": lambda y: evaluate(y)[3],
                },
                options={"maxiter": budget, "ftol": 1e-7},
            )
            status = int(result.status)
        except _BudgetReached:
            status = 9  # SLSQP iteration limit

        # Solver convergence does not decide placement. Only the independently
        # re-evaluated closed pose may enter the set of verified candidates.
        _, wrist, controls, offset = best
        pose = self.check(points, normals, wrist, controls)
        pose["separated_pad_world_m"] = (np.asarray(pose["pad_point_world_m"]) + offset).tolist()
        pose["nfev"] = nfev
        pose["projection"] = {
            "before_gap_mm": (initial_gap * 1000).tolist(),
            "after_gap_mm": pose["gap_mm"],
            "remaining_separation_vector_mm": (offset * 1000).tolist(),
            "sqp_status": status,
            "sqp_evals": nfev,
        }
        return pose
