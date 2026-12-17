"""Re-fit the native pads at fixed I anchors before replaying the same force trace."""

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from video_grasps.compare.fit import Fit
from video_grasps.stage05_lift.contacts import collision_ids
from video_grasps.stage05_lift.evidence import LiftCriteria
from video_grasps.stage06_robot_hand.dot_recording import set_free
from video_grasps.stage06_robot_hand.measurements import native_contact_layout

NO_CLEAR_START = "No clear near-grasp start for this hand and demonstration"
LENGTH = 0.05  # scale the wrist translation variables in metres
OPEN_GAP = 0.004
PATH = (0.0, 0.5, 0.8)  # fractions of the smooth opening-to-closure interpolation
IK_SEED_FRACTIONS = (0.0, 0.5)  # fraction of opening applied to I's closed controls
OUTSIDE_TOLERANCE_WEIGHT = 2.0
ANCHOR_GUARD_WEIGHT = 32.0
MAX_START_HEIGHT = 0.16


def _skew(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def _right_jacobian(w):
    """Differentiate Exp(w) in the local angular velocity convention of a free joint."""
    k = _skew(w)
    angle = np.linalg.norm(w)
    if angle < 1e-5:
        return np.eye(3) - 0.5 * k + (k @ k) / 6
    return np.eye(3) - ((1 - np.cos(angle)) / angle**2) * k + ((angle - np.sin(angle)) / angle**3) * (k @ k)


def _minimize(residual, initial, lower, upper, steps):
    # A residual evaluation also returns its Jacobian. Share the MuJoCo pass.
    def fun(x):
        values, fun.jacobian = residual(x)
        return values

    result = least_squares(
        fun,
        np.clip(initial, lower, upper),
        jac=lambda x: fun.jacobian,
        bounds=(lower, upper),
        max_nfev=steps,
        ftol=1e-6,
        xtol=1e-6,
    )
    if not np.isfinite(result.x).all() or result.status < 0:
        raise ValueError("Invalid contact IK solution")
    return result


class _Geometry:
    """Analytic native-hand point Jacobians and local signed-distance derivatives."""

    def __init__(self, model, demo, binding):
        self.m = model
        self.d = mj.MjData(model)
        self.binding = binding
        self.hand = binding.hand
        _, _, primary, _, self.robot, self.pads = native_contact_layout(model, binding)
        self.parts = np.asarray(collision_ids(model, primary))
        self.part_set = set(self.parts)
        self.bodies = [model.body(name).id for name in binding.body_names]
        self.n = len(self.bodies)
        self.lo, hi = self.hand.control_bounds.T
        self.span = hi - self.lo
        joints = [model.joint(name).id for name in self.hand.joint_names]
        self.qadr = model.jnt_qposadr[joints]
        self.dofs = model.jnt_dofadr[joints]
        self.wrist = int(model.joint("robot_free").dofadr[0])
        set_free(model, self.d, "object_free", demo.pose)
        self.jp = np.empty((3, model.nv))
        self.jr = np.empty_like(self.jp)

    def place(self, wrist, u, rotation_delta):
        # Columns parametrize wrist translation, local wrist rotation and motor fractions.
        controls = self.lo + self.span * u
        set_free(self.m, self.d, "robot_free", wrist)
        self.d.qpos[self.qadr] = self.hand.controls_to_qpos(controls)
        mj.mj_fwdPosition(self.m, self.d)
        self.mapping = np.zeros((self.m.nv, 6 + len(u)))
        j = self.wrist
        self.mapping[j : j + 3, :3] = np.eye(3) * LENGTH
        self.mapping[j + 3 : j + 6, 3:6] = _right_jacobian(rotation_delta)
        if self.hand.name == "robotiq_2f85":
            knots, q = self.hand.lookup
            end = int(np.clip(np.searchsorted(knots, controls[0]), 1, len(knots) - 1))
            slope = (q[end] - q[end - 1]) / (knots[end] - knots[end - 1])
            self.mapping[self.dofs, 6] = slope * self.span[0]
        else:
            self.mapping[self.dofs, 6:] = self.hand.control_inverse * self.span

    def tips(self):
        rotations = self.d.xmat[self.bodies].reshape(-1, 3, 3)
        points = self.d.xpos[self.bodies] + np.einsum("nij,nj->ni", rotations, self.binding.points_body)
        axes = np.einsum("nij,nj->ni", rotations, self.binding.normals_body)
        dp = np.empty((self.n, 3, self.mapping.shape[1]))
        da = np.empty_like(dp)
        for i, body in enumerate(self.bodies):
            mj.mj_jac(self.m, self.d, self.jp, self.jr, points[i], body)
            dp[i] = self.jp @ self.mapping
            da[i] = -_skew(axes[i]) @ self.jr @ self.mapping
        return points, axes, dp, da

    def _bounds(self, ids):
        axes = self.d.geom_xmat[ids].reshape(-1, 3, 3)
        boxes = self.m.geom_aabb[ids]
        center = self.d.geom_xpos[ids] + np.einsum("nij,nj->ni", axes, boxes[:, :3])
        radius = np.einsum("nij,nj->ni", abs(axes), boxes[:, 3:])
        return center, radius

    def distances(self):
        """Use a conservative world AABB lower bound, including every overlapping part."""
        m, d = self.m, self.d
        gaps = np.full(self.n, 0.05)
        dg = np.zeros((self.n, m.nv))
        centers, radii = self._bounds(self.parts)
        pads, half = self._bounds(list(self.pads))
        segment = np.empty(6)
        for k, (pad, slot) in enumerate(self.pads.items()):
            separation = np.maximum(0.0, abs(centers - pads[k]) - radii - half[k])
            lower = np.linalg.norm(separation, axis=1)
            for idx in np.argsort(lower):
                if lower[idx] > max(0.0, gaps[slot]) + 1e-8:
                    break
                part = self.parts[idx]
                distance = mj.mj_geomDistance(m, d, pad, part, 0.05, segment)
                if distance == 0.0:
                    # MuJoCo 3.3 GJK can return zero with disjoint witnesses. A
                    # translated distance minus the translation is a lower bound
                    # on separation. Use micron-scale offsets for this check only.
                    center = d.geom_xpos[pad].copy()
                    try:
                        for axis in range(3):
                            d.geom_xpos[pad] = center
                            d.geom_xpos[pad, axis] += 1e-7
                            bound = mj.mj_geomDistance(m, d, pad, part, 0.05, segment) - 1e-7
                            if bound > 1e-7:
                                distance = bound
                                break
                    finally:
                        d.geom_xpos[pad] = center
                if distance >= gaps[slot]:
                    continue
                gaps[slot] = distance
                delta = segment[:3] - segment[3:]
                if distance != 0.0 and np.linalg.norm(delta) > 1e-10:
                    normal = delta * np.sign(distance) / np.linalg.norm(delta)
                else:
                    # On exact contact the witness segment can collapse to a point.
                    normal = -d.xmat[self.bodies[slot]].reshape(3, 3) @ self.binding.normals_body[slot]
                mj.mj_jac(m, d, self.jp, None, segment[:3], m.geom_bodyid[pad])
                dg[slot] = normal @ self.jp

        # Use a fourth norm per hand geom so opposing contacts both contribute
        # as the deepest collision switches. The table and object pose stay fixed.
        excess = np.zeros(m.ngeom)
        de = np.zeros((m.ngeom, m.nv))
        for contact in d.contact:
            a, b = contact.geom
            if a not in self.robot and b not in self.robot:
                continue
            if (a in self.pads and b in self.part_set) or (b in self.pads and a in self.part_set):
                continue
            k = a if a in self.robot else b
            if contact.dist >= 0:
                continue
            depth = -contact.dist
            excess[k] += depth**4
            for geom, sign in ((a, 1), (b, -1)):
                if geom in self.robot:
                    mj.mj_jac(m, d, self.jp, None, contact.pos, m.geom_bodyid[geom])
                    de[k] += sign * depth**3 * (contact.frame[:3] @ self.jp)
        excess = excess**0.25
        de /= np.maximum(excess, 1e-15)[:, None] ** 3
        return gaps, excess, dg @ self.mapping, de @ self.mapping


def solve(model, demo, binding, targets, initial):
    """Optimize the I wrist and controls without changing any DOTs or force commands."""
    geo = _Geometry(model, demo, binding)
    anchors = demo.world(targets["point_object"])
    outward = targets["normal_object"] @ demo.rotation.T
    tol = LiftCriteria().contact_tolerance_m
    # Keep the individual pad close to the DOT while resolving interference.
    # Apply the same guard to every hand and digit, even on difficult fits.
    guard = np.maximum(tol, initial.error)
    start = np.r_[np.zeros(6), (initial.controls - geo.lo) / geo.span]
    regularization = np.r_[np.full(6, 1.0), np.full(len(geo.lo), 2.0)]

    def place_closed(x):
        wrist = initial.wrist.copy()
        wrist[:3, 3] += x[:3] * LENGTH
        wrist[:3, :3] = initial.wrist[:3, :3] @ Rotation.from_rotvec(x[3:6]).as_matrix()
        geo.place(wrist, x[6:], x[3:6])
        return wrist

    def closed_cost(x):
        place_closed(x)
        points, axes, dp, da = geo.tips()
        gap, excess, dg, de = geo.distances()
        diff = points - anchors
        error = np.linalg.norm(diff, axis=1)
        # Emphasize individual tips outside the existing contact tolerance.
        over = np.maximum(0, error - tol)
        derr = np.einsum("ni,nij->nj", diff, dp) / np.maximum(error, tol)[:, None]
        dover = (error > tol)[:, None] * derr
        outside = np.maximum(0, error - guard)
        doutside = (error > guard)[:, None] * derr
        scale = np.where(gap < 0, 6000.0, 4000.0)
        values = np.r_[
            (diff * 1000).ravel(),
            over * (1000 * OUTSIDE_TOLERANCE_WEIGHT),
            ((axes + outward) * 8).ravel(),
            gap * scale,
            excess * 8000,
            (x - start) * regularization,
            outside * (1000 * ANCHOR_GUARD_WEIGHT),
        ]
        jac = np.vstack(
            (
                dp.reshape(-1, len(x)) * 1000,
                dover * (1000 * OUTSIDE_TOLERANCE_WEIGHT),
                da.reshape(-1, len(x)) * 8,
                dg * scale[:, None],
                de * 8000,
                np.diag(regularization),
                doutside * (1000 * ANCHOR_GUARD_WEIGHT),
            )
        )
        return values, jac

    bounds = (np.r_[np.full(6, -1.0), np.zeros_like(geo.lo)], np.r_[np.full(6, 1.0), np.ones_like(geo.lo)])
    # Both starts are always evaluated with the same cost, before any replay.
    offset = (initial.opened - initial.controls) / geo.span
    trials = [
        _minimize(closed_cost, start + np.r_[np.zeros(6), ratio * offset], *bounds, 70)
        for ratio in IK_SEED_FRACTIONS
    ]
    x = min(trials, key=lambda result: result.cost).x
    wrist = place_closed(x)
    gaps = geo.distances()[0]
    error = np.linalg.norm(geo.tips()[0] - anchors, axis=1)
    closed = geo.lo + x[6:] * geo.span

    # Vary opening and wrist height together along the existing smooth approach.
    opening = np.r_[max(0.0, initial.start_wrist[2, 3] - initial.wrist[2, 3]) / LENGTH, x[6:] + offset]

    def place_open(u, fraction=0.0):
        pose = wrist.copy()
        pose[2, 3] += (1.0 - fraction) * LENGTH * u[0]
        geo.place(pose, (1.0 - fraction) * u[1:] + fraction * x[6:], np.zeros(3))
        return pose

    def open_cost(u):
        values = [np.r_[u[0] * 3, (u[1:] - x[6:]) * 4]]
        jac = [np.diag(np.r_[3, np.full(len(geo.lo), 4)])]
        for fraction in PATH:
            place_open(u, fraction)
            gap, excess, dg, de = geo.distances()
            delta = gap - OPEN_GAP * (1.0 - fraction)
            scale = np.where(delta < 0.0, 3000.0, 500.0)
            # Only the wrist's vertical offset and open controls vary.
            cols = [2, *range(6, len(x))]
            values.extend([delta * scale, excess * 10000])
            jac.extend(
                [(1.0 - fraction) * scale[:, None] * dg[:, cols], (1.0 - fraction) * de[:, cols] * 10000]
            )
            if fraction == 0:
                values.extend([np.minimum(gap - 0.0005, 0) * 40000, excess * 40000])
                jac.extend([(gap < 0.0005)[:, None] * dg[:, cols] * 40000, de[:, cols] * 40000])
        return np.concatenate(values), np.vstack(jac)

    u = _minimize(
        open_cost, opening, np.zeros_like(opening), np.r_[MAX_START_HEIGHT / LENGTH, np.ones_like(geo.lo)], 40
    ).x
    # Project onto the closest clear opening in a fixed aperture/height grid.
    # This changes neither the closed target nor the controller.
    neutral = (np.clip(np.zeros_like(geo.lo), geo.lo, geo.lo + geo.span) - geo.lo) / geo.span
    heights = np.arange(0.0, MAX_START_HEIGHT / LENGTH - u[0], 0.002 / LENGTH)
    candidates = [
        np.r_[h, a * (neutral - u[1:])]
        for a in (0.0, 0.05, 0.15, 0.35, 0.65, 1.0)
        for h in [*heights, MAX_START_HEIGHT / LENGTH - u[0]]
    ]
    for step in sorted(candidates, key=np.linalg.norm):
        opened = u + step
        start_wrist = place_open(opened)
        gap, excess, _, _ = geo.distances()
        if gap.min() > 0.00015 and excess.max() < 0.0001:
            return Fit(wrist, closed, geo.lo + opened[1:] * geo.span, start_wrist, error, gaps)
    raise ValueError(NO_CLEAR_START)
