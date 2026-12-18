"""Sampled native-hand access to a joint DOT set in the fixed, settled scene.

The wrist translates with the fingers open, then the motors close in place.
This is a geometric witness for a free wrist, not arm IK or a dynamic rollout.
"""

import numpy as np

from experiments.contact_ik.solver import OPEN_GAP, PATH, _minimize
from experiments.dot_reachability.solver import GAP, INTERFERENCE, limits
from video_grasps.stage06_robot_hand.measurements import HINGE_TOLERANCE_RAD

RETRACT_M = 0.040
OPEN_MIN_M = 0.0005
STEP_M = 0.001
STEP_RAD = 0.01


def _opening(geo, wrist, closed, closed_gap):
    """Solve for motor fractions, preserving native linkage at every evaluation."""

    def residual(u):
        values = [4 * (u - closed)]
        jac = [4 * np.eye(len(u))]
        for f in PATH:
            geo.place(wrist, (1 - f) * u + f * closed, np.zeros(3))
            gap, excess, dg, de = geo.distances()
            error = gap - ((1 - f) * OPEN_GAP + f * closed_gap)
            scale = np.where(error < 0, 3000.0, 500.0)
            values.extend([scale * error, 10000 * excess])
            jac.extend([(1 - f) * scale[:, None] * dg[:, 6:], (1 - f) * 10000 * de[:, 6:]])
        return np.concatenate(values), np.vstack(jac)

    return _minimize(residual, closed, np.zeros_like(closed), np.ones_like(closed), 32).x


def _directions(wrist, anchors):
    """Candidate retraction rays in world coordinates, with a common closure."""
    up = np.array([0.0, 0.0, 1.0])
    outward = wrist[:3, 3] - anchors.mean(0)
    outward /= max(float(np.linalg.norm(outward)), 1e-12)
    rays = {}
    for name, ray in (("up", up), ("wrist", outward), ("blend", up + outward)):
        length = np.linalg.norm(ray)
        if length > 1e-8 and all(np.linalg.norm(ray / length - d) > 1e-6 for d in rays.values()):
            rays[name] = ray / length
    return rays


def _violation(fitter, gap, approaching):
    """Inspect native joint equality constraints and all active collision pairs."""
    geo = fitter.geo
    joint, coupled = limits(geo, fitter.joints)
    if not np.isfinite(geo.d.qpos).all() or not np.isfinite(gap).all():
        raise ValueError("Nonfinite native approach geometry")
    if joint > HINGE_TOLERANCE_RAD:
        return "joint"
    if not coupled:
        return "coupling"
    for contact in geo.d.contact:
        a, b = contact.geom
        if a not in geo.robot:
            a, b = b, a
        if a not in geo.robot or contact.dist > 0:
            continue
        if b in geo.part_set:
            if a not in geo.pads:
                return "nonpad"
            # Also honor the native manifold if it reports a deeper contact
            # than the closest-pair witness returned by mj_geomDistance.
            gap[geo.pads[a]] = min(gap[geo.pads[a]], float(contact.dist))
        elif contact.dist < -INTERFERENCE:
            return "self_collision" if b in geo.robot else "table"
    if gap.min() < -GAP:
        return "penetration"
    if approaching and gap.min() < OPEN_MIN_M:
        return "approach_clearance"
    return None


def _sample(fitter, wrist, u, approaching):
    geo = fitter.geo
    geo.place(wrist, u, np.zeros(3))
    gap = geo.distances()[0]
    reason = _violation(fitter, gap, approaching)
    sample = {
        "wrist": wrist.copy(),
        "controls": geo.lo + geo.span * u,
        "joint_positions": geo.d.qpos[geo.qadr].copy(),
        "gap_m": gap,
        "phase": "approach" if approaching else "close",
    }
    return sample, reason


def _closure(fitter, wrist, opened, closed, closed_gap):
    """Bisect large steps in motor space, never interpolating coupled joints directly."""
    geo = fitter.geo
    ids = sorted(geo.robot)
    radii = geo.m.geom_rbound[ids]
    rows = []
    last = 0.0
    prev_pos = prev_rot = None
    todo = list(np.linspace(1, 0, 17))
    while todo:
        f = todo.pop()
        row, reason = _sample(fitter, wrist, (1 - f) * opened + f * closed, f == 0)
        if reason:
            return None, reason
        if f == 0 and np.any(row["gap_m"] - closed_gap < OPEN_MIN_M):
            return None, "insufficient_opening"

        positions, rotations = geo.d.geom_xpos[ids], geo.d.geom_xmat[ids]
        if rows:
            # Bound endpoint displacement on each hand geometry by translation
            # plus the chord at its bounding radius. This also covers the palm.
            shift = np.linalg.norm(positions - prev_pos, axis=1)
            chord = np.linalg.norm(rotations - prev_rot, axis=1) / np.sqrt(2)
            dq = abs(row["joint_positions"] - rows[-1]["joint_positions"])
            if dq.max() > STEP_RAD or (shift + radii * chord).max() > STEP_M:
                if f - last < 1e-6:
                    return None, "discontinuous_motion"
                todo.extend([f, 0.5 * (last + f)])
                continue
        rows.append(row)
        last, prev_pos, prev_rot = f, positions, rotations
    return rows, None


def plan_path(fitter, points, normals, pose):
    """Return JSON diagnostics and a native-control trajectory, or None on failure.

    Points and normals are object-local. Wrist transforms and the fixed reference
    pose are in world coordinates. Rows are geometric samples without timestamps.
    """
    if not pose["passed"]:
        raise ValueError("Approach requires a verified closed pose")
    wrist, closed = fitter._pose(pose["wrist"], pose["controls"])
    checked = fitter.check(points, normals, wrist, pose["controls"])
    if (
        not checked["passed"]
        or not np.array_equal(checked["joint_names"], pose["joint_names"])
        or not np.allclose(checked["joint_positions"], pose["joint_positions"], atol=1e-9, rtol=0)
    ):
        raise ValueError("Closed pose does not reproduce native DOT contacts")

    geo = fitter.geo
    rays = _directions(wrist, fitter.demo.world(np.asarray(points)))
    closed_gap = np.asarray(checked["gap_mm"]) * 0.001
    rejected = {}
    try:
        opened = _opening(geo, wrist, closed, closed_gap)
        closing, reason = _closure(fitter, wrist, opened, closed, closed_gap)
        steps = int(np.ceil(RETRACT_M / STEP_M))
        if reason:
            # Every direction contains this same fixed-wrist opening and closure.
            rejected = dict.fromkeys(rays, reason)
        else:
            for name, ray in rays.items():
                approach = []
                # Work outwards to reject blocked paths early. The open pose at
                # the join has already been sampled once by _closure.
                for i in range(1, steps + 1):
                    trial = wrist.copy()
                    trial[:3, 3] += ray * (RETRACT_M * i / steps)
                    row, reason = _sample(fitter, trial, opened, True)
                    if reason:
                        rejected[name] = reason
                        break
                    approach.append(row)
                else:
                    rows = approach[::-1] + closing
                    trajectory = {k: np.asarray([row[k] for row in rows]) for k in rows[0]}
                    trajectory.update(
                        joint_names=np.asarray(geo.hand.joint_names),
                        finger_names=np.asarray(geo.binding.finger_names),
                        reference_pose=np.asarray(fitter.demo.pose).copy(),
                        point_object=np.asarray(points).copy(),
                        normal_object=np.asarray(normals).copy(),
                    )
                    diagnostics = {
                        "passed": True,
                        "failed": [],
                        "tested": len(rejected) + 1,
                        "rejected": len(rejected),
                        "reasons": rejected,
                        "direction": name,
                        "samples": len(rows),
                        "retraction_mm": 1000 * RETRACT_M,
                        "min_approach_gap_mm": float(1000 * trajectory["gap_m"][: steps + 1].min()),
                        "min_closing_gap_mm": float(1000 * trajectory["gap_m"][steps + 1 :].min()),
                    }
                    return diagnostics, trajectory
        return {
            "passed": False,
            "failed": sorted(set(rejected.values())),
            "tested": len(rays),
            "rejected": len(rejected),
            "reasons": rejected,
        }, None
    finally:
        geo.place(wrist, closed, np.zeros(3))
