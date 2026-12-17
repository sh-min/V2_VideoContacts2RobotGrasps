"""Multi-start closed-pose IK. No changed anchors, controller or lift replay."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from experiments.contact_ik.solver import LENGTH, _Geometry, _minimize
from video_grasps.compare.fit import SEED, basis
from video_grasps.stage05_lift.evidence import LiftCriteria
from video_grasps.stage06_robot_hand.measurements import (
    HINGE_TOLERANCE_RAD, PENETRATION_TOLERANCE_M, _equality_limits, _equality_residuals,
)

from .models import check_joints
from .surface import front_surfaces, object_surface, project

TARGET = LiftCriteria().contact_tolerance_m
GAP = PENETRATION_TOLERANCE_M
INTERFERENCE = 0.0001
ANGLE = 60.0
# All starts are scheduled for every case, including cases without an archived fit.
ROTATIONS = [(0, 0, 0), (45, 0, 0), (-45, 0, 0), (0, 45, 0), (0, -45, 0), (0, 0, 45), (0, 0, -45)]


def starts(geo, anchors):
    thumb = list(geo.hand.entry["human_fingers"]).index(0)
    opposition = anchors[thumb] - np.delete(anchors, thumb, axis=0).mean(0)
    if np.linalg.norm(opposition) < 1e-9:
        opposition = anchors[thumb] - anchors[(thumb + 1) % geo.n]
    # Form a right-handed frame even for vertical thumb opposition.
    down = [0, 0, -1] if np.linalg.norm(opposition[:2]) > 1e-7 else [0, 1, 0]
    local = {2: [1, 0, 0], 3: [0, -1, 0], 4: [-1, 0, 0], 5: [-1, 0, 0]}[geo.n]
    base = basis(opposition, down) @ basis(np.array(local), [0, 0, 1]).T
    u = np.clip((np.array(SEED[geo.n]) - geo.lo) / geo.span, 0, 1)
    geo.place(np.eye(4), u, np.zeros(3))
    centroid = geo.tips()[0].mean(axis=0)
    for degrees in ROTATIONS:
        wrist = np.eye(4)
        rot = base @ Rotation.from_rotvec(degrees, degrees=True).as_matrix()
        wrist[:3, :3] = rot
        wrist[:3, 3] = anchors.mean(axis=0) - rot @ centroid
        yield wrist, u


def collision_depths(geo):
    """Separate non-pad interference from allowed object-pad contact."""
    depths = dict(table=0.0, self_collision=0.0, nonpad=0.0)
    for c in geo.d.contact:
        a, b = c.geom
        if c.dist >= 0 or (a not in geo.robot and b not in geo.robot):
            continue
        if a in geo.robot and b in geo.robot:
            name = "self_collision"
        elif a in geo.part_set or b in geo.part_set:
            if a in geo.pads or b in geo.pads:
                continue
            name = "nonpad"
        else:
            name = "table"
        depths[name] = max(depths[name], float(-c.dist))
    return depths


def limits(geo, joints):
    q = geo.d.qpos[geo.qadr]
    lo, hi = geo.m.jnt_range[joints].T
    excess = np.where(geo.m.jnt_limited[joints], np.maximum(lo - q, q - hi), 0)
    worst = max(0.0, float(excess.max()))
    specs = _equality_limits(geo.m)
    valid = True
    if specs:
        _, valid = _equality_residuals(
            geo.d, geo.d.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY,
            np.array([s["components"] for s in specs]), np.array([s["tolerance"] for s in specs]),
        )
    return worst, bool(valid)


def diagnose(geo, pads, obj, anchors, outward, joints, wrist, controls):
    """Apply the identical test to old plans and every newly optimized pose."""
    u = (controls - geo.lo) / geo.span
    if not np.isfinite(u).all() or np.min(u) < -1e-7 or np.max(u) > 1 + 1e-7:
        raise ValueError("Invalid control in closed hand pose")
    geo.place(wrist, u, np.zeros(3))
    points, normals = project(geo, pads, anchors)
    marker = np.linalg.norm(geo.tips()[0] - anchors, axis=1)
    distance = np.linalg.norm(points - anchors, axis=1)
    # A small gap somewhere else on a large pad is insufficient. Check the
    # object at the actual front-surface point nearest the assigned DOT too.
    local = np.array([obj.closest(p)[1] for p in points])
    angle = np.rad2deg(np.arccos(np.clip((-normals * outward).sum(axis=1), -1, 1)))
    gap = geo.distances()[0]
    depths = collision_depths(geo)
    joint, coupled = limits(geo, joints)
    reasons = {
        "target": distance.max() > TARGET,
        "normal": angle.max() > ANGLE,
        "local_gap": local.max() > GAP,
        "gap": gap.max() > GAP,
        "penetration": -gap.min() > GAP,
        "joint": joint > HINGE_TOLERANCE_RAD,
        "coupling": not coupled,
        **{k: v > INTERFERENCE for k, v in depths.items()},
    }
    failed = [k for k, v in reasons.items() if v]
    ratios = np.r_[distance / TARGET, angle / ANGLE, local / GAP, np.abs(gap) / GAP,
                   np.array(list(depths.values())) / INTERFERENCE, joint / HINGE_TOLERANCE_RAD]
    if not np.isfinite(ratios).all():
        raise ValueError("Nonfinite pose measurements")
    return dict(
        passed=not failed, failed=failed, score=float(ratios.max()),
        max_marker_mm=float(marker.max() * 1000), max_pad_mm=float(distance.max() * 1000),
        max_local_gap_mm=float(local.max() * 1000), max_abs_gap_mm=float(abs(gap).max() * 1000),
        max_angle_deg=float(angle.max()), max_joint_excess_deg=float(np.rad2deg(joint)),
        coupling_ok=coupled, **{k + "_mm": 1000 * v for k, v in depths.items()},
        marker_mm=(marker * 1000).tolist(), pad_mm=(distance * 1000).tolist(),
        angle_deg=angle.tolist(), local_gap_mm=(local * 1000).tolist(), gap_mm=(gap * 1000).tolist(),
        wrist=wrist.tolist(), controls=controls.tolist(), pad_point_world_m=points.tolist(),
    )


def fit_one(geo, pads, anchors, outward, start, steps):
    wrist0, u = start
    x0 = np.r_[np.zeros(6), u]
    bounds = (np.r_[np.full(6, -2.0), np.zeros_like(u)], np.r_[np.full(6, 2.0), np.ones_like(u)])
    regularizer = np.r_[np.full(6, 0.5), np.full(len(u), 1.0)]

    def place(x):
        wrist = wrist0.copy()
        wrist[:3, 3] += LENGTH * x[:3]
        wrist[:3, :3] = wrist0[:3, :3] @ Rotation.from_rotvec(x[3:6]).as_matrix()
        geo.place(wrist, x[6:], x[3:6])
        return wrist

    def residual(x, refine):
        place(x)
        tips, axes, dp, da = geo.tips()
        values = [((axes + outward) * 7).ravel(), (x - x0) * regularizer]
        jac = [da.reshape(-1, len(x)) * 7, np.diag(regularizer)]
        if refine:
            points, _ = project(geo, pads, anchors)
            diff = points - anchors
            distances = np.linalg.norm(diff, axis=1)
            dd = np.empty((geo.n, len(x)))
            for i, body in enumerate(geo.bodies):
                # The distance derivative at a closest point only needs that
                # material point's rigid velocity, also on a triangle edge.
                mj.mj_jac(geo.m, geo.d, geo.jp, None, points[i], body)
                dd[i] = (diff[i] @ geo.jp @ geo.mapping) / max(distances[i], 1e-12)
            gap, excess, dg, de = geo.distances()
            weight = np.where(gap < 0, 6000., 4000.)
            values += [distances * 1000, np.maximum(0, distances - TARGET) * 2000,
                       gap * weight, excess * 10000]
            jac += [dd * 1000, dd * (distances > TARGET)[:, None] * 2000,
                    dg * weight[:, None], de * 10000]
        else:
            values.append(((tips - anchors) * 1000).ravel())
            jac.append(dp.reshape(-1, len(x)) * 1000)
        return np.concatenate(values), np.vstack(jac)

    coarse = _minimize(lambda x: residual(x, False), x0, *bounds, 14)
    optimum = _minimize(lambda x: residual(x, True), coarse.x, *bounds, steps)
    return place(optimum.x), geo.lo + geo.span * optimum.x[6:], int(optimum.nfev)


def solve(model, demo, binding, targets, references, steps):
    geo = _Geometry(model, demo, binding)
    joints = check_joints(geo.hand.model, model, geo.hand.joint_names)
    anchors = demo.world(targets["point_object"])
    outward = targets["normal_object"] @ demo.rotation.T
    if (anchors.shape != (geo.n, 3) or outward.shape != anchors.shape or
            not np.isfinite(anchors).all() or not np.allclose(np.linalg.norm(outward, axis=1), 1, atol=1e-5)):
        raise ValueError("Invalid frozen contact targets")
    pads = front_surfaces(geo)
    seeds = list(starts(geo, anchors))
    obj = object_surface(geo)

    def assess(wrist, controls):
        return diagnose(geo, pads, obj, anchors, outward, joints, wrist, controls)

    baseline = {arm: assess(*pose) for arm, pose in references.items()}
    trials = []
    for index, seed in enumerate(seeds):
        wrist, controls, nfev = fit_one(geo, pads, anchors, outward, seed, steps)
        trials.append(dict(assess(wrist, controls), seed=index, nfev=nfev))
    best = min(trials, key=lambda t: (not t["passed"], t["score"], t["max_pad_mm"], t["seed"]))
    return dict(baseline=baseline, starts=trials, selected=best["seed"], fingers_order=list(binding.finger_names))
