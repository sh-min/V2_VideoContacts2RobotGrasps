"""Rank proposed contact sets against joint-limited, shared-wrist postures."""

from itertools import product

import mujoco as mj
import numpy as np
from scipy.spatial.distance import cdist

from experiments.dot_reachability.solver import ANGLE, TARGET
from video_grasps.stage03_surface_targets.fingerprint_attention import (
    contact_tokens,
    load_data,
)
from video_grasps.stage04_approach.surface_fit import pad_frames
from video_grasps.stage06_robot_hand.measurements import _pose

CHORD = 2 * np.sin(np.deg2rad(ANGLE) / 2)


def _jaw_limits(binding):
    """Bound the span and opposition of both *faces* over all coupled 2F controls."""
    hand = binding.hand
    m, (_, q) = hand.model, hand.lookup
    d = mj.MjData(m)
    # In each jaw two parallel hinges lie on the path from the base to its pad.
    # Between control knots, both joint angles are linearly interpolated.
    acceleration = np.zeros(len(q) - 1)
    angular_rate = np.zeros_like(acceleration)
    signs = np.array(list(product((-1, 1), (-1,), (-1, 1))))
    corners = []
    for finger, pad in zip(binding.finger_names, binding.body_ids):
        parts = [m.geom(f"{finger}_pad{i}").id for i in (1, 2)]
        if (
            not np.all(m.geom_bodyid[parts] == pad)
            or not np.all(m.geom_type[parts] == mj.mjtGeom.mjGEOM_BOX)
            or not np.allclose(m.geom_quat[parts], [1, 0, 0, 0])
        ):
            raise ValueError("Expected the two native Robotiq pad boxes")
        corners.append(np.vstack([m.geom_pos[g] + signs * m.geom_size[g] for g in parts]))
    if not np.allclose(binding.normals_body, [0, -1, 0]):
        raise ValueError("Unexpected 2F pad orientation")
    corners = np.stack(corners)
    spans, angles = [], []
    for j, joints in enumerate(q):
        d.qpos[:] = joints
        mj.mj_kinematics(m, d)
        rot = d.xmat[binding.body_ids].reshape(2, 3, 3)
        face = corners @ rot.transpose(0, 2, 1) + d.xpos[binding.body_ids, None, :]
        spans.append(cdist(*face).max())
        angles.append(np.arccos(np.clip(rot[0, :, 1] @ rot[1, :, 1], -1, 1)))
        if j == 0:
            for pad, points in zip(binding.body_ids, face):
                distal = m.body_parentid[pad]
                proximal = m.body_parentid[distal]
                a, b = m.body_jntadr[[proximal, distal]]
                if a < 0 or b < 0 or not np.allclose(d.xaxis[a], d.xaxis[b]):
                    raise ValueError("Unexpected 2F linkage")
                u, v = np.diff(q[:, m.jnt_qposadr[[a, b]]], axis=0).T
                arm = np.linalg.norm(d.xanchor[a] - d.xanchor[b])
                tip = np.linalg.norm(points - d.xanchor[b], axis=1).max()
                acceleration += arm * u**2 + tip * (u + v) ** 2
                angular_rate += np.abs(u + v)
    # Chord interpolation error is bounded by max |x''| / 8 per unit interval.
    # For normals use the rotation bound to the nearer knot (half an interval).
    return max(spans) + acceleration.max() / 8, min(angles) - angular_rate.max() / 2


def _features(points, normals):
    """One unit per position or normal at the geometric tolerance."""
    centered = points - points.mean(axis=1, keepdims=True)
    return np.concatenate([centered / TARGET, normals / CHORD], axis=1)


def _invariants(features):
    """Pairwise distances lower-bound rigid fit error, preserving finger order."""
    n = features.shape[1] // 2
    p, a = np.split(features, 2, axis=1)
    i, j = np.triu_indices(n, 1)
    # For residuals r, sum_i |r_i|² = sum_ij |r_i-r_j|² / n + n |mean(r)|²
    # (unordered pairs). Apply reverse triangle inequality to both terms.
    return np.column_stack(
        [
            np.linalg.norm(p[:, i] - p[:, j], axis=2),
            np.linalg.norm(a[:, i] - a[:, j], axis=2),
            np.linalg.norm(a.sum(axis=1), axis=1),
        ]
    ) / np.sqrt(n)


def _squared_error(local, goals):
    """Minimum sum of squared residuals over proper rotations only."""
    covariance = local.transpose(0, 2, 1) @ goals
    s = np.linalg.svd(covariance, compute_uv=False)
    s[np.linalg.det(covariance) < 0, -1] *= -1
    loss = np.sum(local**2 + goals**2, axis=(1, 2)) - 2 * s.sum(axis=1)
    return np.maximum(loss, 0)


def _basis(axis, approach):
    z = approach - (approach @ axis) * axis
    if np.linalg.norm(z) < 1e-8:
        return _basis(axis, np.eye(3)[np.argmin(abs(axis))])
    z /= np.linalg.norm(z)
    return np.column_stack((axis, np.cross(z, axis), z))


class Prior:
    """Build the native FK cache once per hand, then score batches without MuJoCo."""

    def __init__(self, binding, atlas_file):
        atlas = load_data(atlas_file)
        self.n = len(binding.finger_names)
        self.controls = np.asarray(atlas["atlas_controls"], dtype=float)
        hand = binding.hand
        lo, hi = hand.control_bounds.T
        if (
            str(atlas["hand"]) != hand.name
            or int(atlas["finger_count"]) != self.n
            or str(atlas["model_sha256"]) != hand.entry["source"]["model_sha256"]
            or not np.array_equal(atlas["finger_names"], binding.finger_names)
            or not np.array_equal(atlas["human_fingers"], hand.entry["human_fingers"])
            or self.controls.shape != (len(atlas["atlas_tokens"]), len(lo))
            or not np.isfinite(self.controls).all()
            or np.any(self.controls < lo)
            or np.any(self.controls > hi)
        ):
            raise ValueError("Atlas does not match native hand or control bounds")
        initial = hand.data.qpos.copy()
        try:
            frames = [pad_frames(binding, np.eye(4), controls) for controls in self.controls]
        finally:
            hand.set_qpos(initial)
        self.centers, axes = map(np.asarray, zip(*frames))
        if not np.allclose(contact_tokens(self.centers, -axes), atlas["atlas_tokens"], atol=1e-6):
            raise ValueError("Atlas contacts disagree with native FK")
        self.local = _features(self.centers, -axes)
        self.invariants = _invariants(self.local)
        if self.n == 2:
            self.max_span, self.min_angle = _jaw_limits(binding)

    def _validate(self, points, normals):
        p, a = np.asarray(points, dtype=float), np.asarray(normals, dtype=float)
        if p.ndim != 3 or p.shape[1:] != (self.n, 3) or p.shape != a.shape:
            raise ValueError("Expected ordered object points and unit normals")
        norms = np.linalg.norm(a, axis=2, keepdims=True)
        if not np.isfinite(p).all() or not np.allclose(norms, 1, rtol=0, atol=1e-5):
            raise ValueError("Expected finite object points and unit normals")
        return p, a / norms

    def evaluate(self, points, normals):
        """Return necessary feasibility, normalized RMS mismatch and best atlas index."""
        points, normals = self._validate(points, normals)
        possible = np.ones(len(points), dtype=bool)
        if self.n == 2:
            span = np.linalg.norm(points[:, 0] - points[:, 1], axis=1)
            separation = np.arccos(np.clip((normals[:, 0] * normals[:, 1]).sum(axis=1), -1, 1))
            possible &= span <= self.max_span + 2 * TARGET + 1e-9
            possible &= separation + 2 * np.deg2rad(ANGLE) >= self.min_angle - 1e-8
        goals = _features(points, normals)
        cost = np.empty(len(goals))
        index = np.empty(len(goals), dtype=int)
        for start in range(0, len(goals), 256):
            batch = goals[start : start + 256]
            lb = cdist(_invariants(batch), self.invariants, metric="sqeuclidean")
            # The best invariant match gives an upper bound on the optimum.
            # Skip an SVD only when even its lower bound cannot improve that fit.
            first = lb.argmin(axis=1)
            bound = _squared_error(self.local[first], batch)
            row, col = np.nonzero(lb <= bound[:, None] + 1e-9)
            loss = np.full_like(lb, np.inf)
            loss[np.arange(len(batch)), first] = bound
            other = col != first[row]
            row, col = row[other], col[other]
            loss[row, col] = _squared_error(self.local[col], batch[row])
            cut = slice(start, start + len(batch))
            index[cut] = loss.argmin(axis=1)
            cost[cut] = np.sqrt(loss.min(axis=1) / (2 * self.n))
        return possible, cost, index

    def seed(self, points, normals, index, pose):
        """Return a single wrist in world coordinates and its native control vector."""
        points, normals = self._validate(np.asarray(points)[None], np.asarray(normals)[None])
        world = _pose(pose)
        if not 0 <= index < len(self.local):
            raise ValueError("Invalid atlas posture")
        goals = _features(points, normals)[0]
        left, values, right = np.linalg.svd(self.local[index].T @ goals)
        if self.n == 2 and values[1] < 1e-8:
            # Parallel jaws leave roll unobservable. Aim the palm-to-tips axis
            # downwards in world coordinates while preserving the fitted axis.
            source = _basis(left[:, 0], np.array([0.0, 0.0, 1.0]))
            target = _basis(right[0], -world[2, :3])
            rotation = target @ source.T
        else:
            left[:, -1] *= np.sign(np.linalg.det(left @ right))
            rotation = (left @ right).T
        wrist = np.eye(4)
        wrist[:3, :3] = rotation
        wrist[:3, 3] = points[0].mean(axis=0) - rotation @ self.centers[index].mean(axis=0)
        return world @ wrist, self.controls[index].copy()
