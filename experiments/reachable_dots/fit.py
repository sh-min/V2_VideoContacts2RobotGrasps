"""Static IK with paired object and pad surface witnesses for each fixed DOT."""

import mujoco as mj
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from trimesh.triangles import closest_point

from experiments.contact_ik.solver import LENGTH, _Geometry, _minimize, _skew
from experiments.dot_reachability.models import check_joints
from experiments.dot_reachability.solver import (
    ANGLE,
    GAP,
    INTERFERENCE,
    TARGET,
    collision_depths,
    limits,
)
from experiments.dot_reachability.surface import front_surfaces, triangles
from video_grasps.stage06_robot_hand.measurements import HINGE_TOLERANCE_RAD, _pose


def _hulls(geo):
    """Build outward world-space halfspaces for the frozen compound object."""
    for g in geo.parts:
        tri = triangles(geo.m, g) @ geo.d.geom_xmat[g].reshape(3, 3).T + geo.d.geom_xpos[g]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        keep = np.linalg.norm(normal, axis=1) > 1e-16
        normal = normal[keep]
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        vertex = tri[keep, 0]
        normal[((vertex - tri.mean(axis=(0, 1))) * normal).sum(1) < 0] *= -1
        yield (tri.min(axis=(0, 1)), tri.max(axis=(0, 1)), normal, (normal * vertex).sum(1))


def _patch(hulls, anchor, outward):
    """Cast 17 parallel lines through a local disk and retain exposed object facets.

    Clipping each line against all the convex parts avoids matching an interior
    seam. A finger must have a witness within the assigned DOT's 3-D tolerance.
    """
    u = np.cross(outward, np.eye(3)[np.argmin(abs(outward))])
    u /= np.linalg.norm(u)
    v = np.cross(outward, u)
    theta = np.arange(8)[:, None] * np.pi / 4
    ring = np.cos(theta) * u + np.sin(theta) * v
    origins = anchor + TARGET * np.vstack([np.zeros(3), 0.4 * ring, 0.8 * ring])
    radius = np.sqrt(np.maximum(0, TARGET**2 - ((origins - anchor) ** 2).sum(1)))
    heights = np.full(len(origins), -np.inf)
    normals = np.tile(outward, (len(origins), 1))
    for lo, hi, axes, b in hulls:
        if np.any(lo > anchor + TARGET) or np.any(hi < anchor - TARGET):
            continue
        # For each plane, axes @ (origin + h * outward) <= b.
        denom = axes @ outward
        slack = b[:, None] - axes @ origins.T
        pos, neg = denom > 1e-10, denom < -1e-10
        upper = slack[pos] / denom[pos, None]
        face = upper.argmin(0)
        roof = upper[face, np.arange(len(origins))]
        floor = (slack[neg] / denom[neg, None]).max(0)
        valid = (slack[~(pos | neg)] >= -1e-10).all(0)
        valid &= (floor <= roof + 1e-10) & (floor <= radius) & (roof >= -radius)
        use = valid & (roof > heights)
        heights[use] = roof[use]
        normals[use] = axes[pos][face[use]]
    valid = abs(heights) <= radius
    points = origins + np.where(valid, heights, 0.0)[:, None] * outward
    return points, normals, valid


class _Pad:
    """Spatial index of candidate facets, including large or elongated triangles."""

    def __init__(self, surface):
        self.faces, self.normals = surface.faces, surface.normals
        faces, ids = self.faces, np.arange(len(self.faces))
        samples, owners = [], []
        # Only the search index is sampled. Final projection uses the original
        # triangles, so points in the middle of a large flat pad remain valid.
        while len(faces):
            lengths = np.linalg.norm(faces - np.roll(faces, -1, axis=1), axis=2)
            split = lengths.max(1) > 0.002
            samples.append(faces[~split].mean(1))
            owners.append(ids[~split])
            k = lengths[split].argmax(1)
            a, b, c = faces[split][np.arange(len(k))[:, None], (k[:, None] + np.arange(3)) % 3].transpose(
                1, 0, 2
            )
            mid = (a + b) / 2
            faces = np.concatenate([np.stack([a, mid, c], 1), np.stack([mid, b, c], 1)])
            ids = np.tile(ids[split], 2)
        self.tree = cKDTree(np.vstack(samples))
        self.owners = np.concatenate(owners)

    def nearby(self, queries):
        count = min(4, len(self.owners))
        _, ids = self.tree.query(queries, k=list(range(1, count + 1)))
        return self.owners[ids]


class Fitter:
    """Reuse the scene, calibrated native joints and patch cache across candidate sets."""

    def __init__(self, model, demo, binding):
        self.demo = demo
        self.geo = geo = _Geometry(model, demo, binding)
        self.joints = check_joints(geo.hand.model, model, geo.hand.joint_names)
        mj.mj_fwdPosition(model, geo.d)
        self.hulls = list(_hulls(geo))
        self.pads = [_Pad(s) for s in front_surfaces(geo)]
        self.cache = {}

    def _targets(self, points, normals):
        p, n = np.asarray(points, float), np.asarray(normals, float)
        if (
            p.shape != (self.geo.n, 3)
            or n.shape != p.shape
            or not np.isfinite(p).all()
            or not np.allclose(np.linalg.norm(n, axis=1), 1.0, rtol=0, atol=1e-5)
        ):
            raise ValueError("Expected one finite object-frame point and unit normal per digit")
        anchors = self.demo.world(p)
        axes = n @ self.demo.rotation.T
        axes /= np.linalg.norm(axes, axis=1)[:, None]
        patches = []
        for anchor, axis in zip(anchors, axes):
            key = (anchor.tobytes(), axis.tobytes())
            if key not in self.cache:
                self.cache[key] = _patch(self.hulls, anchor, axis)
            patches.append(self.cache[key])
        return anchors, axes, *(np.stack(v) for v in zip(*patches))

    def _witness(self, anchors, axes, sites, normals, valid):
        geo = self.geo
        rot = geo.d.xmat[geo.bodies].reshape(-1, 3, 3)
        origin = geo.d.xpos[geo.bodies]
        query = (sites - origin[:, None]) @ rot
        ids = [pad.nearby(q) for pad, q in zip(self.pads, query)]
        faces = np.stack([p.faces[i] for p, i in zip(self.pads, ids)])
        ns = np.stack([p.normals[i] for p, i in zip(self.pads, ids)])
        qs = np.broadcast_to(query[:, :, None], faces.shape[:-2] + (3,))
        foot = closest_point(faces.reshape(-1, 3, 3) * 1000, qs.reshape(-1, 3) * 1000) / 1000
        pad = np.einsum("nij,nstj->nsti", rot, foot.reshape(ns.shape)) + origin[:, None, None]
        normal = np.einsum("nij,nstj->nsti", rot, ns)
        gap = np.linalg.norm(pad - sites[:, :, None], axis=-1)
        distance = np.linalg.norm(pad - anchors[:, None, None], axis=-1)
        cos = np.minimum((-normal * axes[:, None, None]).sum(-1), (-normal * normals[:, :, None]).sum(-1))
        angle = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
        ratios = np.maximum.reduce([gap / GAP, distance / TARGET, angle / ANGLE])
        ratios[~valid] = np.inf
        site, facet = np.unravel_index(ratios.reshape(geo.n, -1).argmin(1), ratios.shape[1:])
        ix = np.arange(geo.n), site
        selected = (*ix, facet)
        return pad[selected], normal[selected], sites[ix], normals[ix], angle[selected], valid[ix]

    def _pose(self, wrist, controls):
        wrist, controls = _pose(wrist), np.asarray(controls, float)
        if controls.shape != self.geo.lo.shape or not np.isfinite(controls).all():
            raise ValueError("Invalid motor controls")
        u = (controls - self.geo.lo) / self.geo.span
        if u.min() < -1e-7 or u.max() > 1 + 1e-7:
            raise ValueError("Motor target outside native bounds")
        return wrist, np.clip(u, 0, 1)

    def _grade(self, anchors, witness, gap):
        pad, _, obj, _, angle, valid = witness
        distance = np.linalg.norm(pad - anchors, axis=1)
        local = np.linalg.norm(pad - obj, axis=1)
        depths = collision_depths(self.geo)
        joint, coupled = limits(self.geo, self.joints)
        # One normalized violation per constraint. Binary failures have no
        # geometric distance; place them above the search's physical scales.
        ratios = dict(
            surface_missing=100 * (not valid.all()),
            target=distance.max() / TARGET,
            normal=angle.max() / ANGLE,
            local_gap=local.max() / GAP,
            gap=gap.max() / GAP,
            penetration=-gap.min() / GAP,
            joint=joint / HINGE_TOLERANCE_RAD,
            coupling=100 * (not coupled),
            **{k: depth / INTERFERENCE for k, depth in depths.items()},
        )
        if not np.isfinite(list(ratios.values())).all():
            raise ValueError("Nonfinite reachable-DOT measurements")
        return ratios, distance, local, depths, joint, coupled

    def check(self, points, normals, wrist, controls):
        """Recompute paired witnesses and all constraints from one closed pose."""
        targets = self._targets(points, normals)
        wrist, u = self._pose(wrist, controls)
        geo = self.geo
        geo.place(wrist, u, np.zeros(3))
        witness = self._witness(*targets)
        pad, normal, obj, outward, angle, valid = witness
        gap = geo.distances()[0]
        ratios, distance, local, depths, joint, coupled = self._grade(targets[0], witness, gap)
        failed = [k for k, value in ratios.items() if value > 1.0]
        return dict(
            passed=not failed,
            failed=failed,
            score=float(max(ratios.values())),
            max_pad_mm=float(distance.max() * 1000),
            max_local_gap_mm=float(local.max() * 1000),
            max_abs_gap_mm=float(abs(gap).max() * 1000),
            max_angle_deg=float(angle.max()),
            max_joint_excess_deg=float(np.rad2deg(joint)),
            coupling_ok=coupled,
            **{k + "_mm": 1000 * v for k, v in depths.items()},
            surface_valid=valid.tolist(),
            pad_mm=(distance * 1000).tolist(),
            angle_deg=angle.tolist(),
            local_gap_mm=(local * 1000).tolist(),
            gap_mm=(gap * 1000).tolist(),
            wrist=wrist.tolist(),
            controls=(geo.lo + u * geo.span).tolist(),
            joint_names=list(geo.hand.joint_names),
            joint_positions=geo.d.qpos[geo.qadr].tolist(),
            pad_point_world_m=pad.tolist(),
            pad_normal_world=normal.tolist(),
            object_point_world_m=obj.tolist(),
            object_normal_world=outward.tolist(),
        )

    def center_seed(self, points, normals, start):
        """Bring a generic top-down posture near the object before local patch IK."""
        wrist0, u = self._pose(*start)
        anchors, axes, *_ = self._targets(points, normals)
        geo = self.geo
        x0 = np.r_[np.zeros(6), u]

        def place(x):
            wrist = wrist0.copy()
            wrist[:3, 3] += LENGTH * x[:3]
            wrist[:3, :3] = wrist0[:3, :3] @ Rotation.from_rotvec(x[3:6]).as_matrix()
            geo.place(wrist, x[6:], x[3:6])
            return wrist

        def residual(x):
            place(x)
            tips, directions, dp, da = geo.tips()
            values = np.r_[((tips - anchors) / TARGET).ravel(), (directions + axes).ravel(), 0.1 * (x - x0)]
            jac = np.vstack([dp.reshape(-1, len(x)) / TARGET, da.reshape(-1, len(x)), 0.1 * np.eye(len(x))])
            return values, jac

        bounds = (np.r_[np.full(6, -2.0), np.zeros_like(u)], np.r_[np.full(6, 2.0), np.ones_like(u)])
        x = _minimize(residual, x0, *bounds, 14).x
        return place(x), geo.lo + x[6:] * geo.span

    def fit(self, points, normals, start, steps):
        """Optimize one shared wrist and motor vector with the same witnesses used at the gate."""
        if steps < 1:
            raise ValueError("A positive IK budget is required")
        geo = self.geo
        wrist0, u = self._pose(*start)
        anchors, axes, *patch = self._targets(points, normals)
        x0 = np.r_[np.zeros(6), u]
        scales = np.r_[np.full(6, 0.1), np.full(len(u), 0.25)]
        bounds = (np.r_[np.full(6, -2.0), np.zeros_like(u)], np.r_[np.full(6, 2.0), np.ones_like(u)])
        best_score, best_x = np.inf, None

        def place(x):
            wrist = wrist0.copy()
            wrist[:3, 3] += LENGTH * x[:3]
            wrist[:3, :3] = wrist0[:3, :3] @ Rotation.from_rotvec(x[3:6]).as_matrix()
            geo.place(wrist, x[6:], x[3:6])
            return wrist

        def residual(x):
            nonlocal best_score, best_x
            place(x)
            witness = self._witness(anchors, axes, *patch)
            pad, normal, obj, outward, _, _ = witness
            gap, excess, dg, de = geo.distances()
            # A smaller sum of squares can still lose a single digit. Keep
            # the best worst-constraint pose among all evaluated iterates.
            score = max(self._grade(anchors, witness, gap)[0].values())
            if score < best_score:
                best_score, best_x = score, x.copy()
            # Hold the current surface correspondence fixed for this local
            # linearization. Each trial pose then recomputes the witnesses.
            dp = np.empty((geo.n, 3, len(x)))
            dn = np.empty_like(dp)
            for i, body in enumerate(geo.bodies):
                mj.mj_jac(geo.m, geo.d, geo.jp, geo.jr, pad[i], body)
                dp[i] = geo.jp @ geo.mapping
                dn[i] = -_skew(normal[i]) @ geo.jr @ geo.mapping
            values = np.concatenate(
                [
                    ((pad - obj) / GAP).ravel(),
                    ((pad - anchors) / TARGET).ravel(),
                    (normal + axes).ravel(),
                    (normal + outward).ravel(),
                    gap / GAP,
                    excess / INTERFERENCE,
                    (x - x0) * scales,
                ]
            )
            jp, jn = dp.reshape(-1, len(x)), dn.reshape(-1, len(x))
            jac = np.vstack([jp / GAP, jp / TARGET, jn, jn, dg / GAP, de / INTERFERENCE, np.diag(scales)])
            return values, jac

        solution = _minimize(residual, x0, *bounds, steps)
        wrist = place(best_x)
        result = self.check(points, normals, wrist, geo.lo + geo.span * best_x[6:])
        result["nfev"] = int(solution.nfev)
        return result
