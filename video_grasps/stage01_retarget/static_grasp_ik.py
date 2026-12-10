"""Search static native DexEE poses against three object-local pad targets."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from xml.etree import ElementTree

import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from ..stage05_lift.tabletop import _native_xml, _numbers
from .audit import _rigid
from .pad_contact import PAD_WEIGHT, ContactRegion, PadContactFit, _region_loss
from .self_collision import FingerSelfCollision


DISTANCE_CAP_M = .020
CONSTRAINT_TOLERANCE = 1e-5  # The distance inequalities are expressed in millimetres.


@dataclass(frozen=True)
class StaticIKSettings:
    max_starts: int = 5
    max_iterations: int = 75
    max_translation_m: float = .075
    max_rotation_deg: float = 45.
    finger_clearance_m: float = .001
    object_penetration_m: float = .001
    table_clearance_m: float = 0.


@dataclass(frozen=True)
class StaticIKResult:
    wrist: np.ndarray
    controls: np.ndarray
    qpos: np.ndarray
    report: dict


def make_patch_targets(points_object, normals_object):
    """Represent a single surface point and its outward normal for each native pad."""
    points = np.asarray(points_object, dtype=float)
    normals = np.asarray(normals_object, dtype=float)
    if points.shape != (3, 3) or normals.shape != points.shape:
        raise ValueError('Expected three ordered object-local points and normals')
    return tuple(ContactRegion(p[None], n[None]) for p, n in zip(points, normals))


def _unit_ball(x):
    return x / max(1., np.linalg.norm(x))


class _SceneClearance:
    """Native collision geoms and exterior hulls against a fixed object hull and plane."""

    def __init__(self, hand, surface, object_pose, table_plane):
        xml = _native_xml(hand.entry)
        world = xml.find('worldbody')
        bodies = list(world.findall('body'))
        wrapper = ElementTree.SubElement(world, 'body', name='static_ik_wrist')
        ElementTree.SubElement(wrapper, 'freejoint', name='static_ik_wrist_free')
        ElementTree.SubElement(wrapper, 'inertial', pos='0 0 0', mass='.01', diaginertia='.00001 .00001 .00001')
        for body in bodies:
            world.remove(body)
            wrapper.append(body)

        hull = surface.mesh.convex_hull
        asset = xml.find('asset')
        ElementTree.SubElement(asset, 'mesh', name='static_ik_object_hull',
                               vertex=_numbers(hull.vertices), face=_numbers(hull.faces))
        object_quat = Rotation.from_matrix(object_pose[:3, :3]).as_quat(scalar_first=True)
        ElementTree.SubElement(world, 'geom', name='static_ik_object', type='mesh', mesh='static_ik_object_hull',
                               pos=_numbers(object_pose[:3, 3]), quat=_numbers(object_quat))
        if table_plane is not None:
            normal, offset = table_plane[:3], table_plane[3]
            rotation, _ = Rotation.align_vectors(normal[None], [[0., 0., 1.]])
            ElementTree.SubElement(world, 'geom', name='static_ik_table', type='plane', size='1 1 .05',
                                   pos=_numbers(-offset * normal), quat=_numbers(rotation.as_quat(scalar_first=True)))

        self.model = mujoco.MjModel.from_xml_string(ElementTree.tostring(xml, encoding='unicode'))
        self.data = mujoco.MjData(self.model)
        self.wrist_address = int(self.model.jnt_qposadr[self.model.joint('static_ik_wrist_free').id])
        self.joint_addresses = [int(self.model.jnt_qposadr[self.model.joint(name).id]) for name in hand.joint_names]
        native = np.flatnonzero((hand.model.geom_contype != 0) | (hand.model.geom_conaffinity != 0))
        self.geom_ids = np.array([self.model.geom(hand.model.geom(int(i)).name).id
                                  for i in sorted(set(native).union(hand.geom_ids))])
        self.radii = self.model.geom_rbound[self.geom_ids]
        self.object_id = self.model.geom('static_ik_object').id
        self.table_id = self.model.geom('static_ik_table').id if table_plane is not None else None
        self.table_plane = table_plane

    def _minimum_geometry_distance(self, ids, other):
        return min((mujoco.mj_geomDistance(self.model, self.data, int(i), other, DISTANCE_CAP_M, None)
                    for i in ids), default=DISTANCE_CAP_M)

    def distances(self, wrist, qpos):
        a = self.wrist_address
        self.data.qpos[a:a + 3] = wrist[:3, 3]
        self.data.qpos[a + 3:a + 7] = Rotation.from_matrix(wrist[:3, :3]).as_quat(scalar_first=True)
        self.data.qpos[self.joint_addresses] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        positions = self.data.geom_xpos[self.geom_ids]
        object_center = self.data.geom_xpos[self.object_id]
        object_r = self.model.geom_rbound[self.object_id]
        # A bounding sphere only culls geoms whose distance is already above the query cap.
        possible = np.linalg.norm(positions - object_center, axis=1) - self.radii - object_r < DISTANCE_CAP_M
        object_gap = self._minimum_geometry_distance(self.geom_ids[possible], self.object_id)
        if self.table_id is None:
            return object_gap, None
        possible = positions @ self.table_plane[:3] + self.table_plane[3] - self.radii < DISTANCE_CAP_M
        table_gap = self._minimum_geometry_distance(self.geom_ids[possible], self.table_id)
        return object_gap, table_gap


class StaticGraspIK:
    """One static MuJoCo reachability search using a shared wrist and native actuators."""

    def __init__(self, hand, geometry, object_pose, *, table_plane=None, settings=StaticIKSettings()):
        if hand.name != 'shadow_dexee' or hand.model.nu != 12 or hand.model.nq != 12:
            raise ValueError('Static grasp IK expects the pinned twelve-actuator DexEE hand')
        self.hand = hand
        self.settings = settings
        numeric = (settings.max_translation_m, settings.max_rotation_deg, settings.finger_clearance_m,
                   settings.object_penetration_m, settings.table_clearance_m)
        if (not np.isfinite(numeric).all() or min(numeric) < 0. or settings.max_rotation_deg >= 180.
                or settings.table_clearance_m >= DISTANCE_CAP_M
                or not isinstance(settings.max_starts, int) or settings.max_starts < 1
                or not isinstance(settings.max_iterations, int) or settings.max_iterations < 1):
            raise ValueError('Invalid static IK limits or search budget')

        self.object_pose = np.asarray(object_pose, dtype=float).copy()
        if self.object_pose.shape != (4, 4):
            raise ValueError('Expected one fixed object pose')
        _rigid(self.object_pose, 'object_pose')
        self.object_inverse = np.linalg.inv(self.object_pose)
        if table_plane is not None:
            table_plane = np.asarray(table_plane, dtype=float)
            if (table_plane.shape != (4,) or not np.isfinite(table_plane).all()
                    or not np.isclose(np.linalg.norm(table_plane[:3]), 1., atol=1e-6)):
                raise ValueError('Expected a unit upward table plane [nx, ny, nz, offset]')

        # The renderer includes transparent debugging shapes. Use the opaque authored meshes.
        hand.geom_ids = [gid for gid in hand.geom_ids if hand.model.geom_group[gid] == 0]
        self.pad_fit = PadContactFit(hand, geometry)
        if self.pad_fit.surface is None:
            raise ValueError('Static grasp IK requires the measured triangular object mesh')
        self.scene = _SceneClearance(hand, self.pad_fit.surface, self.object_pose, table_plane)
        self.finger_clearance = FingerSelfCollision(hand, clearance_m=max(.002, settings.finger_clearance_m + .001))

    def _pads_from_current_pose(self, wrist):
        transform = self.object_inverse @ wrist
        binding = self.pad_fit.binding
        rotations = transform[:3, :3] @ self.hand.data.xmat[binding.body_ids].reshape(3, 3, 3)
        origins = self.hand.data.xpos[binding.body_ids] @ transform[:3, :3].T + transform[:3, 3]
        points = [patch @ rotation.T + origin
                  for patch, rotation, origin in zip(self.pad_fit.patches, rotations, origins)]
        axes = np.einsum('nij,nj->ni', rotations, binding.normals_body)
        return points, axes

    def pad_patches(self, wrist, qpos):
        """Return native distal patch samples and facing axes in the object frame."""
        self.hand.set_qpos(qpos)
        return self._pads_from_current_pose(wrist)

    def solve(self, regions, seed_wrist, seed_controls, *, initializations=()):
        """Find a collision-checked pose close to all assigned regions under a fixed budget."""
        if isinstance(regions, dict):
            if set(regions) != {0, 1, 2}:
                raise ValueError('Expected a target for each native DexEE finger')
            regions = [regions[i] for i in range(3)]
        if len(regions) != 3:
            raise ValueError('Expected one ordered region per native DexEE pad')
        for region in regions:
            p, n = np.asarray(region.points), np.asarray(region.normals)
            if (p.ndim != 2 or p.shape[1:] != (3,) or not len(p) or n.shape != p.shape
                    or not np.isfinite(p).all() or not np.isfinite(n).all()
                    or np.any((abs(np.linalg.norm(n, axis=1) - 1.) > 1e-5) & (n != 0).any(axis=1))):
                raise ValueError('Pad targets need finite points and unit or unavailable outward normals')

        hand, settings = self.hand, self.settings
        seed_wrist = np.asarray(seed_wrist, dtype=float)
        if seed_wrist.shape != (4, 4):
            raise ValueError('Expected a single reference wrist pose')
        _rigid(seed_wrist, 'reference wrist')
        seed_controls = self._checked_controls(seed_controls)
        n_controls = hand.model.nu
        offset = n_controls + 3
        linear_scale = settings.max_translation_m
        angle_scale = np.deg2rad(settings.max_rotation_deg)
        seed_rotation = seed_wrist[:3, :3]

        def pose(x):
            controls = hand.centre + hand.half * x[:n_controls]
            qpos = hand.controls_to_qpos(controls)
            wrist = seed_wrist.copy()
            wrist[:3, 3] += linear_scale * x[n_controls:offset]
            wrist[:3, :3] = seed_rotation @ Rotation.from_rotvec(angle_scale * x[offset:offset + 3]).as_matrix()
            return wrist, controls, qpos

        @lru_cache(maxsize=64)
        def evaluate(x):
            x = np.asarray(x)
            wrist, controls, qpos = pose(x)
            hand.set_qpos(qpos)
            patches, axes = self._pads_from_current_pose(wrist)
            errors = np.array([np.sqrt(_region_loss(patch, axis, region, surface_side=True) / PAD_WEIGHT + 1e-10)
                               for patch, axis, region in zip(patches, axes, regions)])
            finger_gaps = self.finger_clearance.distances()
            object_gap, table_gap = self.scene.distances(wrist, qpos)
            margins = [*list(1e3 * (finger_gaps - settings.finger_clearance_m)),
                       1e3 * (object_gap + settings.object_penetration_m)]
            if table_gap is not None:
                margins.append(1e3 * (table_gap - settings.table_clearance_m))
            margins.extend([1. - np.linalg.norm(x[n_controls:offset]) ** 2,
                            1. - np.linalg.norm(x[offset:offset + 3]) ** 2])
            return dict(wrist=wrist, controls=controls, qpos=qpos, errors=errors, margins=np.array(margins),
                        finger_gaps=finger_gaps, object_gap=object_gap, table_gap=table_gap, patches=patches, axes=axes)

        def at_pose(x):
            return evaluate(tuple(x[:-1]))

        def prior(x):
            delta = x[:n_controls] - seed_normalized
            return .025 * np.mean(delta ** 2) + .02 * np.sum(x[n_controls:-1] ** 2)

        def objective(x):
            return float(x[-1] + .08 * np.mean(at_pose(x)['errors']) + prior(x))

        def constraints(x):
            item = at_pose(x)
            return np.r_[item['margins'], x[-1] - item['errors']]

        seed_normalized = (seed_controls - hand.centre) / hand.half
        starts = [np.r_[seed_normalized, np.zeros(6)]]
        for wrist, controls in initializations:
            wrist = np.asarray(wrist, dtype=float)
            if wrist.shape != (4, 4):
                raise ValueError('Expected a single wrist pose per initialization')
            _rigid(wrist, 'initial wrist')
            controls = self._checked_controls(controls)
            delta = (wrist[:3, 3] - seed_wrist[:3, 3]) / max(linear_scale, 1e-9)
            rotation = Rotation.from_matrix(seed_rotation.T @ wrist[:3, :3]).as_rotvec() / max(angle_scale, 1e-9)
            starts.append(np.r_[(controls - hand.centre) / hand.half, _unit_ball(delta), _unit_ball(rotation)])

        neutral = (np.asarray(hand.entry['neutral_ctrl'], dtype=float) - hand.centre) / hand.half
        starts.append(np.r_[neutral, np.zeros(6)])
        if self.scene.table_plane is not None and linear_scale > 0.:
            # Recover a useful start even when the video posture begins inside the table or object.
            lift = min(.40, .025 / linear_scale) * self.scene.table_plane[:3]
            starts.append(np.r_[neutral, lift, np.zeros(3)])
        for rotation in ([0., 0., -.5], [0., 0., .5], [.35, -.35, 0.], [-.35, .35, 0.]):
            starts.append(np.r_[seed_normalized, np.zeros(3), rotation])
        _, unique_starts = np.unique(np.clip(starts, -1., 1.).round(10), axis=0, return_index=True)
        # Keep the original order after removing duplicated seeds.
        indices = sorted(unique_starts)[:settings.max_starts]

        best, rank, statuses = None, None, []

        def retain(x):
            nonlocal best, rank
            if not np.isfinite(x).all() or np.any(np.abs(x[:-1]) > 1. + 1e-6):
                return
            item = at_pose(x)
            violation = max(0., -float(item['margins'].min()) - CONSTRAINT_TOLERANCE)
            # Compare feasible poses by the worst pad error, then the weaker tie-breakers.
            key = (violation > 0., violation,
                   float(item['errors'].max() + .08 * item['errors'].mean() + prior(x)))
            if rank is None or key < rank:
                best, rank = item, key

        for i in indices:
            start = np.clip(starts[i], -1., 1.)
            x0 = np.r_[start, evaluate(tuple(start))['errors'].max()]
            retain(x0)
            result = minimize(objective, x0, method='SLSQP', bounds=[(-1., 1.)] * len(start) + [(0., None)],
                              constraints=[{'type': 'ineq', 'fun': constraints}], callback=retain,
                              options={'maxiter': settings.max_iterations, 'ftol': 1e-6, 'eps': 1e-5})
            retain(result.x)
            statuses.append(dict(success=bool(result.success), iterations=int(result.nit), message=str(result.message)))

        report = self._report(best, regions, statuses)
        return StaticIKResult(best['wrist'], best['controls'], best['qpos'], report)

    def _checked_controls(self, controls):
        x = np.asarray(controls, dtype=float)
        lo, hi = self.hand.control_bounds.T
        if x.shape != lo.shape or not np.isfinite(x).all() or np.any(x < lo - 1e-6) or np.any(x > hi + 1e-6):
            raise ValueError('Expected an initialization within the native actuator bounds')
        return np.clip(x, lo, hi)

    def _report(self, best, regions, statuses):
        distances, angles = [], []
        for patch, axis, region in zip(best['patches'], best['axes'], regions):
            gaps = cdist(patch, region.points)
            _, target = np.unravel_index(gaps.argmin(), gaps.shape)
            distances.append(float(1e3 * gaps.min()))
            normal = region.normals[target]
            angles.append(float(np.rad2deg(np.arccos(np.clip(-normal @ axis, -1., 1.))))
                          if np.any(normal) else None)
        lo, hi = self.hand.control_bounds.T
        feasible = bool(np.min(best['margins']) >= -CONSTRAINT_TOLERANCE)
        return dict(settings=asdict(self.settings), collision_feasible=feasible,
                    solver_success=any(row['success'] for row in statuses), starts=statuses,
                    worst_pad_error_mm=max(distances), nearest_pad_anchor_mm=distances,
                    pad_normal_error_deg=angles, worst_pad_alignment_residual=float(best['errors'].max()),
                    cross_finger_gaps_mm=dict(zip(self.finger_clearance.pair_names, (1e3 * best['finger_gaps']).tolist())),
                    min_cross_finger_gap_mm=float(1e3 * best['finger_gaps'].min()),
                    min_hand_object_distance_mm=float(1e3 * best['object_gap']),
                    min_hand_table_distance_mm=None if best['table_gap'] is None else float(1e3 * best['table_gap']),
                    environment_distance_cap_mm=1e3 * DISTANCE_CAP_M,
                    min_native_actuator_limit_margin_rad=float(np.min(np.minimum(best['controls'] - lo, hi - best['controls']))))
