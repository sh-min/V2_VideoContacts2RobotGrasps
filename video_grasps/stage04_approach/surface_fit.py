"""Fit a shared wrist and bounded finger controls to contacts on the measured surface."""
from dataclasses import dataclass
from itertools import combinations
from copy import copy

import mujoco
import numpy as np
import trimesh
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from ..stage01_retarget.haco_targets import _outward_normals
from ..stage02_fingertips.pads import _geom_rotation
from ..stage03_surface_targets.surface import ObjectSurface
from ..stage05_lift import LiftCriteria
from ..stage06_robot_hand.measurements import _pose, native_contact_layout
from ..stage06_robot_hand.dot_recording import PAD_NORMAL_MIN_DOT, PAD_RADIUS_M, set_free


NORMAL_LEVER_M = .01
CAP = .008
CLEARANCE = .001
REQUIRED_GAPS = np.array([CLEARANCE, CLEARANCE, .0001])
TARGET_TOL = LiftCriteria().contact_tolerance_m
CATEGORY = ("forbidden_object", "table", "self")


@dataclass
class GeometryReading:
    centers: np.ndarray
    axes: np.ndarray
    gaps: np.ndarray
    pad_gaps: np.ndarray
    pad_legal: np.ndarray
    worst_pairs: list
    pad_hand_points: np.ndarray
    pad_object_points: np.ndarray
    pad_directions: np.ndarray


class ContactGeometry:
    """Use the native collision meshes and retained MuJoCo collision pairs in the tabletop frame."""
    def __init__(self, model, binding, object_pose, points_object, normals_object):
        self.model, self.binding = model, binding
        # In MuJoCo 3.3.7 a degenerate native GJK query can return zero and mutually
        # inconsistent witnesses for separated convex meshes. Query the alternate
        # narrow phase on the same geometry in that case, leaving simulation options intact.
        self.alternate_ccd = copy(model)
        self.alternate_ccd.opt.disableflags ^= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
        _, _, self.object_geom, self.table, native, self.pad_slots = native_contact_layout(model, binding)
        self.finger_count = len(binding.finger_names)
        points, normals = (np.asarray(value, dtype=float) for value in (points_object, normals_object))
        if (points.shape != (self.finger_count, 3) or normals.shape != points.shape or not np.isfinite(points).all()
                or not np.allclose(np.linalg.norm(normals, axis=1), 1., atol=1e-5)):
            raise ValueError("Supply one measured object-local point and unit outward normal per finger")
        pose = _pose(object_pose)
        self.anchors = points @ pose[:3, :3].T + pose[:3, 3]
        self.normals = normals @ pose[:3, :3].T
        self.data = mujoco.MjData(model)
        set_free(model, self.data, "object_free", pose)
        self.qadr = [int(model.joint(j).qposadr[0]) for j in binding.hand.joint_names]
        self.bodies = [model.body(b).id for b in binding.body_names]
        ct, ca = model.geom_contype, model.geom_conaffinity
        explicit = {tuple(sorted((int(a), int(b)))) for a, b in zip(model.pair_geom1, model.pair_geom2)}
        named_pairs = {g for pair in explicit for g in pair}
        hands = sorted(g for g in native if ct[g] or ca[g] or g in named_pairs)
        excluded = set(model.exclude_signature.tolist())

        def active_pair(a, b):
            if tuple(sorted((a, b))) in explicit:
                return True
            ba, bb = sorted((int(model.geom_bodyid[a]), int(model.geom_bodyid[b])))
            wa, wb = model.body_weldid[[ba, bb]]
            return (wa != wb and wb != model.body_weldid[model.body_parentid[wa]]
                    and wa != model.body_weldid[model.body_parentid[wb]]
                    and ((ba << 16) + bb) not in excluded and bool((ct[a] & ca[b]) | (ct[b] & ca[a])))

        pairs = [(g, self.object_geom, 0) for g in hands] + [(g, self.table, 1) for g in hands]
        pairs.extend((a, b, 2) for a, b in combinations(hands, 2) if active_pair(a, b))
        self.a, self.b, self.category = np.array(pairs, dtype=int).T
        self.table_rows = self.category == 1
        self.sphere_radii = model.geom_rbound[self.a] + model.geom_rbound[self.b]
        self.pair_names = [f"{model.geom(a).name} / {model.geom(b).name}" for a, b, _ in pairs]

    def _legal(self, slot, point, other_point, direction, origins, rotations, axes, *, check_targets):
        local_ray = rotations[slot].T @ (point - origins[slot]) - self.binding.interiors_body[slot]
        return (np.linalg.norm(point - (origins[slot] + rotations[slot] @ self.binding.points_body[slot])) <= PAD_RADIUS_M
                and local_ray @ self.binding.normals_body[slot] >= .5 * np.linalg.norm(local_ray)
                and direction @ axes[slot] >= PAD_NORMAL_MIN_DOT
                and (not check_targets or (np.linalg.norm(other_point - self.anchors[slot]) <= TARGET_TOL
                                           and -direction @ self.normals[slot] >= PAD_NORMAL_MIN_DOT)))

    def measure(self, wrist, controls, *, allow_pad_contact, check_targets=True):
        model, data = self.model, self.data
        set_free(model, data, "robot_free", wrist)
        data.qpos[self.qadr] = self.binding.hand.controls_to_qpos(controls)
        mujoco.mj_kinematics(model, data)
        origins = data.xpos[self.bodies]
        rotations = data.xmat[self.bodies].reshape(-1, 3, 3)
        centers = origins + np.einsum("nij,nj->ni", rotations, self.binding.points_body)
        axes = np.einsum("nij,nj->ni", rotations, self.binding.normals_body)
        gaps, pad_gaps = np.full(3, CAP), np.full(self.finger_count, CAP)
        pad_legal, names = np.zeros(self.finger_count, dtype=bool), [None] * 3
        hand_points, object_points, directions = (np.full((self.finger_count, 3), np.nan) for _ in range(3))
        delta = data.geom_xpos[self.a] - data.geom_xpos[self.b]
        lower = np.linalg.norm(delta, axis=1) - self.sphere_radii
        lower[self.table_rows] = (delta[self.table_rows] @ data.geom_xmat[self.table].reshape(3, 3)[:, 2]
                                  - model.geom_rbound[self.a[self.table_rows]])
        segment = np.empty(6)
        manifold = None
        for k in np.flatnonzero(lower < CAP):
            a, b, category = self.a[k], self.b[k], self.category[k]
            # MuJoCo dispatches mixed geom types in ascending type order. Normalize
            # the witnesses explicitly so the first point always lies on our hand geom.
            swap = model.geom_type[a] > model.geom_type[b]
            i, j = (b, a) if swap else (a, b)
            distance = mujoco.mj_geomDistance(model, data, i, j, CAP, segment)
            if abs(distance) < 1e-10 or (distance < CAP and
                    abs(abs(distance) - np.linalg.norm(segment[:3] - segment[3:])) > 1e-5):
                distance = mujoco.mj_geomDistance(self.alternate_ccd, data, i, j, CAP, segment)
            if distance >= CAP:
                continue
            slot = self.pad_slots.get(a) if category == 0 else None
            if slot is not None:
                point, other = (segment[3:], segment[:3]) if swap else (segment[:3], segment[3:])
                normal = other - point if distance >= 0 else point - other
                norm = np.linalg.norm(normal)
                legal = False
                if norm > 1e-11:
                    normal = normal / norm
                    legal = self._legal(slot, point, other, normal, origins, rotations, axes, check_targets=check_targets)
                if distance <= 1e-9:
                    # Check every actual patch contact when the narrow phase detects
                    # intersection. A second edge/back contact invalidates that pad.
                    if manifold is None:
                        mujoco.mj_fwdPosition(model, data)
                        manifold = data.contact[:data.ncon]
                    matches = [(c, c.frame[:3] if c.geom1 == a else -c.frame[:3])
                               for c in manifold if {a, b} == {c.geom1, c.geom2}]
                    if matches:
                        if norm <= 1e-11:
                            normal = matches[0][1]
                            legal = True
                        legal &= all(self._legal(slot, c.pos, c.pos, n, origins, rotations, axes, check_targets=check_targets)
                                     for c, n in matches)
                if distance < pad_gaps[slot]:
                    pad_gaps[slot], pad_legal[slot] = distance, legal
                    hand_points[slot], object_points[slot] = point, other
                    directions[slot] = normal if np.linalg.norm(normal) > 1e-11 else np.nan
                if allow_pad_contact and legal:
                    continue
            if distance < gaps[category]:
                gaps[category] = distance
                names[category] = self.pair_names[k]
        return GeometryReading(centers, axes, gaps, pad_gaps, pad_legal, names,
                               hand_points, object_points, directions)


class _Coordinates:
    """One shared wrist frame and the hand's native coupled control coordinates."""
    def __init__(self, hand, grasp_wrist, scale):
        self.hand, self.base, self.scale = hand, _pose(grasp_wrist), scale
        self.lo, hi = hand.control_bounds.T
        self.span = hi - self.lo

    def pack(self, wrist, controls):
        wrist = _pose(wrist)
        u = (np.asarray(controls, dtype=float) - self.lo) / self.span
        if (u.shape != self.lo.shape or not np.isfinite(u).all()
                or np.any(u < -1e-8) or np.any(u > 1. + 1e-8)):
            raise ValueError("Approach endpoint lies outside the native actuator limits")
        rotation = Rotation.from_matrix(wrist[:3, :3] @ self.base[:3, :3].T)
        return np.r_[(wrist[:3, 3] - self.base[:3, 3]) / self.scale, rotation.as_rotvec(), np.clip(u, 0., 1.)]

    def unpack(self, state):
        wrist = self.base.copy()
        wrist[:3, 3] += self.scale * state[:3]
        wrist[:3, :3] = Rotation.from_rotvec(state[3:6]).as_matrix() @ self.base[:3, :3]
        return wrist, self.lo + self.span * state[6:]


def _finite_jacobian(function, x, high):
    """Take a small actuator/SE(3) perturbation above the mesh solver's numerical noise."""
    value = function(x)
    derivative = np.empty((len(value), len(x)))
    for j in range(len(x)):
        step = .0001 if x[j] + .0001 <= high[j] else -.0001
        offset = x.copy()
        offset[j] += step
        derivative[:, j] = (function(offset) - value) / step
    return derivative


class CollisionSurface:
    """The convex hull used by MuJoCo for collision, in the registered object's local frame."""

    def __init__(self, model):
        geom = model.geom("object_collision").id
        mesh = model.geom_dataid[geom]
        if mesh < 0 or model.geom_bodyid[geom] != model.body("object").id:
            raise ValueError("Expected the native object-local collision mesh")
        first = model.mesh_vertadr[mesh]
        xyz = model.mesh_vert[first:first + model.mesh_vertnum[mesh]].astype(float)
        xyz = xyz @ _geom_rotation(model, geom).T + model.geom_pos[geom]
        hull = ConvexHull(xyz)
        self.mesh = trimesh.Trimesh(vertices=xyz, faces=hull.simplices, process=False)
        self.normals = hull.equations[:, :3]
        self.proximity = trimesh.proximity.ProximityQuery(self.mesh)

    def project(self, points, faces=None):
        if faces is None:
            sites, _, faces = self.proximity.on_surface(points)
        else:
            sites = trimesh.triangles.closest_point(self.mesh.triangles[faces], points)
        return sites, self.normals[faces], faces


def pad_frames(binding, wrist, controls):
    hand = binding.hand
    hand.set_qpos(hand.controls_to_qpos(controls))
    bodies = binding.body_ids
    rotations = hand.data.xmat[bodies].reshape(-1, 3, 3)
    centers = hand.data.xpos[bodies] + np.einsum("nij,nj->ni", rotations, binding.points_body)
    normals = np.einsum("nij,nj->ni", rotations, binding.normals_body)
    return centers @ wrist[:3, :3].T + wrist[:3, 3], normals @ wrist[:3, :3].T


def pad_centers(binding, wrist, controls):
    return pad_frames(binding, wrist, controls)[0]


def align_atlas(centers, outward, points, normals):
    """One proper rigid wrist transform shared by all tips in a sampled posture."""
    local_center = centers.mean(axis=1)
    world_center = points.mean(axis=0)
    local = np.concatenate((centers - local_center[:, None], NORMAL_LEVER_M * outward), axis=1)
    world = np.vstack((points - world_center, NORMAL_LEVER_M * normals))
    left, _, right = np.linalg.svd(np.swapaxes(local, 1, 2) @ world)
    left[:, :, -1] *= np.linalg.det(left @ right)[:, None]
    rotation = np.swapaxes(left @ right, 1, 2)
    errors = local @ np.swapaxes(rotation, 1, 2) - world
    costs = np.sqrt(np.mean(np.sum(errors**2, axis=2), axis=1))
    poses = np.repeat(np.eye(4)[None], len(centers), axis=0)
    poses[:, :3, :3] = rotation
    poses[:, :3, 3] = world_center - np.einsum("nij,nj->ni", rotation, local_center)
    return costs, poses


def clean_start(geometry, wrist, controls):
    """Raise one seed to a checked clear pose so the optimizer can retain safe iterates."""
    reading = geometry.measure(wrist, controls, allow_pad_contact=False)
    if reading.gaps[2] < REQUIRED_GAPS[2]:
        return wrist
    lift = max(0., REQUIRED_GAPS[1] - reading.gaps[1] + .001)
    for additional_height in np.arange(0., .205, .005):
        raised = wrist.copy()
        raised[2, 3] += lift + additional_height
        reading = geometry.measure(raised, controls, allow_pad_contact=False)
        if np.all(reading.gaps >= REQUIRED_GAPS):
            return raised
    return wrist


CONTACT_GAP_M = .0015
SIGNED_DISTANCE_NOISE_M = .00001
MESH_REGISTRATION_M = .002
TARGET_PAD_GAP_M = .0007


def scene_geometry(grasp):
    return ContactGeometry(grasp.model, grasp.binding, grasp.object_pose, grasp.points, grasp.normals)


def seed_postures(grasp, geometry, atlas, recorded_seed, starts):
    controls, centers, outward = atlas
    anchors = geometry.anchors.copy()
    costs, fitted_wrists = align_atlas(centers, outward, anchors, geometry.normals)
    ordered = np.argsort(costs, kind='stable')
    r = grasp.object_pose[:3, :3]
    center = grasp.vertices.mean(axis=0) @ r.T + grasp.object_pose[:3, 3]
    hand = grasp.binding.hand
    neutral = np.clip(np.asarray(hand.entry['neutral_ctrl']), *hand.control_bounds.T)
    thumb = list(hand.entry['human_fingers']).index(0)
    others = np.arange(len(grasp.points)) != thumb
    neutral_centers, neutral_axes = pad_frames(grasp.binding, np.eye(4), neutral)
    local_down = neutral_axes[others].mean(axis=0)
    if np.linalg.norm(local_down) < 1e-9:
        local_down = neutral_axes[np.flatnonzero(others)[0]].copy()
    local_down /= np.linalg.norm(local_down)

    def basis(forward, down):
        forward = forward - (forward @ down) * down
        if np.linalg.norm(forward) < 1e-9:
            axis = np.eye(3)[np.argmin(np.abs(down))]
            forward = axis - (axis @ down) * down
        forward /= np.linalg.norm(forward)
        return np.column_stack((forward, np.cross(down, forward), down))

    local_basis = basis(neutral_centers[others].mean(axis=0) - neutral_centers[thumb], local_down)
    world_down = np.array([0., 0., -1.])
    from_thumb = anchors[others].mean(axis=0) - anchors[thumb]
    world_basis = basis(from_thumb, world_down)
    palm_to_object = world_basis @ local_basis.T
    yield recorded_seed
    angles = np.deg2rad([0, 30, -30, 60, -60, 120, -120, 180])
    for j in range(starts - 1):
        option = j // 2
        atlas_row = ordered[(option // len(angles) + option % len(angles)) % len(ordered)]
        p = fitted_wrists[atlas_row].copy()
        turn = Rotation.from_rotvec([0., 0., angles[option % len(angles)]]).as_matrix()
        u = controls[atlas_row]
        if j % 2 == 0:
            p[:3, :3] = turn @ palm_to_object
            p[:3, 3] = anchors.mean(axis=0) - p[:3, :3] @ centers[atlas_row].mean(axis=0)
        else:
            p[:3, :3] = turn @ p[:3, :3]
            p[:3, 3] = center + turn @ (p[:3, 3] - center)
        yield clean_start(geometry, p, u), u


def surface_audit(geometry, raw_surface, grasp, wrist, controls, radius):
    r, p = grasp.object_pose[:3, :3], grasp.object_pose[:3, 3]
    measured = geometry.measure(wrist, controls, allow_pad_contact=True, check_targets=False)
    has_witness = np.isfinite(measured.pad_object_points).all(axis=1)
    mapped = np.where(has_witness[:, None], measured.pad_object_points, measured.centers)
    projection = raw_surface.project((mapped - p) @ r)
    points = projection['point_object']
    normals = _outward_normals(points, projection['normal_object'], raw_surface.equations, MESH_REGISTRATION_M)
    geometry.anchors = points @ r.T + p
    geometry.normals = normals @ r.T
    checked = geometry.measure(wrist, controls, allow_pad_contact=True)
    mesh_gap = projection['gap_m']
    seat = (has_witness & checked.pad_legal & (mesh_gap <= MESH_REGISTRATION_M)
            & (checked.pad_gaps <= CONTACT_GAP_M) & (checked.pad_gaps >= -SIGNED_DISTANCE_NOISE_M))
    shortfall = np.maximum(REQUIRED_GAPS - checked.gaps, 0.).max()
    depth = max(0., -float(checked.pad_gaps.min()))
    collision_clear = bool(max(shortfall, depth) <= SIGNED_DISTANCE_NOISE_M)
    shifts = np.linalg.norm(points - grasp.points, axis=1)
    a, b = np.triu_indices(len(points), k=1)
    distinct = bool((np.linalg.norm(points[a] - points[b], axis=1) > SIGNED_DISTANCE_NOISE_M).all())
    complete = bool(collision_clear and seat.all() and distinct)
    detail = dict(collision_clear=collision_clear, all_pads_supported=complete, supported_count=int(seat.sum()),
                  clearances_mm=dict(zip(CATEGORY, (1000 * checked.gaps).tolist())),
                  closest_pairs=checked.worst_pairs, max_clearance_shortfall_mm=float(1000 * max(shortfall, depth)),
                  pad_gaps_mm=(1000 * checked.pad_gaps).tolist(), hull_to_raw_surface_mm=(1000 * mesh_gap).tolist(),
                  source_dot_motion_mm=(1000 * shifts).tolist(), registered_pad=seat.tolist(),
                  fingerprint_facing=checked.pad_legal.tolist())
    # Prefer a whole hand that can actually be used, then the number of supported pads.
    rank = (not complete, not collision_clear, -int(seat.sum()), max(shortfall, depth),
            float(shifts.mean() / radius))
    return rank, detail, points, normals, projection


def solve_pose(grasp, geometry, raw_surface, collision_surface, wrist, controls, radius, iterations):
    r, p = grasp.object_pose[:3, :3], grasp.object_pose[:3, 3]
    coordinates = _Coordinates(grasp.binding.hand, wrist, radius)
    x0 = coordinates.pack(wrist, controls)
    low = np.r_[np.full(6, -np.inf), np.zeros(len(controls))]
    high = np.r_[np.full(6, np.inf), np.ones(len(controls))]

    def residual(x):
        current = geometry.measure(*coordinates.unpack(x), allow_pad_contact=True, check_targets=False)
        centers = (current.centers - p) @ r
        nearby, proxy_normals, _ = collision_surface.project(centers)
        present = np.isfinite(current.pad_object_points).all(axis=1)
        witnesses = np.where(present[:, None], current.pad_object_points, nearby @ r.T + p)
        shift = ((witnesses - p) @ r - grasp.points) / radius
        approximation = np.linalg.norm(nearby - centers, axis=1)
        gap = np.where(present, current.pad_gaps, approximation)
        return np.r_[.6 * shift.ravel(),
                     1.5 * (current.axes + proxy_normals @ r.T).ravel(),
                     (gap - TARGET_PAD_GAP_M) / .003,
                     np.maximum(REQUIRED_GAPS - current.gaps, 0.) / .0004,
                     np.maximum(-SIGNED_DISTANCE_NOISE_M - current.pad_gaps, 0.) / .0004,
                     .03 * (x - x0)]

    best = None

    def update(x):
        nonlocal best
        placed, u = coordinates.unpack(x)
        record = surface_audit(geometry, raw_surface, grasp, placed, u, radius)
        if best is None or record[0] < best[0][0]:
            best = record, placed, u

    def jacobian(x):
        update(x)
        return _finite_jacobian(residual, x, high)

    optimized = least_squares(residual, x0, jac=jacobian, bounds=(low, high), max_nfev=iterations,
                              ftol=1e-4, xtol=1e-4, gtol=1e-5)
    update(optimized.x)
    return best


def raw_mesh(source):
    path = source / 'geometry.npz'
    with np.load(path, allow_pickle=False) as records:
        raw = ObjectSurface(records['object_vertices'], records['object_faces'], records['hull_equations'])
    return raw, path




def fingertip_approach(commands_path, binding):
    with np.load(commands_path, allow_pickle=False) as saved:
        phases = saved['phase']
        approach_rows = np.flatnonzero(phases == 'approach')
        if not len(approach_rows):
            raise ValueError('Native commands need an approach from an open hand')
        begin, end = approach_rows[0], approach_rows[-1] + 1
        if (end >= len(phases) or phases[end] != 'squeeze'
                or not np.all(phases[begin:end] == 'approach')
                or not np.allclose(saved['controls'][begin], saved['reset_actuator_controls'])):
            raise ValueError('Expected one approach from the native reset through the start of squeeze')
        times = saved['time_s'][begin:end+1].copy()
        times -= times[0]
        pads = np.stack([pad_centers(binding, wrist, controls) for wrist, controls in
                         zip(saved['wrist_world'][begin:end+1], saved['controls'][begin:end+1])])
    return times, pads
