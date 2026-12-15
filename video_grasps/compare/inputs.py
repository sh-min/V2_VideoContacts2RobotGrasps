"""Prepare common object frames and hand-specific surface contacts from human observations."""
import json

import mujoco
import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from grasp_retargeting.native_hands import NativeHand

from ..files import digest
from ..stage02_fingertips import bind_pads
from ..stage06_robot_hand.measurements import _pose
from .prepare import ALLEGRO, CASES, DATA, MODELS, REVISION

HANDS = {2: 'robotiq_2f85', 3: ALLEGRO, 4: 'leap_hand', 5: 'shadow_hand'}
PROXIMITY_M = .006


class MissingSite(ValueError):
    """A required digit has no eligible V2 contact candidates."""


class NoSeparatedSet(ValueError):
    """No combination meets the original 16 mm surface spacing rule."""


def vertex_proximity(mano_cv, pose_cv, vertices):
    """HRDexDB hand-side nearest-vertex distances, thresholded at 6 mm for this study."""
    if (mano_cv.ndim != 3 or mano_cv.shape[2] != 3 or pose_cv.shape != (len(mano_cv), 4, 4)
            or vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
            or not np.isfinite(mano_cv).all() or not np.isfinite(pose_cv).all()
            or not np.allclose(pose_cv[:, 3], [0, 0, 0, 1])
            or not np.allclose(pose_cv[:, :3, :3].transpose(0, 2, 1) @ pose_cv[:, :3, :3],
                               np.eye(3), atol=1e-4)
            or not np.allclose(np.linalg.det(pose_cv[:, :3, :3]), 1., atol=1e-4)):
        raise ValueError('Expected corresponding MANO frames, object poses and mesh vertices')
    # Both inputs use the same camera frame. Query a fixed tree in object coordinates.
    local = (mano_cv - pose_cv[:, None, :3, 3]) @ pose_cv[:, :3, :3]
    distance, nearest = cKDTree(vertices).query(local, distance_upper_bound=np.nextafter(PROXIMITY_M, np.inf))
    mask = distance <= PROXIMITY_M
    points = np.full(local.shape, np.nan)
    points[mask] = vertices[nearest[mask]]
    return mask, points


def contact_evidence(g, vertices, source, folder, geometry_hash):
    if source == 'hrdex_proximity':
        return vertex_proximity(g['raw_mano_cv'], g['object_pose_cv'], vertices)
    mask = g['contact_mask']
    if source == 'haco':
        with np.load(folder/'haco_reference.npz') as h:
            if (str(h['geometry_sha256']) != geometry_hash or
                    not np.array_equal(h['source_frame_ids'], g['source_frame_ids'])):
                raise ValueError('Changed HaCO frame correspondence')
            mask = h['contact_mask'] & mask
    elif source != 'geometry_only':
        raise ValueError(f'Unknown contact source {source}')
    return mask, g['contact_points_object']


class Allegro:
    """Three independent chains in the official Wonik order, with simulation position servos."""
    name = ALLEGRO

    def __init__(self):
        root = MODELS/ALLEGRO
        xml = root/'hand.xml'
        source = json.loads((root/'source.json').read_text())
        if (source['revision'] != REVISION or source['model_sha256'] != digest(xml) or
                any(digest(root/'assets'/f) != sha for f, sha in source['assets'].items())):
            raise ValueError('Changed Wonik assets')
        self.model = model = mujoco.MjModel.from_xml_path(str(xml))
        self.data = mujoco.MjData(model)
        self.joint_names = [f'joint_{i}_0' for i in range(9)]
        self.control_names = [f'servo_{i}' for i in range(9)]
        self.bounds = model.jnt_range.copy()
        self.control_bounds = model.actuator_ctrlrange.copy()
        self.control_inverse = np.eye(9)
        self.centre = self.control_bounds.mean(1)
        groups = []
        for i, finger in enumerate(('index', 'middle', 'thumb')):
            body = f'link_{3*i+2}_0'
            tip = model.geom(f'f4_{4*i+4}').id
            groups.append(dict(id=finger, tip_body=body, collision_geom_ids=[tip],
                               body_names=[f'link_{3*i+j}_0' for j in range(3)]))
        self.entry = dict(id=self.name, source=source, mjcf_path=str(xml), finger_groups=groups,
                          human_fingers=[1, 2, 0], expected=dict(nq=9, nv=9, nu=9, njnt=9,
                                                             na=0, neq=0, ntendon=0, nplugin=0))

    def controls_to_qpos(self, controls):
        return np.clip(controls, *self.bounds.T)

    def set_qpos(self, q):
        self.data.qpos[:] = q
        mujoco.mj_forward(self.model, self.data)


def load_hand(n):
    hand = Allegro() if n == 3 else NativeHand(HANDS[n])
    bound = bind_pads(hand)
    if len(bound.finger_names) != n:
        raise ValueError('Unexpected pad count')
    return bound


class Demo:
    def __init__(self, name):
        folder = DATA/name
        manifest = json.loads((folder/'source.json').read_text())
        if manifest['source'] != CASES[name] or any(
                digest(folder/f) != sha for f, sha in manifest['files'].items()):
            raise ValueError(f'Unpaired demonstration for {name}')
        self._load(folder, folder/'settled_pose.npy', int(CASES[name].split('/')[1]), manifest['files'])

    @classmethod
    def from_recording(cls, folder, pose_path, episode, *, contact_source='haco'):
        """Use a read-only HRDexDB recording and the shared pose for this episode."""
        demo = cls.__new__(cls)
        files = [folder/'geometry.npz', pose_path]
        if contact_source == 'haco':
            files.append(folder/'haco_reference.npz')
        hashes = {p.name: digest(p) for p in files}
        demo._load(folder, pose_path, episode, hashes, contact_source)
        return demo

    def _load(self, folder, pose_path, episode, hashes, contact_source='haco'):
        self.folder, self.pose_path, self.episode, self.hashes = folder, pose_path, episode, hashes
        self.contact_source = contact_source
        self.pose = _pose(np.load(pose_path))
        with np.load(folder/'geometry.npz') as g:
            self.vertices, self.faces = g['object_vertices'], g['object_faces']
            mask, points = contact_evidence(g, self.vertices, contact_source, folder, hashes['geometry.npz'])
            labels, frames = g['finger_labels'], g['source_frame_ids']
            self.frame_ids = frames
            if (mask.shape != (len(frames), len(labels)) or mask.dtype.kind != 'b'
                    or points.shape != mask.shape + (3,)):
                raise ValueError('Unaligned contact evidence')
            self.clouds = []
            for role in range(5):
                rows, cols = np.nonzero(mask & (labels == role))
                cloud = points[rows, cols]
                self.clouds.append((cloud, frames[rows]))
        self.rotation, self.origin = self.pose[:3, :3], self.pose[:3, 3]
        if abs(self.world(self.vertices)[:, 2].min()) > .001:
            raise ValueError('Object is not settled on the support')
        # Hull vertices lie on the original mesh. Convex combinations of incident
        # normals point out of the collision proxy, including on uneven surfaces.
        hull = ConvexHull(self.vertices)
        self.hull_planes = hull.equations
        normals = np.zeros_like(self.vertices, dtype=float)
        for k in range(3):
            np.add.at(normals, hull.simplices[:, k], hull.equations[:, :3])
        ids = hull.vertices
        self.hull_ids = ids
        self.normals = normals[ids]/np.linalg.norm(normals[ids], axis=1, keepdims=True)
        self.center = self.world(self.vertices[ids]).mean(axis=0)

    def world(self, xyz):
        return xyz @ self.rotation.T + self.origin

    def targets(self, binding):
        """Choose separated contact sites close to each observed digit and favour opposing normals."""
        choices, costs, frames = self.target_candidates(binding)
        idx = self.target_indices(binding, choices, costs)
        return self.hull_targets(binding, idx, np.stack(frames)[np.arange(len(idx)), idx])

    def site_costs(self, role, points, normals, weights):
        """Score object-frame samples against the observed digit and keep its source frame."""
        cloud, ids = self.clouds[role]
        if not len(cloud) or not np.isfinite(cloud).all():
            raise MissingSite(f'Missing contact evidence for digit {role}')
        if weights is None:
            distance, closest = cKDTree(cloud).query(points)
        else:
            confidence = np.asarray(weights[role])
            if (confidence.shape != (len(cloud),) or not np.isfinite(confidence).all()
                    or (confidence <= 0).any() or (confidence > 1).any()):
                raise ValueError('Expected one confidence in (0,1] per contact observation')
            # The fourth coordinate contributes an 8 mm log-confidence penalty in quadrature.
            tree = cKDTree(np.column_stack((cloud, -.008*np.log(confidence))))
            distance, closest = tree.query(np.column_stack((points, np.zeros(len(points)))))
        central = np.linalg.norm(points - np.median(cloud, axis=0), axis=1)
        vertical = np.abs((normals @ self.rotation.T)[:, 2])
        return distance + .45*central + .012*vertical, ids[closest]

    def target_candidates(self, binding, *, weights=None):
        """Optionally penalize weak observations in the distance used for site ranking."""
        roles = binding.hand.entry['human_fingers']
        points = self.vertices[self.hull_ids]
        world = self.world(points)
        choices, costs, frames = [], [], []
        for role in roles:
            raw, frame = self.site_costs(role, points, self.normals, weights)
            cost = raw.copy()
            cost[world[:, 2] < .015] = np.inf
            options = []
            for _ in range({2: 32, 3: 22}.get(len(roles), 8)):
                j = int(cost.argmin())
                if not np.isfinite(cost[j]):
                    break
                options.append(j)
                cost[np.linalg.norm(points - points[j], axis=1) < .006] = np.inf
            if not options:
                raise MissingSite('No above-table surface candidates')
            choices.append(options)
            costs.append(raw)
            frames.append(frame)
        return choices, costs, frames

    def target_indices(self, binding, choices, costs):
        roles = binding.hand.entry['human_fingers']
        points = self.vertices[self.hull_ids]
        world = self.world(points)
        normals = self.normals @ self.rotation.T
        candidates = np.stack(np.meshgrid(*choices, indexing='ij'), axis=-1).reshape(-1, len(roles))
        a, b = np.triu_indices(len(roles), 1)
        separation = np.linalg.norm(points[candidates[:, a]] - points[candidates[:, b]], axis=2)
        candidates = candidates[(separation >= .016).all(1)]
        if not len(candidates):
            raise NoSeparatedSet('No separated contact set')
        weights = np.ones(len(roles))
        weights[roles.index(0)] = len(roles)-1
        weights /= weights.sum()
        imbalance = np.linalg.norm(np.einsum('nki,k->ni', normals[candidates], weights), axis=1)
        proximity = np.mean(np.stack(costs)[np.arange(len(roles)), candidates], axis=1)
        score = proximity + .045*imbalance
        if len(roles) <= 3:
            # Near-collinear contacts are especially prone to twisting. Penalize
            # unbalanced normal moments and large height differences.
            lever = world[candidates]-self.center
            torque = np.cross(lever, normals[candidates])
            score += np.linalg.norm(np.einsum('nki,k->ni', torque, weights), axis=1)
            score += .35*np.ptp(lever[:,:,2], axis=1) + .03*imbalance
        return candidates[score.argmin()]

    def hull_witnesses(self, idx):
        # Every representative vertex is also an exact one-hot barycentric point.
        first = np.full(len(self.vertices), self.faces.size, dtype=int)
        np.minimum.at(first, self.faces.ravel(), np.arange(self.faces.size))
        flat = first[self.hull_ids[idx]]
        if (flat == self.faces.size).any():
            raise ValueError('Hull vertex has no original mesh triangle')
        return flat // 3, np.eye(3)[flat % 3]

    def hull_targets(self, binding, idx, frames):
        face, bary = self.hull_witnesses(idx)
        return self.mesh_targets(binding, self.vertices[self.hull_ids[idx]], self.normals[idx],
                                 face, bary, frames)

    def mesh_targets(self, binding, points, normals, face, bary, frames):
        hand = binding.hand
        roles = hand.entry['human_fingers']
        evidence = (dict(haco_sha256=self.hashes['haco_reference.npz']) if self.contact_source == 'haco'
                    else dict(contact_source=self.contact_source))
        if self.contact_source == 'hrdex_proximity':
            evidence['proximity_m'] = PROXIMITY_M
        return dict(hand=hand.name, finger_names=np.array(binding.finger_names), human_fingers=roles,
                    point_object=points, normal_object=normals,
                    triangle_id=np.array(face), barycentric=np.array(bary),
                    source_frame_ids_per_finger=frames,
                    geometry_sha256=self.hashes['geometry.npz'], **evidence,
                    model_sha256=hand.entry['source']['model_sha256'])
