"""Identify which sampled part of each DexEE finger first comes near the measured object."""
import argparse
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import trimesh
from grasp_retargeting.native_hands import NativeHand

from ..files import digest
from ..stage02_fingertips.pads import bind_pads
from .audit import _rigid
from .pad_contact import classify_sensor_surface


SAMPLE_SEED = 20261112
AREA_SAMPLES = 256


class TriangleProximity:
    """A centroid-radius bound prunes triangles; final distances use the full triangle."""
    def __init__(self, vertices, faces):
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        self.face_ids = np.flatnonzero(mesh.area_faces > 1e-15)
        if not len(self.face_ids):
            raise ValueError('The measured object has no nondegenerate triangles')
        self.triangles = mesh.triangles[self.face_ids]
        self.centers = self.triangles.mean(axis=1)
        self.radii = np.linalg.norm(self.triangles - self.centers[:, None, :], axis=2).max(axis=1)
        self.max_radius = self.radii.max()
        self.tree = cKDTree(self.centers)
        self.low, self.high = mesh.bounds

    def witness(self, points, gap):
        possible = np.flatnonzero(((points >= self.low-gap) & (points <= self.high+gap)).all(axis=1))
        for start in range(0, len(possible), 128):
            indices = possible[start:start+128]
            by_point = self.tree.query_ball_point(points[indices], self.max_radius + gap + 1e-12)
            lengths = np.array([len(faces) for faces in by_point])
            if not lengths.any():
                continue
            face = np.concatenate(by_point).astype(np.intp)
            idx = np.repeat(indices, lengths)
            possible_pairs = np.linalg.norm(points[idx] - self.centers[face], axis=1) <= self.radii[face] + gap + 1e-12
            idx, face = idx[possible_pairs], face[possible_pairs]
            if not len(idx):
                continue
            nearest = trimesh.triangles.closest_point(self.triangles[face], points[idx])
            distances = np.linalg.norm(nearest - points[idx], axis=1)
            best = int(distances.argmin())
            if distances[best] <= gap:
                # One witness suffices for this material region at this saved frame.
                return dict(gap_mm=float(distances[best]*1000), object_triangle=int(self.face_ids[face[best]]))
        return None


@dataclass
class MaterialRegion:
    geom_id: int
    geom_name: str
    body_name: str
    region: str
    points: np.ndarray
    corners: np.ndarray


def _material_regions(hand, radius):
    binding = bind_pads(hand)
    regions = {name: [] for name in binding.finger_names}
    for slot, group in enumerate(hand.entry['finger_groups']):
        name = group['id']
        sensor = hand.model.geom(f'{name}/distal_sensor_geom').id
        for gid in hand.geom_ids:
            body = hand.model.geom_bodyid[gid]
            body_name = hand.model.body(body).name
            if hand.model.geom_group[gid] != 0 or body_name not in group['body_names']:
                continue
            mesh = hand.geom_mesh(gid)
            faces = np.flatnonzero(mesh.area_faces > 1e-15)
            rng = np.random.default_rng(SAMPLE_SEED + gid)
            sampled = rng.choice(faces, AREA_SAMPLES, p=mesh.area_faces[faces] / mesh.area_faces[faces].sum())
            uv = rng.random((len(sampled), 2))
            reflected = uv.sum(axis=1) > 1
            uv[reflected] = 1 - uv[reflected]
            tri = mesh.triangles[sampled]
            random_points = tri[:, 0] + uv[:, :1]*(tri[:, 1]-tri[:, 0]) + uv[:, 1:]*(tri[:, 2]-tri[:, 0])
            points = np.vstack((mesh.triangles_center[faces], random_points))
            is_pad = np.zeros(len(points), bool)
            if gid == sensor:
                normals = mesh.face_normals[np.r_[faces, sampled]]
                _, is_pad = classify_sensor_surface(binding, slot, gid, points, normals, radius)
            for label, mask in [('pad', is_pad), ('nonpad', ~is_pad)]:
                if mask.any():
                    part = points[mask]
                    corners = np.array(list(product(*zip(part.min(axis=0), part.max(axis=0)))))
                    regions[name].append(MaterialRegion(gid, hand.model.geom(gid).name, body_name, label, part, corners))
        if not any(part.region == 'pad' for part in regions[name]):
            raise ValueError(f'No sampled inward sensor surface for {name}')
    return regions


def _finger_proximity(hand, object_from_hand, parts, surface, gap):
    witnesses = []
    for part in parts:
        pose = object_from_hand @ hand.geom_pose(part.geom_id)
        corners = part.corners @ pose[:3, :3].T + pose[:3, 3]
        if (corners.max(axis=0) < surface.low-gap).any() or (corners.min(axis=0) > surface.high+gap).any():
            continue
        hit = surface.witness(part.points @ pose[:3, :3].T + pose[:3, 3], gap)
        if hit is not None:
            witnesses.append(dict(geom_id=part.geom_id, geom_name=part.geom_name, body_name=part.body_name,
                                  region=part.region, **hit))
    return witnesses


def _first_observations(ids, valid, names, frame_hits):
    arrivals = dict.fromkeys(names)
    for i in np.flatnonzero(valid):
        pending = [name for name in names if arrivals[name] is None]
        if not pending:
            break
        for name, parts in frame_hits(i, pending).items():
            if parts:
                labels = {part['region'] for part in parts}
                censored = i == 0 or not valid[i-1] or int(ids[i]) != int(ids[i-1])+1
                arrivals[name] = dict(source_frame_id=int(ids[i]), onset_censored=bool(censored),
                                      region='mixed' if len(labels) > 1 else next(iter(labels)), parts=parts)
    return arrivals


def _arrival_report(run, hand, ids, object_poses, surface, regions, gap):
    native = json.loads((run / 'native_model.json').read_text())
    if (native['id'] != hand.name or native['source']['model_sha256'] != hand.entry['source']['model_sha256']
            or native['source']['assets_sha256'] != hand.entry['source']['assets_sha256']):
        raise ValueError('Saved model or assets differ from the pinned DexEE hand')
    with np.load(run / 'trajectory.npz', allow_pickle=False) as traj:
        if (str(traj['embodiment']) != hand.name or str(traj['source_revision']) != hand.entry['source']['revision']
                or list(traj['joint_names']) != hand.joint_names or not np.array_equal(traj['source_frame_ids'], ids)):
            raise ValueError('Native hand, joint order, source frames or model revision disagree')
        valid, qpos, roots = (traj[key] for key in ('valid', 'qpos', 'root_pose_cv'))
    if (valid.shape != ids.shape or valid.dtype.kind != 'b' or qpos.shape != (len(ids), hand.model.nq)
            or roots.shape != (len(ids), 4, 4) or not np.isfinite(qpos[valid]).all()):
        raise ValueError('Invalid saved frame mask, joint commands or wrist poses')
    _rigid(roots[valid], 'root_pose_cv')
    _rigid(object_poses[valid], 'object_pose_cv')

    def frame_hits(i, pending):
        hand.set_qpos(qpos[i])
        transform = np.linalg.solve(object_poses[i], roots[i])
        return {name: _finger_proximity(hand, transform, regions[name], surface, gap) for name in pending}

    return dict(run=str(run), trajectory_sha256=digest(run / 'trajectory.npz'), valid_frame_count=int(valid.sum()),
                invalid_frame_ids=ids[~valid].tolist(), first_observed=_first_observations(ids, valid, regions, frame_hits))


def compare_arrivals(baseline, candidate, *, pad_neighborhood_m, max_gap_m):
    if not np.isfinite([pad_neighborhood_m, max_gap_m]).all() or min(pad_neighborhood_m, max_gap_m) <= 0:
        raise ValueError('Expected positive finite pad radius and object gap')
    baseline, candidate = Path(baseline).resolve(), Path(candidate).resolve()
    geometry_sha = digest(baseline / 'geometry.npz')
    if geometry_sha != digest(candidate / 'geometry.npz'):
        raise ValueError('The two fits must reference the same measured geometry')
    with np.load(baseline / 'geometry.npz', allow_pickle=False) as geom:
        ids, poses = geom['source_frame_ids'], geom['object_pose_cv']
        surface = TriangleProximity(geom['object_vertices'], geom['object_faces'])
    if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in 'iu' or (ids < 0).any()
            or (ids[1:] <= ids[:-1]).any() or poses.shape != (len(ids), 4, 4)):
        raise ValueError('Invalid source frame IDs or object poses')
    hand = NativeHand('shadow_dexee')
    regions = _material_regions(hand, pad_neighborhood_m)
    return dict(hand=hand.name, model_sha256=hand.entry['source']['model_sha256'], geometry_sha256=geometry_sha,
                finger_names=list(regions), source_frame_count=len(ids), pad_neighborhood_mm=1000 * pad_neighborhood_m,
                max_gap_mm=1000 * max_gap_m, area_samples_per_mesh=AREA_SAMPLES, sampling_seed=SAMPLE_SEED,
                sampling='Each opaque finger mesh triangle centroid plus deterministic area-weighted triangle samples.',
                pad='Inward distal sensor samples within the pad neighborhood, with face-normal dot pad axis > 0.35.',
                interpretation=('First observed unsigned sample-to-measured-triangle proximity in a saved frame; '
                                'mixed indicates same-frame pad and nonpad witnesses. Censored means there is no '
                                'immediately preceding valid source frame. Null means no near sample was observed. '
                                'This geometric measurement does not measure force or contact between frames.'),
                baseline=_arrival_report(baseline, hand, ids, poses, surface, regions, max_gap_m),
                candidate=_arrival_report(candidate, hand, ids, poses, surface, regions, max_gap_m))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--pad-neighborhood-mm', type=float, required=True)
    parser.add_argument('--max-gap-mm', type=float, default=2.)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.suffix != '.json':
        raise ValueError('Expected a new JSON output path')
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    report = compare_arrivals(args.baseline, args.candidate, pad_neighborhood_m=args.pad_neighborhood_mm/1000,
                              max_gap_m=args.max_gap_mm/1000)
    content = json.dumps(report, indent=2, allow_nan=False) + '\n'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        try:
            stream.write(content)
            stream.flush()
        except BaseException:
            args.output.unlink(missing_ok=True)
            raise
    for label in ('baseline', 'candidate'):
        for name, hit in report[label]['first_observed'].items():
            summary = 'none' if hit is None else f"{hit['region']} at {hit['source_frame_id']}"
            if hit and hit['onset_censored']:
                summary += ' (onset censored)'
            print(f'{label} {name}: {summary}')
    print(args.output.resolve())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
