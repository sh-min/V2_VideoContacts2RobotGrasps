"""Measure native fingerprint/object surface correspondences throughout a synthesized hand clip."""
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from video_grasps.files import digest
from video_grasps.stage01_retarget.haco_targets import _outward_normals
from video_grasps.stage02_fingertips.patches import FINGERPRINT_RADIUS_M, fingerprint_samples
from video_grasps.stage03_surface_targets.surface import ObjectSurface
from video_grasps.stage03_surface_targets.targets import _representative


def robot_pad_observations(source, clip, *, max_gap_m=.002, max_penetration_m=.001, min_facing_cosine=.5):
    """One measured point per supported frame/finger, in native order and object coordinates.

    Use the saved qpos and root/object poses that drove the renderer. For
    each qualifying visual pad material sample retain its correspondence on
    the original measured object triangle. A missing observation has no point.
    """
    if (not np.isfinite([max_gap_m, max_penetration_m, min_facing_cosine]).all()
            or max_gap_m <= 0 or max_penetration_m < 0 or not 0 < min_facing_cosine <= 1):
        raise ValueError("Invalid robot pad gap, penetration or facing tolerance")
    source = Path(source)
    geometry_path, trajectory_path = source / 'geometry.npz', source / 'trajectory.npz'
    binding, pads = clip['binding'], clip['pads']
    hand = binding.hand
    with np.load(geometry_path, allow_pickle=False) as geom, np.load(trajectory_path, allow_pickle=False) as traj:
        ids, valid = traj['source_frame_ids'], traj['valid']
        if (str(traj['embodiment']) != hand.name or str(pads['hand']) != hand.name
                or tuple(pads['finger_names']) != binding.finger_names
                or str(pads['model_sha256']) != hand.entry['source']['model_sha256']
                or not np.array_equal(ids, geom['source_frame_ids']) or not np.array_equal(ids, pads['source_frame_ids'])
                or not np.array_equal(valid, pads['valid']) or valid.dtype.kind != 'b'
                or str(pads['trajectory_sha256']) != digest(trajectory_path)
                or str(pads['geometry_sha256']) != digest(geometry_path)):
            raise ValueError("Robot observation inputs must come from the same synthesized hand and clip")
        if str(geom['collision_proxy']) != 'convex_hull':
            raise ValueError("Expected the native Stage 1 object collision hull")
        surface = ObjectSurface(geom['object_vertices'], geom['object_faces'], geom['hull_equations'])
        obj_pose, wrist, qpos = geom['object_pose_cv'], traj['root_pose_cv'], traj['qpos']

    shape = (len(ids), len(binding.finger_names))
    vectors = ('points_object_m', 'outward_normals_object', 'barycentric', 'robot_sample_object_m')
    scalars = ('patch_gap_m', 'pad_center_gap_m', 'facing_cosine', 'proxy_penetration_m')
    obs = {key: np.full((*shape, 3), np.nan) for key in vectors}
    obs.update({key: np.full(shape, np.nan) for key in scalars})
    obs['triangle_ids'] = np.full(shape, -1, dtype=np.int64)
    obs['support_samples'] = np.zeros(shape, dtype=np.int32)
    patches = fingerprint_samples(binding)

    for t in np.flatnonzero(valid):
        hand.set_qpos(qpos[t])
        transform = np.linalg.solve(obj_pose[t], wrist[t])
        rotations = transform[:3, :3] @ hand.data.xmat[binding.body_ids].reshape(-1, 3, 3)
        origins = hand.data.xpos[binding.body_ids] @ transform[:3, :3].T + transform[:3, 3]
        centers = np.einsum('kij,kj->ki', rotations, binding.points_body) + origins
        if not np.allclose(centers, pads['pad_centers_object_m'][t], atol=1e-7, rtol=0.):
            raise ValueError(f"Pad transforms differ from the synthesized video at frame {ids[t]}")
        for slot, (local_points, local_normals) in enumerate(patches):
            material = local_points @ rotations[slot].T + origins[slot]
            found = surface.candidates(material, max_gap_m, max_penetration_m)
            if found is None:
                continue
            near = np.flatnonzero(found['status'] == 1)
            if not len(near):
                continue
            outward = _outward_normals(found['point_object'][near], found['normal_object'][near],
                                       surface.equations, max_gap_m + max_penetration_m)
            material_normals = local_normals[found['sample_index'][near]] @ rotations[slot].T
            facing = -np.einsum('ij,ij->i', material_normals, outward)
            eligible = np.flatnonzero(facing >= min_facing_cosine)
            if not len(eligible):
                continue
            choice = _representative(found['point_object'][near[eligible]], found['gap_m'][near[eligible]])
            sample = eligible[choice]
            witness = near[sample]
            site = found['point_object'][witness]
            obs['points_object_m'][t, slot] = site
            obs['triangle_ids'][t, slot] = found['triangle_id'][witness]
            obs['barycentric'][t, slot] = found['barycentric'][witness]
            obs['outward_normals_object'][t, slot] = outward[sample]
            obs['robot_sample_object_m'][t, slot] = found['robot_point_object'][witness]
            obs['patch_gap_m'][t, slot] = found['gap_m'][witness]
            obs['pad_center_gap_m'][t, slot] = np.linalg.norm(site - centers[slot])
            obs['proxy_penetration_m'][t, slot] = found['proxy_penetration_m'][witness]
            obs['facing_cosine'][t, slot] = np.clip(facing[sample], -1., 1.)
            obs['support_samples'][t, slot] = len(eligible)

    obs.update(candidate_mask=obs['support_samples'] > 0, source_frame_ids=ids, valid_frames=valid,
               hand=hand.name, finger_names=np.asarray(binding.finger_names), source_run=str(source.resolve()),
               observation_method='native_visual_fingerprint_on_measured_object_mesh',
               max_gap_m=max_gap_m, max_penetration_m=max_penetration_m, min_facing_cosine=min_facing_cosine,
               fingerprint_radius_m=FINGERPRINT_RADIUS_M, patch_sample_counts=[len(p) for p, _ in patches])
    obs.update({key: pads[key] for key in ('geometry_sha256', 'trajectory_sha256', 'model_sha256')})
    return obs


def summarize_contacts(clip, obs):
    """Pool by pad over time using a surface medoid and retain supported alternatives."""
    points, normals = obs["points_object_m"], obs["outward_normals_object"]
    usable = obs["candidate_mask"]
    gap = obs["patch_gap_m"]
    facing = np.clip(obs["facing_cosine"], 0., 1.)
    confidence = np.exp(-gap / .012) * (.15 + .85 * facing)
    weights = np.zeros_like(gap)
    proposals, tokens = [], []
    for slot in range(len(clip["binding"].finger_names)):
        frames = np.flatnonzero(usable[:, slot])
        if not len(frames):
            proposals.append([])
            tokens.append(np.full(8, np.nan))
            continue
        p, n = points[frames, slot], normals[frames, slot]
        weight = confidence[frames, slot]
        weight = weight / weight.sum()
        weights[frames, slot] = weight
        distance = cdist(p, p)
        # Truncation lets concentrated contact modes outweigh detached projections.
        loss = (np.minimum(distance / .015, 2.) + .25 * (1. - n @ n.T)) @ weight
        seen = []
        for index in np.argsort(loss, kind="stable"):
            if any(distance[index, j] < .005 for j in seen):
                continue
            seen.append(index)
            if len(seen) == 4:
                break
        proposals.append([(p[i], n[i], int(frames[i]), float(loss[i])) for i in seen])
        medoid = seen[0]
        tokens.append(np.r_[p[medoid], n[medoid], np.sum(distance[medoid] * weight),
                            np.sum(facing[frames, slot] * weight)])
    return proposals, np.stack(tokens), weights
