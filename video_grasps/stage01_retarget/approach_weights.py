"""Determine each digit's posture-reference weight from the demonstrated approach."""
import numpy as np

from grasp_retargeting.mesh_geometry import hull_plane_distance


FADE_FINGER_LENGTHS = .5


def approach_weights(geometry, human_fingers, contact_distance_m):
    """Return (frame, digit) weights, the corresponding source gaps, and their provenance."""
    if not np.isfinite(contact_distance_m) or contact_distance_m < 0:
        raise ValueError('Expected a nonnegative finite source contact distance in metres')
    joints = np.asarray(geometry['joints_cv'], dtype=float)
    fingers = np.asarray(human_fingers, dtype=int)
    if joints.ndim != 3 or joints.shape[1:] != (21, 3) or not len(joints):
        raise ValueError('Expected a nonempty time series of 21 human hand landmarks')
    if fingers.ndim != 1 or not len(fingers) or np.any((fingers < 0) | (fingers > 4)):
        raise ValueError('Expected an ordered list of human digit indices')
    # MANO chains are ordered MCP, PIP, DIP, tip (CMC, MCP, IP, tip for the thumb).
    chains = joints[:, 1 + 4 * fingers[:, None] + np.arange(4)]
    lengths = np.linalg.norm(np.diff(chains, axis=2), axis=-1).sum(axis=-1)
    labels = np.asarray(geometry['finger_labels'])
    contacts = np.asarray(geometry['contact_mask'], dtype=bool)
    poses = np.asarray(geometry['object_pose_cv'])
    if labels.ndim != 1 or contacts.shape != (len(joints), len(labels)) or poses.shape != (len(joints), 4, 4):
        raise ValueError('Source digit labels, contact mask or object poses are not aligned with the human track')
    marked = np.column_stack([contacts[:, labels == f].any(axis=1) for f in fingers])
    if 'raw_mano_cv' in geometry:
        # Stage 1 stores the nearest point on the convex object proxy for every
        # original MANO vertex, including the observations before contact.
        raw = np.asarray(geometry['raw_mano_cv'], dtype=float)
        closest = np.asarray(geometry['contact_points_object'], dtype=float)
        if raw.shape != (*contacts.shape, 3) or closest.shape != raw.shape:
            raise ValueError('Raw hand vertices and their corresponding object points must align')
        local = (raw - poses[:, None, :3, 3]) @ poses[:, :3, :3]
        distances = np.linalg.norm(local - closest, axis=-1)
        # Some older archives only kept correspondences on annotated vertices.
        # In that case use a common landmark estimate for the whole clip.
        have_surface = all(np.any(labels == f) and np.isfinite(distances[:, labels == f]).all() for f in fingers)
    else:
        have_surface = False
    if have_surface:
        gaps = np.column_stack([distances[:, labels == f].min(axis=1) for f in fingers])
        method = 'source_digit_surface_to_convex_object'
    elif 'hull_equations' in geometry:
        # Older measurements can lack the original hand surface. The hull plane
        # value is a conservative distance for outside landmarks near a corner.
        local = (chains - poses[:, None, None, :3, 3]) @ poses[:, None, :3, :3]
        values = hull_plane_distance(local.reshape(-1, 3), np.asarray(geometry['hull_equations']))
        values = np.where(np.isfinite(values), values, np.inf)
        gaps = np.maximum(values.reshape(chains.shape[:-1]).min(axis=2), 0.)
        gaps[~np.isfinite(gaps)] = np.nan
        method = 'human_landmarks_to_object_support_planes'
    else:
        # Minimal legacy callers can supply only binary source contact labels.
        return (~marked).astype(float), np.full(marked.shape, np.nan), 'source_contact_mask_only'

    weights = np.zeros_like(gaps)
    for slot in range(len(fingers)):
        usable_lengths = lengths[:, slot][np.isfinite(lengths[:, slot]) & (lengths[:, slot] > 1e-6)]
        if usable_lengths.size:
            width = FADE_FINGER_LENGTHS * np.median(usable_lengths)
            u = np.clip((np.nan_to_num(gaps[:, slot]) - contact_distance_m) / width, 0., 1.)
            weights[:, slot] = u * u * (3. - 2. * u)
    weights[marked] = 0.
    return weights, gaps, method
