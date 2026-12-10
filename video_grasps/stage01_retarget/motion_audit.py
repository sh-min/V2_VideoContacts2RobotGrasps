"""Measure inter-frame wrist, joint and fingertip motion in separate frames of reference."""

import numpy as np
from scipy.spatial.transform import Rotation

from .audit import _rigid


def _summary(steps, frame_ids):
    if not steps.size:
        return dict(median=None, p95=None, max=None, worst=None)
    row = np.unravel_index(np.argmax(steps), steps.shape)[0]
    return dict(median=float(np.median(steps)), p95=float(np.percentile(steps, 95)),
                max=float(steps.max()), worst=dict(from_frame=int(frame_ids[row]), to_frame=int(frame_ids[row+1])))


def trajectory_motion(camera_from_dataset, roots_cv, qpos_rad, tip_positions_native_m, source_frame_ids, fps):
    """Summarize magnitudes between adjacent saved poses, per original video frame.

    The wrist statistic uses rotations in the dataset world. The joint statistic
    takes the largest absolute joint change at each transition before computing
    percentiles. The tip statistic pools individual Euclidean tip displacements
    in native hand coordinates across fingers and transitions. With frame gaps,
    values are endpoint changes divided by the elapsed number of source frames.
    All indices in the worst-transition records follow the supplied channel order.
    """
    ids = np.asarray(source_frame_ids)
    if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or not len(ids) or (ids < 0).any()
            or (ids[1:] <= ids[:-1]).any()):
        raise ValueError('source_frame_ids must be a nonempty, increasing sequence of nonnegative integers')
    n = len(ids)
    fps = float(fps)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('fps must be finite and positive')
    camera = _rigid(camera_from_dataset, 'camera_from_dataset')
    roots = _rigid(roots_cv, 'roots_cv')
    if camera.shape not in ((3, 3), (n, 3, 3)) or roots.shape != (n, 3, 3):
        raise ValueError('Camera transforms must be static or match the root and frame counts')
    joints = np.asarray(qpos_rad, dtype=float)
    tips = np.asarray(tip_positions_native_m, dtype=float)
    if joints.ndim != 2 or joints.shape[0] != n or not joints.shape[1] or not np.isfinite(joints).all():
        raise ValueError('qpos_rad must be finite and have shape (frames, joints)')
    if (tips.ndim != 3 or tips.shape[0] != n or tips.shape[-1] != 3 or not tips.shape[1]
            or not np.isfinite(tips).all()):
        raise ValueError('tip_positions_native_m must be finite and have shape (frames, fingers, 3)')

    gaps = np.diff(ids).astype(float)
    world = camera.swapaxes(-1, -2) @ roots
    relative = world[:-1].swapaxes(-1, -2) @ world[1:]
    wrist_steps = (np.rad2deg(Rotation.from_matrix(relative).magnitude()) / gaps
                   if gaps.size else np.empty(0))
    joint_steps = np.rad2deg(np.abs(np.diff(joints, axis=0))) / gaps[:, None]
    tip_steps = 1000 * np.linalg.norm(np.diff(tips, axis=0), axis=-1) / gaps[:, None]

    wrist = _summary(wrist_steps, ids)
    joint = _summary(joint_steps.max(axis=1), ids)
    fingertips = _summary(tip_steps, ids)
    if gaps.size:
        joint['worst']['joint_index'] = int(np.unravel_index(np.argmax(joint_steps), joint_steps.shape)[1])
        fingertips['worst']['finger_index'] = int(np.unravel_index(np.argmax(tip_steps), tip_steps.shape)[1])
    return dict(frame_count=n, transition_count=len(gaps), source_fps=fps,
                world_wrist_rotation_deg_per_source_frame=wrist, max_joint_change_deg_per_source_frame=joint,
                local_tip_travel_mm_per_source_frame=fingertips)
