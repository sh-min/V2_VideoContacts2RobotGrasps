"""DexEE wrist orientation from the physical mount and ordered MANO landmarks."""

import numpy as np


FIT_VERSION = 5
HACO_FIT_VERSION = 6
PALM_GUIDE = "human-palm"
WRIST_GUIDES = (PALM_GUIDE,)

# Vectors are in metres. A width must have a resolvable transverse component
# both relative to its own length and relative to the size of the hand.
_MIN_LENGTH = 1e-8
_MIN_TRANSVERSE_FRACTION = 0.1
_MIN_HAND_FRACTION = 0.01


def _points(value, shape, name):
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return array


def _direction(vector, name):
    length = np.linalg.norm(vector)
    if length <= _MIN_LENGTH:
        raise ValueError(f"Degenerate {name} direction")
    return vector / length


def _transverse(width, forward, hand_length):
    across = width - forward * (forward @ width)
    length = np.linalg.norm(across)
    threshold = max(_MIN_LENGTH, _MIN_HAND_FRACTION * hand_length,
                    _MIN_TRANSVERSE_FRACTION * np.linalg.norm(width))
    return across / length if length > threshold else None


def _mano_across(joints, forward):
    # Index, middle, ring and little proximal knuckles (MCPs). Their order
    # supplies the sign of roll even when the fingertips curl or cross.
    index, middle, ring, little = joints[[5, 9, 13, 17]]
    hand_length = np.linalg.norm(joints - joints[0], axis=1).max()
    across = _transverse(index - middle, forward, hand_length)
    if across is not None:
        return across

    # When the matched knuckles project to the same position, widen the
    # baseline on the same side of the palm. Never pick an arbitrary CV axis.
    ring_span = _transverse(index - ring, forward, hand_length)
    little_span = _transverse(index - little, forward, hand_length)
    if ring_span is not None and little_span is not None and ring_span @ little_span <= 0:
        raise ValueError("Ambiguous MANO roll: projected MCP spans disagree")
    across = ring_span if ring_span is not None else little_span
    if across is None:
        raise ValueError("Ambiguous MANO roll: no transverse MCP span")
    return across


def _registered_pose(native_forward, native_width, native_length, native_center, camera_forward, joints):
    native_across = _transverse(native_width, native_forward, native_length)
    if native_across is None:
        raise ValueError("Ambiguous DexEE roll: no transverse F1/F2 span")
    camera_across = _mano_across(joints, camera_forward)
    native_basis = np.column_stack((native_across, np.cross(native_forward, native_across), native_forward))
    camera_basis = np.column_stack((camera_across, np.cross(camera_forward, camera_across), camera_forward))
    pose = np.eye(4)
    pose[:3, :3] = camera_basis @ native_basis.T
    pose[:3, 3] = joints[[4, 8, 12]].mean(axis=0) - pose[:3, :3] @ native_center
    return pose


def _wrist_palm_bisector(wrist_direction, palm_direction):
    combined = wrist_direction + palm_direction
    length = np.linalg.norm(combined)
    if length < _MIN_TRANSVERSE_FRACTION:
        raise ValueError("Ambiguous wrist/palm guide: opposing wrist and knuckle directions")
    return combined / length


def palm_wrist_pose(tips_native, mount_native, knuckles_native, joints_cv):
    """Register the native mount and palm to the demonstrated wrist and palm.

    In each hand the approach axis bisects two unit rays ending at the
    assigned three-tip centroid. One starts at the wrist, the other at the
    midpoint of the adjacent index/middle knuckles (DexEE F1/F2). Equal angular
    weighting avoids letting the length of the DexEE housing dominate.
    The ordered span of the two knuckles fixes roll. The opposed thumb
    contributes to the contact centroid, while the two adjacent fingers
    describe the palm. The tip argument accepts either neutral or articulated
    F0/F1/F2 positions. All positions are in physical 3-D coordinates.
    """
    tips = _points(tips_native, (3, 3), "DexEE F0/F1/F2 tips")
    knuckles = _points(knuckles_native, (3, 3), "DexEE F0/F1/F2 knuckles")
    mount = _points(mount_native, (3,), "DexEE mount")
    joints = _points(joints_cv, (21, 3), "MANO camera joints")
    native_center = tips.mean(axis=0)
    target_center = joints[[4, 8, 12]].mean(axis=0)
    native_wrist = _direction(native_center - mount, "DexEE mount-to-tip")
    native_palm = _direction(native_center - knuckles[1:].mean(axis=0), "DexEE knuckle-to-tip")
    camera_wrist = _direction(target_center - joints[0], "MANO wrist-to-tip")
    camera_palm = _direction(target_center - joints[[5, 9]].mean(axis=0), "MANO knuckle-to-tip")
    pose = _registered_pose(_wrist_palm_bisector(native_wrist, native_palm), knuckles[1] - knuckles[2],
                            np.linalg.norm(native_center - mount), native_center,
                            _wrist_palm_bisector(camera_wrist, camera_palm), joints)
    rotation = pose[:3, :3]
    if (rotation @ native_wrist) @ camera_wrist <= 0 or (rotation @ native_palm) @ camera_palm <= 0:
        raise ValueError("Ambiguous wrist/palm guide: directed landmarks fall on opposite sides")
    return pose
