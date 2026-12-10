"""Measure Stage 1 wrist orientation in camera coordinates and calibrated gravity."""

import numpy as np


def _rigid(value, name):
    pose = np.asarray(value, dtype=float)
    if pose.shape[-2:] != (4, 4) or not np.isfinite(pose).all():
        raise ValueError(f"{name} must contain finite 4x4 rigid transforms")
    r = pose[..., :3, :3]
    if (not np.allclose(pose[..., 3, :], [0, 0, 0, 1], atol=1e-5, rtol=0)
            or not np.allclose(r.swapaxes(-1, -2) @ r, np.eye(3), atol=1e-4, rtol=0)
            or not np.allclose(np.linalg.det(r), 1., atol=1e-4, rtol=0)):
        raise ValueError(f"{name} must contain proper rigid transforms")
    return r


def _unit(value, name):
    length = np.linalg.norm(value, axis=-1, keepdims=True)
    if not np.isfinite(length).all() or np.any(length < 1e-9):
        raise ValueError(f"{name} must have finite nonzero direction")
    return value / length


def world_up_in_camera(up_file, camera_from_dataset, object_pose_cv):
    """Express physical up for every camera frame. All poses map column vectors.

    The NPY holds either up in dataset-world coordinates, or the first supplied
    frame's object-to-gravity-level-world pose (+Z up). The latter is combined
    with object-to-camera at that frame only. Subsequent camera motion comes
    from dataset-world-to-camera extrinsics independently of object motion.
    One static camera extrinsic or one transform per frame is accepted.
    """
    object_r = _rigid(object_pose_cv, "object_pose_cv")
    if object_r.ndim != 3 or len(object_r) == 0:
        raise ValueError("object_pose_cv must contain at least one frame")
    camera_r = _rigid(camera_from_dataset, "camera_from_dataset")
    if camera_r.ndim == 2:
        camera_r = np.broadcast_to(camera_r, object_r.shape)
    if camera_r.shape != object_r.shape:
        raise ValueError("camera_from_dataset must be static or match the object frame count")
    up = np.load(up_file, allow_pickle=False)
    if up.shape == (4, 4):
        level_r = _rigid(up, "first-frame object-to-level-world pose")
        first_camera_up = object_r[0] @ level_r[2, :]
        dataset_up = camera_r[0].T @ first_camera_up
    elif up.shape == (3,):
        dataset_up = up
    else:
        raise ValueError("up calibration must be a dataset-world vector (3,) or object-to-level-world pose (4,4)")
    return _unit(camera_r @ _unit(dataset_up, "dataset-world up"), "camera up")


def _summary(values):
    return dict(min=float(values.min()), median=float(np.median(values)), max=float(values.max()))


def _angle(a, b):
    return np.rad2deg(np.arccos(np.clip(np.sum(a * b, axis=1), -1., 1.)))


def wrist_metrics(human_wrists_cv, human_tip_centers_cv, robot_mounts_cv, robot_tip_centers_cv,
                  object_centers_cv, *, up_cv=None, reference_directions_cv=None, intrinsics=None,
                  frame_ids=None, example_frame=100, human_knuckle_centers_cv=None,
                  robot_knuckle_centers_cv=None):
    """Audit fitted physical geometry, relative to tip→wrist or tip→mount guides.

    Pass matching (T,3) points in metres, the actual fitted robot tip centroid,
    and optional calibrated up (T,3) and intrinsics (3,3) or (T,3,3).
    If supplied, pass both finger-base centroids in (T,3) for the assigned
    fingers. Their pixel offsets relative to their own tip centroid describe
    the visible finger posture separately from where the mount is attached.
    Pixel v increases down, whereas calibrated physical height increases up.
    Angles exceeding 90° by more than numeric tolerance count as inversions.
    """
    points = {k: np.asarray(v, dtype=float) for k, v in (
        ("human_wrist", human_wrists_cv), ("human_tip_center", human_tip_centers_cv),
        ("robot_mount", robot_mounts_cv), ("robot_tip_center", robot_tip_centers_cv),
        ("object_center", object_centers_cv))}
    if (human_knuckle_centers_cv is None) != (robot_knuckle_centers_cv is None):
        raise ValueError("Pass both human and robot knuckle centers together")
    if human_knuckle_centers_cv is not None:
        points["human_knuckle_center"] = np.asarray(human_knuckle_centers_cv, dtype=float)
        points["robot_knuckle_center"] = np.asarray(robot_knuckle_centers_cv, dtype=float)
    shape = points["human_wrist"].shape
    if len(shape) != 2 or shape[1] != 3 or not shape[0]:
        raise ValueError("camera points must have shape (T,3) with at least one frame")
    for name, point in points.items():
        if point.shape != shape or not np.isfinite(point).all():
            raise ValueError(f"{name} must be finite and share frame count and shape {shape}")
    n = shape[0]
    ids = np.arange(n) if frame_ids is None else np.asarray(frame_ids)
    if ids.shape != (n,) or ids.dtype.kind not in 'iu' or len(np.unique(ids)) != n:
        raise ValueError("frame_ids must contain a unique integer for each frame")
    human_span = points["human_wrist"] - points["human_tip_center"]
    robot_span = points["robot_mount"] - points["robot_tip_center"]
    human = _unit(human_span, "human tip-to-wrist")
    robot = _unit(robot_span, "robot tip-to-mount")
    reference = human if reference_directions_cv is None else np.asarray(reference_directions_cv, dtype=float)
    if reference.shape != shape:
        raise ValueError("reference_directions_cv must have a direction per frame")
    angle = _angle(robot, _unit(reference, "reference"))
    anatomical_angle = _angle(robot, human)
    inversion = 90. + 1e-8
    height_tol = 1e-6
    worst = int(np.argmax(angle))
    report = dict(frame_count=n, thresholds=dict(inversion_above_deg=inversion, height_tolerance_m=height_tol),
                  reference_angle_deg=_summary(angle), reference_inverted_frames=int(np.sum(angle > inversion)),
                  anatomical_angle_deg=_summary(anatomical_angle),
                  anatomical_inverted_frames=int(np.sum(anatomical_angle > inversion)),
                  worst_reference_frame=int(ids[worst]))
    examples = sorted({worst, *np.flatnonzero(ids == example_frame)})
    snapshots = {i: dict(source_frame=int(ids[i]), reference_angle_deg=float(angle[i]),
                         anatomical_angle_deg=float(anatomical_angle[i])) for i in examples}
    if up_cv is not None:
        up = np.asarray(up_cv, dtype=float)
        if up.shape != shape:
            raise ValueError("up_cv must have a calibrated up direction per frame")
        up = _unit(up, "calibrated camera up")
        report["heights_m"] = {}
        for key, span in (("human_wrist_minus_tips", human_span), ("robot_mount_minus_tips", robot_span),
                          ("human_wrist_minus_object", points["human_wrist"] - points["object_center"]),
                          ("robot_mount_minus_object", points["robot_mount"] - points["object_center"])):
            h = np.sum(span * up, axis=1)
            report["heights_m"][key] = dict(**_summary(h), above_frames=int(np.sum(h > height_tol)),
                                           below_frames=int(np.sum(h < -height_tol)))
            for i, snapshot in snapshots.items():
                snapshot[key + "_m"] = float(h[i])
    if intrinsics is not None:
        k = np.asarray(intrinsics, dtype=float)
        if k.shape == (3, 3):
            k = np.broadcast_to(k, (n, 3, 3))
        if (k.shape != (n, 3, 3) or not np.isfinite(k).all() or np.any(k[:, [0, 1], [0, 1]] <= 0)
                or not np.allclose(k[:, 2], [0, 0, 1], atol=1e-7, rtol=0)):
            raise ValueError("intrinsics must be calibrated pinhole camera matrices")
        uv = {}
        for name, point in points.items():
            projected = np.einsum('tij,tj->ti', k, point)
            depth = projected[:, 2:3]
            uv[name] = np.divide(projected[:, :2], depth, out=np.full((n, 2), np.nan), where=depth > 0)
        for i, snapshot in snapshots.items():
            snapshot["image_uv_px"] = {name: pos[i].tolist() if np.isfinite(pos[i]).all() else None
                                       for name, pos in uv.items()}
        report["image_v_offsets_px"] = {}
        pairs = [("human_wrist", "object_center", "human_wrist_minus_object_v_px"),
                 ("robot_mount", "object_center", "robot_mount_minus_object_v_px")]
        if "human_knuckle_center" in points:
            pairs.extend((f"{who}_knuckle_center", f"{who}_tip_center", f"{who}_knuckles_minus_tips_v_px")
                         for who in ("human", "robot"))
        pixel_tol = 1e-6
        report["thresholds"]["image_v_tolerance_px"] = pixel_tol
        for base, target, key in pairs:
            offset = uv[base][:, 1] - uv[target][:, 1]
            valid_offsets = offset[np.isfinite(offset)]
            report["image_v_offsets_px"][key] = dict(
                projected_frames=len(valid_offsets),
                screen_above_frames=int(np.sum(valid_offsets < -pixel_tol)),
                screen_below_frames=int(np.sum(valid_offsets > pixel_tol)),
                signed_px=_summary(valid_offsets) if len(valid_offsets) else None)
            for i, snapshot in snapshots.items():
                snapshot[key] = float(offset[i]) if np.isfinite(offset[i]) else None
    report["examples"] = list(snapshots.values())
    return report
