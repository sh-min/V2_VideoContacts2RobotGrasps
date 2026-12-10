"""Bind one flexion-facing material point to each selected native distal link."""
from dataclasses import dataclass
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from grasp_retargeting.native_hands import NativeHand
from ..files import digest


@dataclass(frozen=True)
class PadBinding:
    hand: NativeHand
    finger_names: tuple
    body_names: tuple
    body_ids: np.ndarray
    points_body: np.ndarray
    normals_body: np.ndarray
    interiors_body: np.ndarray
    geom_ids: np.ndarray
    centers_geom: np.ndarray


def in_pad_neighborhood(points, center, axis, interior, radius_m):
    """Select samples near the pad center on its flexion-facing side."""
    from_interior = points - interior
    return ((np.linalg.norm(points - center, axis=1) <= radius_m)
            & ((from_interior @ axis) > .5 * np.linalg.norm(from_interior, axis=1)))


def _geom_rotation(model, geom):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, model.geom_quat[geom])
    return matrix.reshape(3, 3)


def _mesh_face(model, geom):
    body = model.geom_bodyid[geom]
    joint = model.body_jntadr[body]
    if (model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH or model.body_jntnum[body] != 1
            or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE or model.jnt_range[joint, 1] <= 0):
        raise ValueError("Expected a native mesh pad attached to a flexing distal joint")
    mesh = model.geom_dataid[geom]
    start = model.mesh_vertadr[mesh]
    vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]].astype(float)
    vertices = vertices @ _geom_rotation(model, geom).T + model.geom_pos[geom]
    hull = ConvexHull(vertices)
    center = vertices[hull.vertices].mean(axis=0)
    normal = np.cross(model.jnt_axis[joint], center - model.jnt_pos[joint])
    length = np.linalg.norm(normal)
    if length < 1e-10:
        raise ValueError("Cannot resolve a flexion-facing pad")
    normal /= length
    planes = hull.equations
    scale = planes[:, :3] @ normal
    front = scale > 1e-10
    distance = np.min(-(planes[front, :3] @ center + planes[front, 3]) / scale[front])
    return center + distance * normal, normal, center


def _jaw_face(model, data, geoms, opposite):
    """Choose the point on the inner silicone faces closest to their shared midpoint."""
    faces = []
    for geom in geoms:
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_BOX:
            raise ValueError("Expected native silicone pad boxes")
        rot = data.geom_xmat[geom].reshape(3, 3)
        toward = rot.T @ (opposite - data.geom_xpos[geom])
        axis = int(np.argmax(np.abs(toward)))
        direction = np.eye(3)[axis] * np.sign(toward[axis])
        center = data.geom_xpos[geom] + rot @ (model.geom_size[geom] * direction)
        faces.append((geom, rot, axis, direction, center))
    mean = np.mean([face[-1] for face in faces], axis=0)
    points, normals = [], []
    for geom, rot, axis, direction, center in faces:
        local = np.clip(rot.T @ (mean - data.geom_xpos[geom]), -model.geom_size[geom], model.geom_size[geom])
        local[axis] = direction[axis] * model.geom_size[geom, axis]
        points.append(data.geom_xpos[geom] + rot @ local)
        normals.append(rot @ direction)
    nearest = np.argmin(np.linalg.norm(points - mean, axis=1))
    body = model.geom_bodyid[geoms[nearest]]
    rot = data.xmat[body].reshape(3, 3)
    interior = rot.T @ (data.geom_xpos[geoms].mean(axis=0) - data.xpos[body])
    return rot.T @ (points[nearest] - data.xpos[body]), rot.T @ normals[nearest], interior


def bind_pads(hand, fingers=None):
    """Bind named digits of the pinned CGR model. The caller's order is preserved."""
    model = hand.model
    groups = {g["id"]: g for g in hand.entry["finger_groups"]}
    names = tuple(groups if fingers is None else fingers)
    if not 2 <= len(names) <= 5 or len(set(names)) != len(names) or not set(names) <= groups.keys():
        raise ValueError("Expected two to five distinct native finger names")
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    geoms, bodies, points, normals, interiors = [], [], [], [], []
    for name in names:
        if hand.name == "robotiq_2f85":
            ids = [model.geom(f"{name}_pad{i}").id for i in (1, 2)]
            other = next(g for g in groups if g != name)
            other_ids = [model.geom(f"{other}_pad{i}").id for i in (1, 2)]
            point, normal, interior = _jaw_face(model, data, ids, data.geom_xpos[other_ids].mean(axis=0))
            geom = ids[0]
        else:
            if hand.name == "shadow_dexee":
                geom = model.geom(f"{name}/distal_geom_tip_col").id
            elif hand.name == "leap_hand":
                geom = model.geom(f"{name}_tip").id
            else:
                body = model.body(groups[name]["tip_body"]).id
                geom, = [g for g in groups[name]["collision_geom_ids"] if model.geom_bodyid[g] == body]
            point, normal, interior = _mesh_face(model, geom)
        geoms.append(geom)
        bodies.append(model.geom_bodyid[geom])
        points.append(point)
        normals.append(normal)
        interiors.append(interior)
    local = np.array([_geom_rotation(model, geom).T @ (point - model.geom_pos[geom])
                      for geom, point in zip(geoms, points)])
    return PadBinding(hand, names, tuple(model.body(int(b)).name for b in bodies),
                      np.array(bodies), np.stack(points), np.stack(normals), np.stack(interiors), np.array(geoms), local)


def fingertip_trajectory(run):
    run = Path(run)
    with np.load(run / "geometry.npz", allow_pickle=False) as obj, np.load(run / "trajectory.npz", allow_pickle=False) as traj:
        frames, valid = traj["source_frame_ids"], traj["valid"]
        hand = NativeHand(str(traj["embodiment"]))
        source = json.loads((run / "native_model.json").read_text())
        if (source["id"] != hand.name or source["source"]["model_sha256"] != hand.entry["source"]["model_sha256"]
                or str(traj["source_revision"]) != hand.entry["source"]["revision"]
                or list(traj["joint_names"]) != hand.joint_names or not np.array_equal(frames, obj["source_frame_ids"])
                or frames.ndim != 1 or frames.dtype.kind not in "iu" or np.any(np.diff(frames.astype(np.int64)) <= 0)
                or valid.dtype.kind != "b" or valid.shape != frames.shape):
            raise ValueError("Video, native model, joint order or source frame IDs disagree")
        q, obj_pose, wrist = traj["qpos"], obj["object_pose_cv"], traj["root_pose_cv"]
        if (q.shape != (len(frames), hand.model.nq) or obj_pose.shape != (len(frames), 4, 4)
                or wrist.shape != obj_pose.shape or not np.isfinite(q[valid]).all()):
            raise ValueError("Incomplete time-aligned video kinematics")
        binding = bind_pads(hand)
        centers = np.full((len(frames), len(binding.finger_names), 3), np.nan)
        normals = np.full_like(centers, np.nan)
        interiors = np.full_like(centers, np.nan)
        bodies = binding.body_ids
        for t in np.flatnonzero(valid):
            hand.set_qpos(q[t])
            rot = hand.data.xmat[bodies].reshape(-1, 3, 3)
            local = hand.data.xpos[bodies] + np.einsum("nij,nj->ni", rot, binding.points_body)
            transform = np.linalg.solve(obj_pose[t], wrist[t])
            centers[t] = local @ transform[:3, :3].T + transform[:3, 3]
            inner = hand.data.xpos[bodies] + np.einsum("nij,nj->ni", rot, binding.interiors_body)
            interiors[t] = inner @ transform[:3, :3].T + transform[:3, 3]
            normals[t] = np.einsum("nij,nj->ni", rot, binding.normals_body) @ transform[:3, :3].T
        if not np.isfinite(centers[valid]).all() or not np.allclose(np.linalg.norm(normals[valid], axis=-1), 1., atol=1e-5):
            raise ValueError("Invalid recorded pose or fingertip direction")
    return dict(hand=hand.name, finger_names=binding.finger_names, source_frame_ids=frames, valid=valid,
                pad_centers_object_m=centers, pad_interiors_object_m=interiors, pad_normals_object=normals, pad_points_body_m=binding.points_body,
                pad_body_names=binding.body_names, geometry_sha256=digest(run / "geometry.npz"),
                trajectory_sha256=digest(run / "trajectory.npz"), model_sha256=source["source"]["model_sha256"])
