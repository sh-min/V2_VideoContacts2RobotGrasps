"""Native contact layout and articulated-hand constraint measurements."""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from ..kinematics import verify_native_dimensions

HINGE_TOLERANCE_RAD = np.deg2rad(1.)
SLIDE_TOLERANCE_M = .00025
PENETRATION_TOLERANCE_M = .001


def _pose(value):
    pose = np.asarray(value, dtype=float)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], [0, 0, 0, 1]) or
            not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5) or
            not np.isclose(np.linalg.det(pose[:3, :3]), 1., atol=1e-5)):
        raise ValueError('Expected a finite SE(3) pose')
    return pose


def _norm_limit(v, limit):
    return v * min(1., limit / max(np.linalg.norm(v), 1e-12))


def _kinematic_limits(qpos, lo, hi, limited, tolerance, depths):
    excess = np.where(limited, np.maximum.reduce((lo-qpos, qpos-hi, np.zeros_like(qpos))), 0.)
    valid = np.all(excess <= tolerance) and np.max(depths[:2]) <= PENETRATION_TOLERANCE_M
    return excess, bool(valid)


def _equality_limits(model):
    """Interpret the native loop-closure and mimic equations in their physical units."""
    specs = []
    for i, kind in enumerate(model.eq_type):
        a, b = model.eq_obj1id[i], model.eq_obj2id[i]
        if kind == mujoco.mjtEq.mjEQ_CONNECT:
            unit, tol, n = 'm', PENETRATION_TOLERANCE_M, 3
            endpoints = [model.body(a).name, model.body(b).name]
        elif kind == mujoco.mjtEq.mjEQ_JOINT:
            hinge = model.jnt_type[a] == mujoco.mjtJoint.mjJNT_HINGE
            unit, tol, n = ('rad', HINGE_TOLERANCE_RAD, 1) if hinge else ('m', SLIDE_TOLERANCE_M, 1)
            endpoints = [model.joint(a).name, model.joint(b).name if b >= 0 else None]
        elif kind == mujoco.mjtEq.mjEQ_TENDON:
            unit, tol, n = 'm', PENETRATION_TOLERANCE_M, 1
            endpoints = [model.tendon(a).name, model.tendon(b).name if b >= 0 else None]
        else:
            raise ValueError(f'Unsupported units for native equality type {mujoco.mjtEq(kind).name}')
        specs.append(dict(index=i, type=mujoco.mjtEq(kind).name, name=model.equality(i).name or None,
                          endpoints=endpoints, unit=unit, tolerance=float(tol), components=n))
    return specs


def _equality_residuals(data, rows, dimensions, tolerances):
    ids, values = data.efc_id[rows], data.efc_pos[rows]
    counts = np.bincount(ids, minlength=len(dimensions))
    residual = np.sqrt(np.bincount(ids, weights=values ** 2, minlength=len(dimensions)))
    valid = np.array_equal(counts, dimensions) and np.all(residual <= tolerances)
    return residual, bool(valid)


def quat_wxyz(matrix):
    return Rotation.from_matrix(matrix).as_quat()[[3, 0, 1, 2]]


def rotation_error(target, actual):
    """World-frame Log(R_target R_actual^T), radians; invariant to quaternion sign."""
    return Rotation.from_matrix(target @ actual.T).as_rotvec()


def guarded_pad_name(body_name, offset):
    return f"{body_name}/guarded_native_pad_{offset}"


def native_contact_layout(model, binding):
    """Bind the same physical pad colliders after composing the native hand into the tabletop scene."""
    hand, native = binding.hand, binding.hand.model
    verify_native_dimensions(model, hand.entry)
    root, obj = model.body("robot_root").id, model.body("object").id
    collision, table = model.geom("object_collision").id, model.geom("support_surface").id
    hands = set(np.flatnonzero(model.body_rootid[model.geom_bodyid] == root))
    if model.geom_bodyid[collision] != obj or model.geom_bodyid[table] != 0:
        raise ValueError("Expected the original object collider and static table")
    pads = {}
    for i, (finger, body_name, gid) in enumerate(zip(binding.finger_names, binding.body_names, binding.geom_ids)):
        source_ids = ([native.geom(f"{finger}_pad{n}").id for n in (1, 2)] if hand.name == "robotiq_2f85" else [gid])
        body = model.body(body_name).id
        source_body = native.body(body_name).id
        for old in source_ids:
            # Unnamed native meshes retain their order within the same link.
            offset = int(old - native.body_geomadr[source_body])
            if not 0 <= offset < model.body_geomnum[body]:
                raise ValueError(f"Missing native pad geometry on {body_name}")
            new = int(model.body_geomadr[body] + offset)
            old_name, new_name = native.geom(int(old)).name, model.geom(new).name
            same_name = new_name == old_name or (not old_name and new_name == guarded_pad_name(body_name, offset))
            if (new not in hands or new in pads or not same_name
                    or model.geom_type[new] != native.geom_type[old]
                    or not np.allclose(model.geom_pos[new], native.geom_pos[old])
                    or not np.allclose(model.geom_size[new], native.geom_size[old])
                    or not np.allclose(model.geom_quat[new], native.geom_quat[old])):
                raise ValueError(f"Pad geometry changed for {finger}")
            pads[new] = i
    return root, obj, collision, table, hands, pads


def _contacts(model, data, object_geom, table, hands, pads, anchors, tolerance, *, parts=None):
    if parts is None:
        parts = (object_geom,)
    matched = np.zeros(len(anchors))
    table_n = matched_up = hand_table_n = 0.
    table_depth = object_depth = self_depth = 0.
    local = np.empty(6)
    for i, c in enumerate(data.contact[:data.ncon]):
        a, b = int(c.geom1), int(c.geom2)
        if a not in parts and b not in parts:
            if a in hands and b in hands:
                self_depth = max(self_depth, -float(c.dist))
            if (a == table and b in hands) or (b == table and a in hands):
                table_depth = max(table_depth, -float(c.dist))
                mujoco.mj_contactForce(model, data, i, local)
                hand_table_n += max(0., float(local[0]))
            continue
        other = a if b in parts else b
        mujoco.mj_contactForce(model, data, i, local)
        compression = max(0., float(local[0]))
        if other == table:
            table_n += compression
        if other in hands:
            object_depth = max(object_depth, -float(c.dist))
        slot = pads.get(other)
        if compression and slot is not None and np.linalg.norm(c.pos - anchors[slot]) <= tolerance:
            # MuJoCo returns force on geom2, expressed in the row-wise contact frame.
            sign = 1. if b in parts else -1.
            matched[slot] += compression
            matched_up += sign * float(local[:3] @ c.frame.reshape(3, 3)[:, 2])
    return dict(matched=matched, table_n=table_n, matched_up=matched_up, hand_table_n=hand_table_n,
                table_depth=table_depth, object_depth=object_depth, self_depth=self_depth)
