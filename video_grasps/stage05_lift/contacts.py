"""Measure the real resultant contact of each compound fingertip pad."""

from dataclasses import dataclass

import mujoco
import numpy as np


def collision_ids(model, primary):
    """All collision parts of the same free body, excluding its visual mesh."""
    body = int(model.geom_bodyid[primary])
    start = model.body_geomadr[body]
    parts = [i for i in range(start, start + model.body_geomnum[body])
             if i != primary and model.geom(i).name.startswith('object_collision_')]
    return (primary, *parts)


@dataclass(frozen=True)
class PadContactReading:
    forces: np.ndarray
    loads: np.ndarray
    errors: np.ndarray
    centers: list[list[float] | None]
    inward_normals: np.ndarray
    wrench: np.ndarray
    tip_table: np.ndarray
    tip_tip: np.ndarray
    table_force: float
    active_contacts: np.ndarray
    pressure_spread_m: np.ndarray
    precise_loads: np.ndarray
    standard_loads: np.ndarray
    precise_upward: float
    standard_upward: float
    cap_records: list[list[dict]]


def measure_pad_contacts(model, data, object_geom, table_geom, tip_geom_to_slot, anchors, *,
                         precision_m, standard_m, parts=None, torsional=False):
    """Match pressure centers to fixed anchors and sum physical contact forces."""
    anchors = np.asarray(anchors, dtype=float)
    if (anchors.ndim != 2 or anchors.shape[1] != 3 or not np.isfinite(anchors).all()
            or not np.isfinite([precision_m, standard_m]).all() or not 0. < precision_m <= standard_m):
        raise ValueError('Expected finite object anchors and ordered positive contact tolerances')
    count = len(anchors)
    com = data.xipos[model.geom_bodyid[object_geom]]
    if parts is None:
        parts = (object_geom,)
    forces = np.zeros((count, 3))
    loads = np.zeros(count)
    normal_sums = np.zeros((count, 3))
    wrench = np.zeros(6)
    tip_table, tip_tip = np.zeros(count), np.zeros(count)
    table_force = 0.
    cap_records = [[] for _ in anchors]
    local = np.empty(6)
    for i, contact in enumerate(data.contact[:data.ncon]):
        a, b = int(contact.geom1), int(contact.geom2)
        slot_a, slot_b = tip_geom_to_slot.get(a), tip_geom_to_slot.get(b)
        if a in parts or b in parts:
            a_is_object = a in parts
            other = b if a_is_object else a
            slot = slot_b if a_is_object else slot_a
            if other != table_geom and slot is None:
                continue
            mujoco.mj_contactForce(model, data, i, local)
            normal_load = max(0., float(local[0]))
            if other == table_geom:
                table_force += normal_load
            elif normal_load > 0.:
                if contact.dim != (4 if torsional else 3):
                    raise ValueError('Unexpected pad-object friction dimension')
                # MuJoCo returns force on geom2 in the solver contact frame.
                frame = contact.frame.reshape(3, 3)
                sign = -1. if a_is_object else 1.
                inward = sign * frame[0]
                force = sign * (local[:3] @ frame)
                position = np.asarray(contact.pos)
                forces[slot] += force
                loads[slot] += normal_load
                normal_sums[slot] += normal_load * inward
                wrench[:3] += force
                wrench[3:] += np.cross(position - com, force)
                if torsional:
                    wrench[3:] += sign * local[3] * frame[0]
                cap_records[slot].append(dict(geom_id=other, position_world_m=position.tolist(),
                                              inward_normal_world=inward.tolist(), normal_load_n=normal_load,
                                              force_on_object_world_n=force.tolist()))
        elif slot_a is not None and slot_b is not None and slot_a != slot_b:
            mujoco.mj_contactForce(model, data, i, local)
            tip_tip[[slot_a, slot_b]] += max(0., float(local[0]))
        elif table_geom in (a, b):
            slot = slot_b if a == table_geom else slot_a
            if slot is not None:
                mujoco.mj_contactForce(model, data, i, local)
                tip_table[slot] += max(0., float(local[0]))

    centers = [None] * count
    errors = np.full(count, np.inf)
    spread = np.zeros(count)
    active_contacts = np.zeros(count, dtype=int)
    for slot, records in enumerate(cap_records):
        if not records:
            continue
        positions = np.asarray([r['position_world_m'] for r in records])
        weights = np.asarray([r['normal_load_n'] for r in records])
        center = np.average(positions, axis=0, weights=weights)
        centers[slot] = center.tolist()
        errors[slot] = np.linalg.norm(center - anchors[slot])
        spread[slot] = np.linalg.norm(positions - center, axis=1).max()
        active_contacts[slot] = len({r['geom_id'] for r in records})

    normal_lengths = np.linalg.norm(normal_sums, axis=1, keepdims=True)
    inward = np.divide(normal_sums, normal_lengths, where=normal_lengths > 0., out=np.zeros_like(normal_sums))
    precise, standard = errors <= precision_m, errors <= standard_m
    return PadContactReading(forces=forces, loads=loads, errors=errors, centers=centers, inward_normals=inward,
                             wrench=wrench, tip_table=tip_table, tip_tip=tip_tip, table_force=table_force,
                             active_contacts=active_contacts, pressure_spread_m=spread,
                             precise_loads=np.where(precise, loads, 0.), standard_loads=np.where(standard, loads, 0.),
                             precise_upward=float(forces[precise, 2].sum()),
                             standard_upward=float(forces[standard, 2].sum()), cap_records=cap_records)
