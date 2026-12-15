"""Observe the live dot scene from reset through release of table support."""
import hashlib

import mujoco
import numpy as np
from grasp_retargeting.mesh_geometry import homogeneous

from ..files import save_npz
from .contacts import measure_pad_contacts, collision_ids
from .evidence import LiftCriteria, LiftEvidence


def check_approach_phases(phases):
    sequence = tuple(p for i, p in enumerate(phases) if not i or p != phases[i - 1])
    required = ("settle", "approach", "squeeze", "lift", "hold")
    if tuple(p for p in sequence if p != "weight_transfer") != required or sequence not in (
            required, required[:3] + ("weight_transfer",) + required[3:]):
        raise ValueError("Expected a continuous settle, approach, squeeze, lift and hold")


def object_fingerprint(model, collision, table):
    """Identify the physical fruit/object and support across separately compiled dot and hand scenes."""
    pieces = [_part_fingerprint(model, i, table) for i in collision_ids(model, collision)]
    return pieces[0] if len(pieces) == 1 else hashlib.sha256(''.join(pieces).encode()).hexdigest()


def _part_fingerprint(model, collision, table):
    obj = model.geom_bodyid[collision]
    signature = hashlib.sha256()
    fields = [model.opt.gravity, model.opt.timestep, model.body_mass[obj], model.body_ipos[obj], model.body_inertia[obj],
              model.body_iquat[obj], model.geom_type[[collision, table]], model.geom_pos[[collision, table]],
              model.geom_quat[[collision, table]], model.geom_size[[collision, table]], model.geom_friction[[collision, table]]]
    for prop in ("condim", "solref", "solimp", "priority", "solmix", "margin", "gap"):
        fields.append(getattr(model, f"geom_{prop}")[[collision, table]])
    for i in range(model.npair):
        if {model.pair_geom1[i], model.pair_geom2[i]} == {collision, table}:
            fields.extend(getattr(model, f"pair_{prop}")[i] for prop in
                          ("dim", "friction", "solref", "solreffriction", "solimp", "margin", "gap"))
    if model.geom_type[collision] == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[collision]
        va, fa = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
        fields.extend((model.mesh_vert[va:va + model.mesh_vertnum[mesh]], model.mesh_face[fa:fa + model.mesh_facenum[mesh]]))
    for field in fields:
        array = np.asarray(field, dtype="<f8", order="C")
        signature.update(np.asarray(array.shape, dtype="<i8").tobytes())
        signature.update(array.tobytes())
    return signature.hexdigest()


class DotLiftObserver:
    """Attach to an already initialized, free-object MuJoCo dot scene and call observe at every physics endpoint."""
    def __init__(self, model, data, targets, support_vertices, *, start_mode, pad_points_local_m,
                 criteria=LiftCriteria(), torsional=False):
        self.model, self.data = model, data
        self.criteria = criteria
        if data.time != 0:
            raise ValueError("Initialize the observer at the original episode reset")
        frame_key = "source_frame_ids_per_finger" if "source_frame_ids_per_finger" in targets else "source_frame_id"
        # A standalone DOT test has no robot trajectory. Bind it to its selection report.
        origin_key = "trajectory_sha256" if "trajectory_sha256" in targets else "selection_sha256"
        self.source = {key: np.array(targets[key], copy=True) for key in (
            "hand", "finger_names", frame_key, "geometry_sha256", origin_key, "model_sha256",
            "point_object", "normal_object", "triangle_id", "barycentric")}
        count = len(self.source["finger_names"])
        self.obj = model.body("object").id
        self.collision = model.geom("object_collision").id
        self.parts = collision_ids(model, self.collision)
        self.torsional = torsional
        self.table = model.geom("support_surface").id
        self.source["physical_object_sha256"] = object_fingerprint(model, self.collision, self.table)
        self.tip_bodies = [model.body(f"tip_{i}").id for i in range(count)]
        self.pad_points_local_m = np.array(pad_points_local_m, dtype=float, copy=True)
        if self.pad_points_local_m.shape != (count, 3) or not np.isfinite(self.pad_points_local_m).all():
            raise ValueError("Supply one tracked pad point in each physical probe body frame")
        self.geometry_slots = {int(g): i for i, body in enumerate(self.tip_bodies)
                               for g in np.flatnonzero(model.geom_bodyid == body)}
        disabled = mujoco.mjtDisableBit
        if (model.body_jntnum[self.obj] != 1 or model.jnt_type[model.body_jntadr[self.obj]] != mujoco.mjtJoint.mjJNT_FREE
                or model.geom_bodyid[self.collision] != self.obj or model.body_gravcomp[self.obj] != 0 or model.neq
                or model.opt.disableflags & (disabled.mjDSBL_CONTACT | disabled.mjDSBL_GRAVITY | disabled.mjDSBL_CONSTRAINT)
                or not np.allclose(model.opt.gravity[:2], 0.) or model.opt.gravity[2] >= 0.
                or model.geom_bodyid[self.table] != 0 or not np.allclose(data.geom_xmat[self.table].reshape(3,3)[:,2], [0,0,1])
                or self.source["point_object"].shape != (count, 3) or not np.isfinite(self.source["point_object"]).all()):
            raise ValueError("Expected assigned material sites, a horizontal table and an unconstrained gravity-loaded object")
        self.vertices = np.array(support_vertices, dtype=float, copy=True)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3 or not len(self.vertices) or not np.isfinite(self.vertices).all():
            raise ValueError("Expected object-local support vertices in metres")
        self.pose0 = np.eye(4)
        self.pose0[:3, :3] = data.xmat[self.obj].reshape(3, 3)
        self.pose0[:3, 3] = data.xpos[self.obj]
        self.bottom0 = self._bottom()
        weight = -float(model.opt.gravity[2] * model.body_subtreemass[self.obj])
        self.evidence = LiftEvidence(self.source["finger_names"], weight, model.opt.timestep,
                                     start_mode=start_mode, criteria=criteria)
        self.times, self.phases, self.centers = [], [], []

    def _bottom(self):
        rot = self.data.xmat[self.obj].reshape(3,3)
        return float(np.min(self.vertices @ rot[2]) + self.data.xpos[self.obj, 2] - self.data.geom_xpos[self.table, 2])

    def observe(self, phase):
        m, d, s = self.model, self.data, self.criteria
        if np.any(d.xfrc_applied[self.obj]) or np.any(d.qfrc_applied[m.body_dofadr[self.obj]:m.body_dofadr[self.obj] + 6]):
            raise ValueError("External object forces invalidate a dot lift")
        rot = d.xmat[self.obj].reshape(3, 3)
        anchors = self.source["point_object"] @ rot.T + d.xpos[self.obj]
        reading = measure_pad_contacts(m, d, self.collision, self.table, self.geometry_slots, anchors,
                                      parts=self.parts, torsional=self.torsional,
                                      precision_m=s.contact_tolerance_m, standard_m=s.contact_tolerance_m)
        clean = max(reading.tip_table.max(), reading.tip_tip.max()) < s.contact_threshold_n
        bottom = self._bottom()
        self.evidence.observe(time_s=float(d.time), phase=phase, table_force_n=reading.table_force,
                              matched_loads_n=reading.precise_loads, matched_upward_n=reading.precise_upward,
                              rise_m=bottom - self.bottom0, bottom_clearance_m=bottom, clean_contacts=clean)
        self.times.append(float(d.time))
        self.phases.append(phase)
        pad_rotations = d.xmat[self.tip_bodies].reshape(-1, 3, 3)
        self.centers.append(d.xpos[self.tip_bodies] + np.einsum("nij,nj->ni", pad_rotations, self.pad_points_local_m))
        return reading

    def save_for_robot_hand(self, output, *, initial_wrist_world, initial_native_controls):
        report = self.evidence.report()
        if not report["success"] or report["start_mode"] != "from_approach":
            raise ValueError("Robot-hand replay requires a successful dot lift reached by continuous approach")
        check_approach_phases(self.phases)
        if abs(self.data.time - self.times[-1]) > 1e-8:
            raise ValueError("Observe the last physical state before saving the episode")
        wrist = homogeneous(initial_wrist_world)
        controls = np.asarray(initial_native_controls, dtype=float)
        if controls.ndim != 1 or not len(controls) or not np.isfinite(controls).all():
            raise ValueError("Expected the initial finite native actuator vector")
        save_npz(output, dict(self.source, time_s=self.times, phase=self.phases, fingertip_points_world_m=self.centers,
                              initial_wrist_world=wrist, initial_native_controls=controls,
                              probe_material_points_local_m=self.pad_points_local_m,
                              initial_object_pose_world=self.pose0, support_vertices_object_m=self.vertices,
                              start_mode=report["start_mode"], dot_success=True, **vars(self.criteria)))
