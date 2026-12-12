"""LEAP control at the first loaded fingertip patch on the object."""
import mujoco
import numpy as np

from ..files import save_npz
from ..stage05_lift import LiftCriteria
from .dot_recording import PAD_NORMAL_MIN_DOT, PAD_RADIUS_M
from .measurements import native_contact_layout
from .surface_guard import SurfaceGuard


class FirstTouchController(SurfaceGuard):
    def __init__(self, model, binding, recording, points, closed, opened, *, margin_m, force_limit_n):
        super().__init__(binding, closed, margin_m, force_limit_n, allow_pad_touch=True)
        self.recording = recording
        self.points = points
        self.opened = opened
        self.request = opened.copy()
        self.criteria = LiftCriteria()
        self.bodies = np.array([model.body(name).id for name in binding.body_names])
        _, self.object_id, self.object_geom, self.table, self.hand_geoms, self.pad_ids = native_contact_layout(model, binding)
        self.touch_time = np.full(len(points), np.nan)
        self.touch_object = np.full(points.shape, np.nan)
        self.touch_pad = self.touch_object.copy()
        self.pressure_centers = []
        self.observed_vectors = []
        self.vector_integral = np.zeros_like(points)
        self.active = np.zeros(len(points), dtype=bool)
        self.closure_end_s = recording.time[recording.phases == 'squeeze'][0]
        self._configure_actuators(model, closed)

    def _configure_actuators(self, model, closed):
        names = self.binding.hand.control_names
        self.actuators = np.array([model.actuator(name).id for name in names])
        self.joints = model.actuator_trnid[self.actuators, 0]
        self.gains = model.actuator_gainprm[self.actuators, 0]
        bias_parameters = model.actuator_biasprm[self.actuators]
        if (len(set(self.joints)) != len(names)
                or np.any(model.actuator_trntype[self.actuators] != mujoco.mjtTrn.mjTRN_JOINT)
                or np.any(model.jnt_type[self.joints] != mujoco.mjtJoint.mjJNT_HINGE)
                or np.any(model.actuator_dyntype[self.actuators] != mujoco.mjtDyn.mjDYN_NONE)
                or np.any(model.actuator_gaintype[self.actuators] != mujoco.mjtGain.mjGAIN_FIXED)
                or np.any(model.actuator_biastype[self.actuators] != mujoco.mjtBias.mjBIAS_AFFINE)
                or not np.allclose(model.actuator_gear[self.actuators, 0], 1.)
                or not np.allclose(bias_parameters[:, 0], 0.) or not np.allclose(bias_parameters[:, 1], -self.gains)
                or np.any(self.gains <= 0.)):
            raise ValueError('Balanced force control requires the pinned LEAP position actuators')
        self.dofs = model.jnt_dofadr[self.joints]
        self.qpos_ids = model.jnt_qposadr[self.joints]
        self.ctrl_low, self.ctrl_high = model.actuator_ctrlrange[self.actuators].T
        # Keep incremental commands local to the fitted pose as well as within actuator bounds.
        self.ctrl_low = np.maximum(self.ctrl_low, closed - np.deg2rad(8.))
        self.ctrl_high = np.minimum(self.ctrl_high, closed + np.deg2rad(8.))
        torque_low = self.gains * (self.ctrl_low - closed)
        torque_high = self.gains * (self.ctrl_high - closed)
        native_limit = model.actuator_forcelimited[self.actuators].astype(bool)
        low, high = model.actuator_forcerange[self.actuators].T
        torque_low[native_limit] = np.maximum(torque_low[native_limit], low[native_limit])
        torque_high[native_limit] = np.minimum(torque_high[native_limit], high[native_limit])
        joint_limit = model.jnt_actfrclimited[self.joints].astype(bool)
        low, high = model.jnt_actfrcrange[self.joints].T
        torque_low[joint_limit] = np.maximum(torque_low[joint_limit], low[joint_limit])
        torque_high[joint_limit] = np.minimum(torque_high[joint_limit], high[joint_limit])
        self.torque_low, self.torque_high = torque_low, torque_high

    def _residual_bias(self, data):
        # MuJoCo already supplies the body's gravcomp torque. Keep Coriolis,
        # centrifugal and any uncompensated gravity terms in the feedforward.
        return data.qfrc_bias[self.dofs] - data.qfrc_gravcomp[self.dofs]

    def _jacobians(self, model, data, points):
        jac = np.empty((3, model.nv))
        result = []
        for point, body in zip(points, self.bodies):
            mujoco.mj_jac(model, data, jac, None, point, int(body))
            result.append(jac[:, self.dofs])
        return np.stack(result)

    def _contacts(self, model, data, rot, origin):
        events = [[] for _ in self.points]
        self.pad_loads = np.zeros(len(events))
        self.upward = self.hand_table = 0.
        wrench = np.empty(6)
        for index, contact in enumerate(data.contact[:data.ncon]):
            a, b = int(contact.geom1), int(contact.geom2)
            if self.object_geom not in (a, b):
                if (a == self.table and b in self.hand_geoms) or (b == self.table and a in self.hand_geoms):
                    mujoco.mj_contactForce(model, data, index, wrench)
                    self.hand_table += max(0., wrench[0])
                continue
            other = a if b == self.object_geom else b
            if other not in self.hand_geoms:
                continue
            mujoco.mj_contactForce(model, data, index, wrench)
            if wrench[0] <= 0.:
                continue
            frame = contact.frame.reshape(3, 3)
            sign = 1. if b == self.object_geom else -1.
            force = sign * (wrench[:3] @ frame)
            self.upward += force[2]
            slot = self.pad_ids.get(other)
            if slot is None:
                continue
            self.pad_loads[slot] += wrench[0]
            body = self.bodies[slot]
            rotation = data.xmat[body].reshape(3, 3)
            local = rotation.T @ (contact.pos - data.xpos[body])
            inside = local - self.binding.interiors_body[slot]
            normal = self.binding.normals_body[slot]
            if (sign * frame[0] @ (rotation @ normal) < PAD_NORMAL_MIN_DOT
                    or np.linalg.norm(local - self.binding.points_body[slot]) > PAD_RADIUS_M
                    or inside @ normal < .5 * np.linalg.norm(inside)):
                continue
            events[slot].append(dict(position_object_m=rot.T @ (contact.pos - origin),
                                     normal_force_n=wrench[0], force_on_object_world_n=force))
        return events

    def measure(self, model, data):
        """Observe every physics endpoint, including the final hold sample."""
        idx = self.recording.index(data.time)
        if idx != len(self.observed_vectors):
            raise ValueError("Missing or repeated force observation")
        rot = data.xmat[self.object_id].reshape(3, 3)
        origin = data.xpos[self.object_id]
        contacts = self._contacts(model, data, rot, origin)
        centers = np.full(self.points.shape, np.nan)
        forces = np.zeros_like(self.points)
        loads = np.zeros(len(self.points))
        radius = self.criteria.contact_tolerance_m
        for slot, body in enumerate(self.bodies):
            events = contacts[slot]
            if not events:
                continue
            points = np.array([e['position_object_m'] for e in events])
            pad_rot = data.xmat[body].reshape(3, 3)
            local = (points @ rot.T + origin - data.xpos[body]) @ pad_rot
            weights = np.array([e['normal_force_n'] for e in events])
            new_touch = np.isnan(self.touch_time[slot])
            if new_touch:
                strongest = np.argmax(weights)
                site, material = points[strongest], local[strongest]
            else:
                site, material = self.touch_object[slot], self.touch_pad[slot]
            selected = ((np.linalg.norm(points - site, axis=1) <= radius)
                        & (np.linalg.norm(local - material, axis=1) <= radius))
            load = weights[selected].sum()
            if load <= 0. or (new_touch and load < self.criteria.contact_threshold_n):
                continue
            weights = weights[selected]
            center = np.average(points[selected], axis=0, weights=weights)
            if new_touch:
                self.touch_time[slot] = float(data.time)
                self.touch_object[slot] = center
                self.touch_pad[slot] = np.average(local[selected], axis=0, weights=weights)
            centers[slot], loads[slot] = center, load
            forces[slot] = np.array([e['force_on_object_world_n'] for e in events])[selected].sum(axis=0)
        self.reference = self.recording.force_object[idx] @ rot.T
        self.measured = forces
        self.previous = self.active
        self.active = loads >= 1e-9
        self.pressure_centers.append(centers)
        self.observed_vectors.append((self.reference, forces, loads > 0.))

    def _force_command(self, model, data):
        reference, measured = self.reference, self.measured
        # Integrate in object coordinates so wrist/object rotation does not rotate an old world-space error into the command.
        rotation = data.xmat[self.object_id].reshape(3, 3)
        error = reference - measured
        integrating = self.active & (np.linalg.norm(reference, axis=1) > 1e-9)
        integral = np.where(integrating[:, None], self.vector_integral + 3. * model.opt.timestep * (error @ rotation), 0.)
        nominal = reference + .20 * error
        raw = nominal + integral @ rotation.T
        scale = np.minimum(1., self.force_limit_n / np.maximum(np.linalg.norm(raw, axis=1), 1e-12))
        force = raw * scale[:, None]
        self.vector_integral = np.where(integrating[:, None], (force - nominal) @ rotation, 0.)
        force *= self.active[:, None]
        return force

    @staticmethod
    def _position_step(jacobian, displacement):
        speed = 9. * displacement / max(1., np.linalg.norm(displacement) / .001)
        return jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1e-5 * np.eye(3), speed)

    def filter(self, model, data, nominal):
        if self.recording.index(data.time) != len(self.observed_vectors) - 1:
            raise ValueError("Measure the current contacts before commanding the joints")
        rot = data.xmat[self.object_id].reshape(3, 3)
        origin = data.xpos[self.object_id]
        touched = np.isfinite(self.touch_time)
        local = np.where(touched[:, None], self.touch_pad, self.binding.points_body)
        targets = np.where(touched[:, None], self.touch_object, self.points)
        rotations = data.xmat[self.bodies].reshape(-1, 3, 3)
        points = np.einsum('nij,nj->ni', rotations, local) + data.xpos[self.bodies]
        recovery = targets @ rot.T + origin - points
        points[self.active] = self.pressure_centers[-1][self.active] @ rot.T + origin
        jacobians = self._jacobians(model, data, points)
        step = np.zeros_like(self.request)
        needed = np.linalg.norm(self.reference, axis=1) > 1e-9
        for slot in np.flatnonzero(~self.active & needed & (self.pad_loads < .12)):
            owned = self.control_owners[slot]
            step[owned] = self._position_step(jacobians[slot][:, owned], recovery[slot])
        increment = model.opt.timestep * np.clip(step, -1., 1.)
        joints = data.qpos[self.qpos_ids]
        desired = self.request + increment
        lost = self.control_owners[self.previous & ~self.active].any(axis=0)
        desired[lost] = (joints + increment)[lost]
        if data.time < self.closure_end_s:
            approaching = self.control_owners[~touched].any(axis=0)
            desired[approaching] = nominal[approaching]

        force = self._force_command(model, data)
        torque = self._residual_bias(data) + np.einsum('nca,nc->a', jacobians, force)
        torque = np.clip(torque, self.torque_low, self.torque_high)
        active = self.control_owners[self.active].any(axis=0)
        desired[active] = (joints + torque / self.gains)[active]
        # Apply the guard once, retaining the unscaled position request for recovery.
        self.request = np.clip(desired, self.ctrl_low, self.ctrl_high)
        return super().filter(model, data, self.request, reference=self.opened)

    def _save_vectors(self, output, **extra_arrays):
        if len(self.observed_vectors) != len(self.recording.time):
            raise ValueError('Incomplete native force trace')
        reference, measured, contact = map(np.asarray, zip(*self.observed_vectors))
        delta = np.linalg.norm(measured - reference, axis=2)
        ref_size, actual_size = (np.linalg.norm(values, axis=2) for values in (reference, measured))
        product = ref_size * actual_size
        cosines = np.divide(np.sum(reference * measured, axis=2), product, out=np.zeros_like(product), where=product > 0.)
        angles = np.rad2deg(np.arccos(cosines.clip(-1., 1.)))
        directed = (ref_size > 1e-6) & (actual_size > 1e-6)
        report = {}
        for phase in dict.fromkeys(self.recording.phases):
            rows = self.recording.phases == phase
            per_finger = [angles[rows & mask, slot] for slot, mask in enumerate(directed.T)]
            report[str(phase)] = dict(samples=int(rows.sum()), vector_rmse_n=np.sqrt((delta[rows]**2).mean(axis=0)).tolist(),
                                      magnitude_mae_n=np.abs(actual_size[rows] - ref_size[rows]).mean(axis=0).tolist(),
                                      median_direction_error_deg=[float(np.median(a)) if len(a) else None for a in per_finger],
                                      direction_samples=[len(a) for a in per_finger], contact_fraction=contact[rows].mean(axis=0).tolist())
        file = output / 'dot_vs_native_forces.npz'
        save_npz(file, dict(time_s=self.recording.time, phase=self.recording.phases, finger_names=self.binding.finger_names,
                            target_object_n=self.recording.force_object, target_world_n=reference,
                            measured_world_n=measured, pad_contact=contact, vector_error_n=delta, **extra_arrays))
        return dict(trace=str(file), finger_names=list(self.binding.finger_names), phases=report)


    def save_tracking(self, output):
        report = self._save_vectors(output,
            first_touch_time_s=self.touch_time, first_touch_object_m=self.touch_object,
            first_touch_pad_local_m=self.touch_pad, guide_dot_object_m=self.points,
            pressure_center_object_m=np.stack(self.pressure_centers))
        report['force_site'] = 'first_fingerprint_contact'
        first = {}
        for i, name in enumerate(self.binding.finger_names):
            t = self.touch_time[i]
            if not np.isfinite(t):
                first[name] = None
                continue
            point = self.touch_object[i]
            target, measured, _ = self.observed_vectors[self.recording.index(t)]
            first[name] = dict(time_s=float(t), point_object_m=point.tolist(),
                               guide_offset_mm=float(1000. * np.linalg.norm(point - self.points[i])),
                               dot_force_world_n=target[i].tolist(), native_force_world_n=measured[i].tolist())
        report['first_touch'] = first
        return report
