"""M wrist command with measured-contact force distribution for the fingers."""

import mujoco as mj
import numpy as np

from experiments.contact_tracking.controller import _bound
from experiments.dot_pivot.controller import PivotController
from video_grasps.kinematics import _allocation_tangent

from .solver import AllocationSettings, allocate


def pad_frames(model, data, parts, pads, loaded):
    """Compressive normal on the object, averaged with the same weights as the pad COP."""
    normals = np.zeros((len(loaded), 3))
    mu = np.full(len(loaded), np.inf)
    local = np.empty(6)
    for j, contact in enumerate(data.contact):
        a, b = int(contact.geom1), int(contact.geom2)
        if b in parts:
            pad, sign = pads.get(a), 1.0
        elif a in parts:
            pad, sign = pads.get(b), -1.0
        else:
            continue
        if pad is None or not loaded[pad]:
            continue
        mj.mj_contactForce(model, data, j, local)
        if local[0] <= 0:
            continue
        normals[pad] += sign * local[0] * contact.frame[:3]
        mu[pad] = min(mu[pad], min(contact.friction[:2]) if contact.dim >= 3 else 0.0)
    length = np.linalg.norm(normals, axis=1)
    valid = loaded & (length > 1e-8)
    normals[valid] /= length[valid, None]
    normals[~valid] = 0
    mu[~valid] = 0
    return valid, normals, mu


class AllocationController(PivotController):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.allocation = AllocationSettings()
        self.previous = np.zeros_like(self.sites)

    def observe(self, model, data, frame):
        super().observe(model, data, frame)
        # Command-side traces use the current observation. Native motor_command
        # and actuator_effort record the preceding interval at the next sample.
        n = len(self.bodies)
        for name in ("allocated_world_n", "seek_world_n", "normal", "prior_world_n"):
            self.trace["N_" + name].append(np.zeros((n, 3)))
        for name in ("posture_effort", "seek_effort", "base_effort", "contact_effort"):
            self.trace["N_" + name].append(np.zeros(len(self.act)))
        self.trace["N_active"].append(np.zeros(n, dtype=bool))
        self.trace["N_mu"].append(np.zeros(n))
        self.trace["N_wrench"].append(np.zeros(6))
        self.trace["N_iterations"].append(0)
        self.trace["N_enabled"].append(False)

    def control(self, model, data, nominal):
        self.nominal = nominal
        return super().control(model, data, nominal)

    def _motor_map(self, model, data, points, active):
        """J's native transmission for a unit world force along each Cartesian axis."""
        hand = self.binding.hand
        if hand.name == "robotiq_2f85":
            position = data.qpos[model.jnt_qposadr[self.joints]]
            tangent = _allocation_tangent(hand, position)[:, 0]
            speed = 0.5 * (tangent[0] + tangent[4])
            transform = (tangent / speed if abs(speed) > 1e-8 else np.zeros_like(tangent))[None, :]
        else:
            transform = hand.control_inverse.T
        matrix = np.empty((len(self.act), len(self.bodies), 3))
        for i, body in enumerate(self.bodies):
            p = (
                points[i]
                if active[i]
                else data.xpos[body] + data.xmat[body].reshape(3, 3) @ self.binding.points_body[i]
            )
            mj.mj_jac(model, data, self.jac, None, p, body)
            matrix[:, i, :] = transform @ self.jac[:, self.dofs].T
        return matrix

    def contact_effort(self, model, data):
        target, tips, points, loaded, rot = self.feedback
        active, normals, mu = pad_frames(model, data, self.parts, self.pads, loaded)
        s = self.allocation
        motor = self._motor_map(model, data, points, active)
        # Reserve M's posture and the unloaded pads' position controller first.
        b0, bk, bd = self.bias.T
        posture = self.posture.alpha * (
            self.nominal * self.gain
            + b0
            + bk * data.actuator_length[self.act]
            + bd * data.actuator_velocity[self.act]
        )
        seek = np.where(active[:, None], 0.0, self.trace["K_pos_force_world_n"][-1])
        seek_effort = np.einsum("aij,ij->a", motor, seek)
        base = np.clip(posture + seek_effort, *self.limits.T)
        # The full DOT force and moment stay in the objective even if a pad is
        # missing. The old per-pad PI and M correction are soft preferences only.
        error = (target - tips) @ rot
        self.integral = np.clip(
            np.where(active[:, None], self.integral + self.control_dt * error, 0.0), -0.15, 0.15
        )
        preferred = target + (0.2 * error + 2.0 * self.integral) @ rot.T + self.correction
        prior = np.where(active[:, None], _bound(preferred, s.tip_limit_n), 0.0)
        goal = np.concatenate((target.sum(axis=0), self.trace["target_moment_world_nm"][-1]))
        com = data.xipos[self.obj]
        arms = points[active] - com
        scale = float(np.sqrt(np.mean(np.sum((self.anchors - com) ** 2, axis=1))))
        gain = motor[:, active, :].reshape(len(self.act), -1)
        f, nit = allocate(
            arms,
            normals[active],
            mu[active],
            goal,
            prior[active],
            self.previous[active],
            gain,
            base,
            self.limits,
            scale,
            s,
        )
        assigned = np.zeros_like(target)
        assigned[active] = f
        self.previous = assigned
        effort = gain @ f.ravel()
        actual_plan = np.concatenate((f.sum(axis=0), np.cross(arms, f).sum(axis=0)))
        for name, value in (
            ("enabled", True),
            ("active", active),
            ("normal", normals),
            ("mu", mu),
            ("wrench", actual_plan),
            ("seek_world_n", seek),
            ("allocated_world_n", assigned),
            ("prior_world_n", prior),
            ("posture_effort", posture),
            ("seek_effort", seek_effort),
            ("base_effort", base),
            ("contact_effort", effort),
            ("iterations", nit),
        ):
            self.trace["N_" + name][-1] = value
        if self.log_force_limit:
            self.trace["requested_tip_n"].append(
                np.linalg.norm(np.where(active[:, None], preferred, seek), axis=1)
            )
        # MotorController adds posture once after this call. Preserve any base
        # limiting here so the exact reserved headroom also applies at execution.
        return (base - posture) + effort

    def finalize(self):
        super().finalize()
        for name in list(self.trace):
            if name.startswith("M_"):
                self.trace["N_" + name[2:]] = self.trace.pop(name)
        for name, values in self.trace.items():
            if name.startswith("N_") and (
                len(values) != len(self.recording.time) or not np.isfinite(values).all()
            ):
                raise ValueError(f"Invalid trace {name}")
