"""Bounded object-relative correction for the J hand, without modifying the object or DOT trace."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from video_grasps.compare.torque import MotorController
from video_grasps.compare.transfer import TIP_LIMIT_N
from video_grasps.kinematics import _allocation_tangent


@dataclass(frozen=True)
class Settings:
    # A single set for every hand. The contact threshold is a blend scale, not a gate.
    load_scale_n: float = 0.05
    tracking_stiffness_n_m: float = 100.0
    tracking_damping_ns_m: float = 1.0
    correction_limit_n: float = 1.0
    force_filter_s: float = 0.012
    squeeze_ramp_s: float = 0.08
    lift_fade_s: float = 0.15
    wrist_ramp_s: float = 0.30
    wrist_filter_s: float = 0.050
    wrist_limit_m: float = 0.04
    wrist_speed_m_s: float = 0.12
    wrist_angle_rad: float = float(np.deg2rad(15.0))
    wrist_rate_rad_s: float = 1.0


def _bound(vec, cap):
    """Preserve vector direction, limiting each row independently."""
    return vec / np.maximum(1.0, np.linalg.norm(vec, axis=-1, keepdims=True) / cap)


def _ramp(fraction):
    f = min(1.0, max(0.0, fraction))
    return f * f * (3.0 - 2.0 * f)


def _weight(loads, scale):
    return 1.0 / (1.0 + (loads / scale) ** 2)


def _wrist_step(settings, dt, blend, displacement, turn, wrist_arm, old_translation, old_rotation):
    """Rotate about the centroid of the reference DOTs, with speed and excursion limits."""
    a = (1.0 - np.exp(-dt / settings.wrist_filter_s)) * blend
    desired = _bound(turn, settings.wrist_angle_rad)
    rotation = old_rotation + _bound(a * (desired - old_rotation), settings.wrist_rate_rad_s * dt)
    offset = displacement + Rotation.from_rotvec(rotation).apply(wrist_arm) - wrist_arm
    target = _bound(offset, settings.wrist_limit_m)
    translation = old_translation + _bound(a * (target - old_translation), settings.wrist_speed_m_s * dt)
    return translation, rotation


def _tip_feedback(settings, error, velocity, loads, ramp):
    """Correct the pad marker toward its current material point while lightly loaded."""
    weight = ramp * _weight(loads, settings.load_scale_n)
    request = settings.tracking_stiffness_n_m * error + settings.tracking_damping_ns_m * velocity
    return weight[:, None] * _bound(request, settings.correction_limit_n), weight


class TrackingController(MotorController):
    """Keep J's native effort controller, posture gain, actuator limits and trajectory clock."""

    def __init__(self, model, binding, recording, moment, vertices, *, targets, fit, settings=None):
        super().__init__(model, binding, recording, moment, vertices, mode="impedance", alpha=0.25)
        self.settings = settings or Settings()
        self.sites = np.asarray(targets["point_object"], dtype=float)
        reference = np.asarray(targets["reference_pose"], dtype=float)
        if self.sites.shape != (len(self.bodies), 3) or not np.isfinite(self.sites).all():
            raise ValueError("Expected one finite object point per finger")
        self.base_rotation = reference[:3, :3].copy()
        self.base_center = self.base_rotation @ self.sites.mean(axis=0) + reference[:3, 3]
        self.wrist_arm = fit.wrist[:3, 3] - self.base_center
        self.offset = np.zeros(3)
        self.turn = np.zeros(3)
        self.loads = np.zeros(len(self.bodies))
        self.velocity = np.zeros_like(self.sites)
        self.error = None
        self.correction = np.zeros_like(self.sites)
        self.phase_time = {
            phase: float(recording.time[np.flatnonzero(recording.phases == phase)[0]])
            for phase in ("approach", "squeeze", "lift")
        }

    def observe(self, model, data, frame):
        super().observe(model, data, frame)
        # All observations use the live replay pose. Nothing here reads the later DOT positions.
        _, _, _, _, rot = self.feedback
        self.anchors = self.sites @ rot.T + data.xpos[self.obj]
        tips = data.xpos[self.bodies] + np.einsum(
            "nij,nj->ni", data.xmat[self.bodies].reshape(-1, 3, 3), self.binding.points_body
        )
        err = self.anchors - tips
        s = self.settings
        # The external controller observes every 2 ms even with eight internal physics steps.
        dt = self.control_dt
        alpha = 1.0 - np.exp(-dt / s.force_filter_s)
        if self.error is not None:
            self.velocity += alpha * ((err - self.error) / dt - self.velocity)
        self.error = err
        self.loads += alpha * (self.trace["tip_load_n"][-1] - self.loads)
        t = data.time
        ramp = _ramp((t - self.phase_time["squeeze"]) / s.squeeze_ramp_s)
        fade = 1.0 - _ramp((t - self.phase_time["lift"]) / s.lift_fade_s)
        self.correction, weight = _tip_feedback(s, err, self.velocity, self.loads, ramp * fade)
        self.trace["K_target_world_m"].append(self.anchors.copy())
        self.trace["K_tip_error_world_m"].append(err.copy())
        self.trace["K_pos_force_world_n"].append(self.correction.copy())
        self.trace["K_pos_weight"].append(weight)
        self.trace["K_wrist_delta_m"].append(self.offset.copy())
        self.trace["K_wrist_rotvec"].append(self.turn.copy())

    def wrist_filter(self, model, data, wrist, t, phase):
        # Recenter the nominal wrist until loaded. Lock the offset at lift so a slip
        # cannot drag the wrist down and cancel the commanded lift.
        if phase == "settle":
            return wrist
        if phase in ("approach", "squeeze"):
            s = self.settings
            blend = _ramp((t - self.phase_time["approach"]) / s.wrist_ramp_s)
            blend *= _weight(self.loads.max(), s.load_scale_n)
            delta = self.anchors.mean(axis=0) - self.base_center
            turn = Rotation.from_matrix(self.feedback[4] @ self.base_rotation.T).as_rotvec()
            self.offset, self.turn = _wrist_step(
                s, self.control_dt, blend, delta, turn, self.wrist_arm, self.offset, self.turn
            )
            self.trace["K_wrist_delta_m"][-1] = self.offset.copy()
            self.trace["K_wrist_rotvec"][-1] = self.turn.copy()
        corrected = wrist.copy()
        corrected[:3, :3] = Rotation.from_rotvec(self.turn).as_matrix() @ wrist[:3, :3]
        corrected[:3, 3] += self.offset
        return corrected

    def contact_effort(self, model, data):
        # Insert the bounded position term *before* J's 2.5 N resultant cap.
        # Keep measured force errors and the integral independent of position.
        target, tips, points, active, rot = self.feedback
        error = (target - tips) @ rot
        self.integral = np.where(active[:, None], self.integral + self.control_dt * error, 0.0)
        self.integral = np.clip(self.integral, -0.15, 0.15)
        applied = target + (0.2 * error + 2.0 * self.integral) @ rot.T + self.correction
        magnitude = np.linalg.norm(applied, axis=1)
        if getattr(self, "log_force_limit", False):
            self.trace["requested_tip_n"].append(magnitude)
        applied = applied / np.maximum(1.0, magnitude[:, None] / TIP_LIMIT_N)
        tau = np.zeros(len(self.dofs))
        for i, body in enumerate(self.bodies):
            point = points[i]
            if not active[i]:
                point = data.xpos[body] + data.xmat[body].reshape(3, 3) @ self.binding.points_body[i]
            mj.mj_jac(model, data, self.jac, None, point, body)
            tau += self.jac[:, self.dofs].T @ applied[i]
        hand = self.binding.hand
        if hand.name == "robotiq_2f85":
            position = data.qpos[model.jnt_qposadr[self.joints]]
            tangent = _allocation_tangent(hand, position)[:, 0]
            speed = 0.5 * (tangent[0] + tangent[4])
            return np.array([tangent @ tau / speed if abs(speed) > 1e-8 else 0.0])
        return hand.control_inverse.T @ tau
