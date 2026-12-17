"""Object-relative feedback for the native hand during lift and hold."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.contact_tracking.controller import (
    Settings as ApproachSettings,
)
from experiments.contact_tracking.controller import (
    TrackingController,
    _bound,
    _ramp,
    _tip_feedback,
)


@dataclass(frozen=True)
class Settings(ApproachSettings):
    support_filter_s: float = 0.025
    support_ramp_s: float = 0.080
    support_gain: float = 0.5
    support_per_pad_n: float = 0.5


def support_request(s, weight_n, measured_up_n, active, position_weight, ramp):
    """Share a bounded vertical deficit only between pads touching the object.

    The complement of the positional weight gives each loaded pad a share.
    Keeping the denominator >= 1 attenuates the total as contact is lost.
    """
    confidence = np.where(active, 1.0 - position_weight, 0.0)
    deficit = np.clip(weight_n - measured_up_n, 0.0, weight_n)
    budget = ramp * s.support_gain * deficit
    return confidence * min(budget / max(1.0, confidence.sum()), s.support_per_pad_n)


@dataclass(frozen=True)
class LiftStart:
    center: np.ndarray
    rotation: np.ndarray
    offset: np.ndarray
    turn: np.ndarray
    arm: np.ndarray


def lift_step(s, dt, start, center, rotation, offset, turn):
    """Follow motion since lift onset, retaining K's vertical offset and the commanded rise."""
    blend = 1.0 - np.exp(-dt / s.wrist_filter_s)
    initial = Rotation.from_rotvec(start.turn)
    relative = Rotation.from_matrix(rotation @ start.rotation.T)
    desired = _bound((relative * initial).as_rotvec(), s.wrist_angle_rad)
    new_turn = turn + _bound(blend * (desired - turn), s.wrist_rate_rad_s * dt)
    # Rotation about the live centroid, using only the horizontal component of the arc.
    arc = (Rotation.from_rotvec(new_turn) * initial.inv()).apply(start.arm) - start.arm
    xy = start.offset[:2] + (center - start.center + arc)[:2]
    radius = np.sqrt(max(0.0, s.wrist_limit_m**2 - start.offset[2] ** 2))
    xy = xy * min(1.0, radius / max(1e-15, np.linalg.norm(xy)))
    new_offset = start.offset.copy()
    new_offset[:2] = offset[:2] + _bound(blend * (xy - offset[:2]), s.wrist_speed_m_s * dt)
    return new_offset, new_turn


class SupportController(TrackingController):
    """Reuse K until the lift, and J's force PI, projection and motor clipping throughout."""

    def __init__(self, *args, settings=None, **kwargs):
        super().__init__(*args, settings=settings or Settings(), **kwargs)
        self.lift_start = None
        self.up_n = 0.0

    def observe(self, model, data, frame):
        super().observe(model, data, frame)
        s = self.settings
        measured = self.trace["hand_force_world_n"][-1][2]
        self.up_n += (1.0 - np.exp(-self.control_dt / s.support_filter_s)) * (measured - self.up_n)
        vertical = np.zeros_like(self.loads)
        if frame["phase"] in ("lift", "hold"):
            # Replace K's time fade with instantaneous error and filtered normal load.
            position, w = _tip_feedback(s, self.error, self.velocity, self.loads, 1.0)
            ramp = _ramp((data.time - self.phase_time["lift"]) / s.support_ramp_s)
            vertical = support_request(s, self.weight, self.up_n, self.feedback[3], w, ramp)
            self.correction = position.copy()
            self.correction[:, 2] += vertical
            self.correction = _bound(self.correction, s.correction_limit_n)
            self.trace["K_pos_force_world_n"][-1] = position
            self.trace["K_pos_weight"][-1] = w
        self.trace["L_filtered_up_n"].append(self.up_n)
        self.trace["L_support_z_n"].append(vertical)
        self.trace["L_correction_world_n"].append(self.correction.copy())

    def wrist_filter(self, model, data, wrist, t, phase):
        if phase in ("lift", "hold"):
            center = self.anchors.mean(axis=0)
            rotation = self.feedback[4]
            if self.lift_start is None:
                self.lift_start = LiftStart(
                    center,
                    rotation.copy(),
                    self.offset.copy(),
                    self.turn.copy(),
                    wrist[:3, 3] + self.offset - center,
                )
            self.offset, self.turn = lift_step(
                self.settings, self.control_dt, self.lift_start, center, rotation, self.offset, self.turn
            )
            self.trace["K_wrist_delta_m"][-1] = self.offset.copy()
            self.trace["K_wrist_rotvec"][-1] = self.turn.copy()
        return super().wrist_filter(model, data, wrist, t, phase)

    def finalize(self):
        """The inherited buffers store the live state of this controller, not a K rollout."""
        for name in list(self.trace):
            if name.startswith("K_"):
                self.trace["L_" + name[2:]] = self.trace.pop(name)
        for name, series in self.trace.items():
            if name.startswith("L_") and (
                len(series) != len(self.recording.time) or not np.isfinite(series).all()
            ):
                raise ValueError(f"Incomplete L trace {name}")
