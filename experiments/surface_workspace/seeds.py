"""A common sampled hand pose must witness each initial and projected DOT set."""

from dataclasses import dataclass

import numpy as np

from experiments.dot_reachability.solver import ANGLE, TARGET, collision_depths, limits
from experiments.reachable_dots.prior import CHORD
from experiments.workspace_dots import DEFAULT_SAMPLES
from experiments.workspace_dots.workspace import _align, workspace_for
from video_grasps.stage06_robot_hand.measurements import HINGE_TOLERANCE_RAD


@dataclass
class Pose:
    # Transform from native hand to object coordinates, one FK row per motor group.
    rotation: np.ndarray
    translation: np.ndarray
    rows: np.ndarray


def mismatch(centres, axes, points, normals):
    distance = np.linalg.norm(centres - points, axis=-1)
    chord = np.linalg.norm(axes + normals, axis=-1)
    valid = ((distance <= TARGET + 1e-10) & (chord <= CHORD + 1e-10)).all(axis=-1)
    error = np.sqrt(((distance / TARGET) ** 2 + (chord / CHORD) ** 2).mean(axis=-1) / 2)
    return valid, error


class SurfaceSeeds:
    """Index concrete workspace configurations for the common F fitting code."""

    def __init__(self, scene, fitter):
        binding = scene.binding
        self.scene, self.fitter = scene, fitter
        self.workspace = workspace_for(
            len(binding.finger_names), binding.hand.entry["source"]["model_sha256"], DEFAULT_SAMPLES
        )
        self.poses = []
        self.current = None

    def add(self, pose):
        self.poses.append(pose)
        return len(self.poses) - 1

    def _controls(self, rows):
        bank = self.workspace.bank
        controls = np.empty(bank.controls.shape[1])
        for row, cols in zip(rows, bank.columns, strict=True):
            controls[cols] = bank.controls[row, cols]
        return controls

    def measure(self, pose, points, normals):
        """Reconstruct actual native FK, including coupled motors. Use world coordinates."""
        demo = self.scene.demo
        geo = self.fitter.geo
        wrist = np.eye(4)
        wrist[:3, :3] = demo.rotation @ pose.rotation
        wrist[:3, 3] = demo.world(pose.translation)
        controls = self._controls(pose.rows)
        geo.place(wrist, (controls - geo.lo) / geo.span, np.zeros(3))
        centres, axes, _, _ = geo.tips()
        target, outward = demo.world(points), normals @ demo.rotation.T
        distance = np.linalg.norm(centres - target, axis=1)
        angle = np.degrees(np.arccos(np.clip((-axes * outward).sum(1), -1, 1)))
        excess, coupled = limits(geo, self.fitter.joints)
        if (
            not coupled
            or excess > HINGE_TOLERANCE_RAD
            or np.max(distance) > TARGET + 1e-9
            or np.max(angle) > ANGLE + 1e-6
        ):
            raise ValueError("Native FK failed to reproduce the common wrist workspace match")
        depth = collision_depths(geo)
        gap = geo.distances()[0]
        diagnostic = {
            "rows": pose.rows.tolist(),
            "wrist": wrist.tolist(),
            "controls": controls.tolist(),
            "pad_center_error_mm": (1000 * distance).tolist(),
            "angle_deg": angle.tolist(),
            "gap_mm": (1000 * gap).tolist(),
            "interference_mm": {k: 1000 * v for k, v in depth.items()},
        }
        return (wrist, controls), diagnostic, float((sum(depth.values()) + max(0, -gap.min())) / TARGET)

    def seed(self, points, normals, index, pose):
        if not np.array_equal(pose, self.scene.demo.pose) or not 0 <= index < len(self.poses):
            raise ValueError("Unregistered workspace seed")
        self.current = self.poses[index]
        start, self.diagnostic, _ = self.measure(self.current, points, normals)
        return start

    def evaluate(self, points, normals):
        """Recheck G's position AND direction constraint before fitting any moved set.

        Preserve the sampled finger configuration. Test its original wrist and
        a rigid refit, allowing no independent finger translations or rotations.
        """
        source = self.current
        local, axes = self.workspace._local(source.rows[None])
        possible = np.zeros(len(points), bool)
        costs = np.full(len(points), np.inf)
        indices = np.full(len(points), -1, int)
        for i, (p, n) in enumerate(zip(points, normals, strict=True)):
            right, shift, _ = _align(local, axes, p, -n)
            transforms = np.stack([source.rotation.T, right[0]])
            offsets = np.stack([source.translation, shift[0]])
            ok, error = mismatch(local @ transforms + offsets[:, None], axes @ transforms, p, n)
            if ok.any():
                j = int(np.argmin(np.where(ok, error, np.inf)))
                pose = Pose(transforms[j].T, offsets[j], source.rows)
                _, _, collision = self.measure(pose, p, n)
                possible[i], costs[i] = True, error[j] + collision
                indices[i] = self.add(pose)
        return possible, costs, indices
