"""Sample native hand FK in the wrist frame, preserving mechanically coupled digits."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np
from scipy.stats import qmc

from video_grasps.stage06_robot_hand.measurements import (
    HINGE_TOLERANCE_RAD,
    _equality_limits,
    _equality_residuals,
)


@dataclass(frozen=True)
class Bank:
    """Pad centres in metres and pad-facing unit axes, shaped (samples, digits, 3).

    To combine group g from row r, copy controls[r, columns[g]]. That sets
    every digit in groups[g] to its recorded FK frame, including shared tendons.
    """

    points: np.ndarray
    axes: np.ndarray
    controls: np.ndarray
    groups: tuple[tuple[int, ...], ...]
    columns: tuple[np.ndarray, ...]

    @property
    def samples(self):
        return len(self.points)


def _partition(binding):
    """Map each fingertip's ancestor joints to the motors driving its chain."""
    hand = binding.hand
    m = hand.model
    n = len(binding.body_ids)
    if hand.name == "robotiq_2f85":
        # The linkage table moves both jaws with one close command.
        return (tuple(range(n)),), (np.array([0]),), np.zeros(1, dtype=bool)

    chains = np.zeros((n, m.nq), dtype=bool)
    for digit, body in enumerate(binding.body_ids):
        while body:
            start = m.body_jntadr[body]
            ids = m.jnt_qposadr[start : start + m.body_jntnum[body]]
            chains[digit, ids] = True
            body = m.body_parentid[body]
    # Only motors moving the common rigid base can be factored into the
    # free wrist transform. Shadow's two wrist motors are neutral during FK.
    moves = np.abs(hand.control_inverse) > 1e-10
    common = chains.all(axis=0)
    wrist = moves[common].any(axis=0) & ~moves[~common].any(axis=0)
    drives = chains @ moves
    drives[:, wrist] = False
    if not drives.any(axis=1).all() or not (drives.any(axis=0) | wrist).all():
        raise ValueError("Incomplete native fingertip or control mapping")

    # Connected components of the digit-to-motor graph are independently
    # selectable. Assign constant wrist columns once to cover every command.
    shared = drives @ drives.T
    for i in range(n):
        shared |= shared[:, i, None] & shared[None, i, :]
    groups = tuple(tuple(map(int, np.flatnonzero(row))) for i, row in enumerate(shared) if not row[:i].any())
    drives[0, wrist] = True
    columns = tuple(np.flatnonzero(drives[list(group)].any(axis=0)) for group in groups)
    return groups, columns, wrist


def build_bank(binding, samples=4096):
    """Generate deterministic model-only samples without modifying the live hand.

    Contacts between digits depend on the rows ultimately selected together.
    The full-hand IK and collision checks take place after composition.
    """
    if not isinstance(samples, (int, np.integer)) or samples < 2:
        raise ValueError("Expected at least two FK samples")
    groups, columns, wrist = _partition(binding)
    hand = binding.hand
    m = hand.model
    lo, hi = hand.control_bounds.T
    if hand.name == "robotiq_2f85":
        controls = np.linspace(lo, hi, samples)
    else:
        controls = np.empty((samples, len(lo)))
        # Distinct Halton bases across all motors prevent cross-digit row
        # correlations when whole rows initialize the common wrist search.
        active = ~wrist
        unit = qmc.Halton(int(active.sum()), scramble=True, seed=2027).random(samples)
        controls[:, active] = lo[active] + (hi[active] - lo[active]) * unit
        if wrist.any():
            controls[:, wrist] = np.clip(hand.entry["neutral_ctrl"], lo, hi)[wrist]

    data = mj.MjData(m)
    bodies = binding.body_ids
    origins = np.empty((samples, len(bodies), 3))
    matrices = np.empty((*origins.shape, 3))
    specs = _equality_limits(m)
    dimensions = np.array([s["components"] for s in specs])
    tolerances = np.array([s["tolerance"] for s in specs])
    joints = np.stack([hand.controls_to_qpos(u) for u in controls])
    # Use the gate's hinge tolerance for the calibrated 2F linkage table.
    lower, upper = m.jnt_range.T
    tol = HINGE_TOLERANCE_RAD if hand.name == "robotiq_2f85" else 1e-10
    if not np.isfinite(joints).all() or np.any((joints < lower - tol) | (joints > upper + tol)):
        raise ValueError("FK sample outside native joint limits")
    for i, q in enumerate(joints):
        data.qpos[:] = q
        if specs:
            mj.mj_fwdPosition(m, data)
            rows = data.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY
            if not _equality_residuals(data, rows, dimensions, tolerances)[1]:
                raise ValueError("FK sample violates native linkage constraints")
        else:
            mj.mj_kinematics(m, data)
        origins[i] = data.xpos[bodies]
        matrices[i] = data.xmat[bodies].reshape(-1, 3, 3)
    points = origins + np.einsum("snij,nj->sni", matrices, binding.points_body)
    axes = np.einsum("snij,nj->sni", matrices, binding.normals_body)
    return Bank(points, axes, controls, groups, columns)
