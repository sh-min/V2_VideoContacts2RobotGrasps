"""Independent checks on saved plans. No changes to the simulation state."""

import numpy as np

from video_grasps.stage05_lift import LiftCriteria

from . import BASE, LEVELS, MAX_PIVOTS


def check_hierarchy(b, gate, dt, limits, gains):
    idx = b["sample_index"]
    threshold = LiftCriteria().contact_threshold_n
    h = slice(len(BASE), None)
    if not b["lift"][0]:
        if any(b[k].any() for k in ("stage_force_n", "stage_normal_n", "qp_pivots", "vertical_range_n")):
            raise ValueError("Priority plan before launch")
        return
    tol = 1e-5
    # Reference validation checks the common caps on all seven worlds.
    extra = b["tangent_correction_n"][h]
    prev_axes = b["contact_inward"][h, :-1]
    last = extra[:, :-1]
    projected = last - (last * prev_axes).sum(-1, keepdims=True) * prev_axes
    current = extra[:, 1:]
    applied = np.linalg.norm(current, axis=-1) > 0
    if (
        (b["normal"][h, :-1][applied] < threshold).any()
        or np.abs((current * prev_axes).sum(-1)).max() > tol
        or (np.linalg.norm((current - projected)[applied], axis=-1) > gains.tangent_rate_n_s * dt + tol).any()
    ):
        raise ValueError("Invalid tangential feedback in HQP")
    # Audit successive levels *within* a world at the same instant, even
    # when the four independent trajectories have diverged.
    for slot, tag in enumerate(LEVELS):
        w = slot + len(BASE)
        forces = b["stage_force_n"][slot, :, : slot + 1].astype(float)
        levels = b["stage_normal_n"][slot, :, : slot + 1].astype(float)
        axes = b["contact_inward"][w, idx].astype(float)
        active = (b["normal"][w, idx] >= threshold) & (np.linalg.norm(axes, axis=-1) > 0.99)
        count = b["qp_pivots"][slot, :, :slot][active.any(axis=1)]
        if (count <= 0).any() or (count > MAX_PIVOTS).any():
            raise ValueError(f"{tag} active set did not converge")
        prior_n = np.vstack((b["initial_loads_n"][w], b["setpoint_n"][w, :-1]))
        prior = b["forces"][w, idx].astype(float)
        prev = b["solution_n"][w, :-1]
        prior[1:] = np.where(np.linalg.norm(prev, axis=-1, keepdims=True) > 0, prev, prior[1:])
        axis = axes[:, None]
        normal = np.sum(forces * axis, axis=-1)
        tangents = np.linalg.norm(forces - normal[..., None] * axis, axis=-1)
        cmd = np.where(active[:, None], levels, prior_n[:, None])
        if (
            not np.array_equal(forces[:, -1], b["solution_n"][w])
            or not np.allclose(cmd[:, -1], b["setpoint_n"][w], atol=tol, rtol=0)
            or not np.allclose(normal, levels, atol=tol, rtol=0)
            or (tangents > limits.friction * normal + tol).any()
            or np.any(cmd < limits.min_normal_n - tol)
            or np.any(cmd > limits.max_normal_n + tol)
            or np.abs(cmd - prior_n[:, None]).max() > gains.normal_rate_n_s * gains.steps_per_plan * dt + tol
            or np.abs(cmd.sum(-1) - b["initial_loads_n"][w].sum()).max() > tol
        ):
            raise ValueError(f"{tag} violates intermediate force constraints")
        total = forces.sum(axis=2)
        low, high = b["vertical_range_n"][slot].T
        first = np.clip(b["required_up_n"], low, high)
        if (low > high + tol).any() or np.abs(total[:, :, 2] - first[:, None]).max() > tol:
            raise ValueError(f"{tag} lost Fz priority")
        if slot >= 1:
            xy = np.linalg.norm(total[:, :, :2], axis=-1)
            if (xy[:, 1] > xy[:, 0] + tol).any() or np.abs(total[:, 1:, :2] - total[:, 1:2, :2]).max() > tol:
                raise ValueError(f"{tag} lost horizontal priority")
        if slot >= 2:
            center = b["position"][w, idx] + b["rotation"][w, idx] @ b["com_body"]
            arms = b["contact_centers"][w, idx] - center[:, None]
            torque = np.cross(arms[:, None], forces).sum(axis=2)
            residual = np.linalg.norm(torque - b["desired_torque_nm"][w, :, None], axis=-1)
            if (residual[:, 2] > residual[:, 1] + tol).any() or np.abs(
                torque[:, 2:] - torque[:, 2:3]
            ).max() > tol:
                raise ValueError(f"{tag} lost torque priority")
        if slot == 3:
            change = np.linalg.norm(forces - prior[:, None], axis=(2, 3))
            if (change[:, 3] > change[:, 2] + tol).any():
                raise ValueError(f"{tag} increased force change")
