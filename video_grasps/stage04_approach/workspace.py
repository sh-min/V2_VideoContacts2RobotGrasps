"""Project desired approach points onto one native wrist and one set of coupled actuators."""
import mujoco
import numpy as np

from ..kinematics import DotIKSettings, _fk, fit_dot_trajectory


def project_approach(binding, initial_wrist, initial_controls, times, requested_points_world, *, settings=DotIKSettings()):
    """Return the reachable material points and corresponding commands, in the original digit order."""
    path = fit_dot_trajectory(binding, initial_wrist, initial_controls, times, requested_points_world,
                              ["approach"] * len(times), settings=settings)
    if path.fk_error_m[0].max() > settings.tracking_tolerance_m:
        raise ValueError("Approach must start at the measured native fingertips")
    data = mujoco.MjData(binding.hand.model)
    reachable = np.stack([_fk(binding, data, q, wrist) for q, wrist in zip(path.qpos, path.wrist_world)])
    return reachable, path
