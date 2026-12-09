"""Fit a single wrist and native actuator path to measured world-frame fingertip centers."""
from dataclasses import asdict, dataclass

import mujoco
import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation, Slerp

from grasp_retargeting.mesh_geometry import homogeneous


def verify_native_dimensions(model, entry):
    expected = entry["expected"]
    additions = {"nq": 14, "nv": 12, "njnt": 2}
    for key in ("nq", "nv", "nu", "na", "njnt", "neq", "ntendon", "nplugin"):
        if int(getattr(model, key)) != expected[key] + additions.get(key, 0):
            raise ValueError(f'Native {entry["id"]} {key} changed while wrapping the free hand/object')


@dataclass(frozen=True)
class NativeHandCommand:
    wrist_world: np.ndarray
    controls: np.ndarray
    qpos: np.ndarray


@dataclass(frozen=True)
class DotIKSettings:
    max_wrist_speed_m_s: float = .25
    max_wrist_speed_rad_s: float = 1.
    max_control_span_per_s: float = 1.
    joint_damping_m: float = .005
    wrist_rotation_damping_m: float = .01
    tracking_tolerance_m: float = .008


class DotHandTrajectory:
    def __init__(self, hand, times, phases, wrists, controls, joints, errors, settings):
        self._hand = hand
        self.time_s, self.phases = times, tuple(phases)
        self.wrist_world, self.controls, self.qpos, self.fk_error_m = wrists, controls, joints, errors
        self.joint_names, self.control_names = tuple(hand.joint_names), tuple(hand.control_names)
        self.settings = settings
        self._rotations = Slerp(times, Rotation.from_matrix(wrists[:, :3, :3]))

    def sample(self, t):
        """Interpolate a single wrist and native actuator vector on the source physics clock."""
        t = float(t)
        if not np.isfinite(t) or not self.time_s[0] - 1e-9 <= t <= self.time_s[-1] + 1e-9:
            raise ValueError('Requested time is outside the fitted independent-dot trace')
        t = np.clip(t, self.time_s[0], self.time_s[-1])
        i = int(np.clip(np.searchsorted(self.time_s, t, side='right') - 1, 0, len(self.time_s)-2))
        f = (t - self.time_s[i]) / (self.time_s[i+1] - self.time_s[i])
        u = (1-f) * self.controls[i] + f * self.controls[i+1]
        wrist = np.eye(4)
        wrist[:3, :3] = self._rotations(t).as_matrix()
        wrist[:3, 3] = (1-f) * self.wrist_world[i, :3, 3] + f * self.wrist_world[i+1, :3, 3]
        return NativeHandCommand(wrist, u, self._hand.controls_to_qpos(u))

    def summary(self):
        within = (self.fk_error_m <= self.settings.tracking_tolerance_m).all(axis=1)
        result = dict(settings=asdict(self.settings), samples=len(self.time_s), duration_s=float(self.time_s[-1]),
                    target='measured fingertip material points in world coordinates', initial_pose='fixed native reference seed',
                    command_limits='Numerical bounds on one free wrist and native actuator rates',
                    median_tip_error_m=float(np.median(self.fk_error_m)),
                    max_tip_error_m=float(self.fk_error_m.max()),
                    rms_tip_error_m=float(np.sqrt(np.mean(self.fk_error_m**2))),
                    all_samples_within_tolerance=bool(within.all()),
                    fraction_of_samples_with_all_tips_within_tolerance=float(within.mean()),
                    per_finger_rms_m=np.sqrt(np.mean(self.fk_error_m**2, axis=0)).tolist(),
                    per_phase_rms_m={p:float(np.sqrt(np.mean(self.fk_error_m[np.array(self.phases)==p]**2)))
                                     for p in dict.fromkeys(self.phases)})
        return result


def _fk(binding, data, q, wrist, with_jacobian=False):
    """A virtual center is just a point on the moving link. No collision geometry is created."""
    hand, gids = binding.hand, binding.geom_ids
    data.qpos[:] = q
    mujoco.mj_kinematics(hand.model, data)
    local = (np.einsum('nij,nj->ni', data.geom_xmat[gids].reshape(-1,3,3), binding.centers_geom)
             + data.geom_xpos[gids])
    rotation = wrist[:3, :3]
    rotated = local @ rotation.T
    world = rotated + wrist[:3, 3]
    if not with_jacobian:
        return world
    mujoco.mj_comPos(hand.model, data)
    allocation = _allocation_tangent(hand, q)
    jac = np.zeros((len(gids), 3, 6+hand.model.nu))
    jac[:, :, :3] = np.eye(3)
    jac[:, :, 3:6] = np.cross(np.eye(3)[:,None,:], rotated[None,:,:]).transpose(1,2,0)
    position_jac = np.empty((3, hand.model.nv))
    for i, gid in enumerate(gids):
        mujoco.mj_jac(hand.model, data, position_jac, None, local[i], hand.model.geom_bodyid[gid])
        jac[i, :, 6:] = rotation @ position_jac @ allocation
    return world, jac.reshape(world.size, -1)


def _norm_cap(vector, limit):
    return vector * min(1., limit / max(1e-15, np.linalg.norm(vector)))


def _increment(hand, start, delta, scale, span):
    wrist = start.wrist_world.copy()
    wrist[:3,3] += scale*delta[:3]
    wrist[:3,:3] = Rotation.from_rotvec(scale*delta[3:6]).as_matrix() @ wrist[:3,:3]
    u = np.clip(start.controls + scale*span*delta[6:], *hand.control_bounds.T)
    return NativeHandCommand(wrist, u, hand.controls_to_qpos(u))


def _allocation_tangent(hand, q):
    """dq / d(normalized actuator) at the measured configuration, for the native allocation."""
    span = np.diff(hand.control_bounds, axis=1).ravel()
    if hand.name == 'robotiq_2f85':
        # Locate the measured configuration on the calibrated, single-control linkage.
        # Project onto straight segments of q(u), weighting joints by their native range.
        values, qs = hand.lookup
        dq = np.diff(qs, axis=0)
        joint_span = np.maximum(np.diff(hand.bounds, axis=1).ravel(), 1e-8)
        d = dq / joint_span
        residual = (q - qs[:-1]) / joint_span
        weight = np.clip(np.einsum('ij,ij->i', residual, d) /
                         np.maximum(np.einsum('ij,ij->i', d, d), 1e-20), 0., 1.)
        seg = np.argmin(np.sum((residual - weight[:, None] * d)**2, axis=1))
        return (dq[seg] * (span[0] / (values[seg+1] - values[seg])))[:, None]
    # Actual shadow distal pairs may redistribute under load. Their native control
    # coordinate remains the tendon sum and its FK allocation splits that sum.
    u = np.clip(hand.control_matrix @ q, *hand.control_bounds.T)
    allocated = hand.control_inverse @ u
    lo, hi = hand.bounds.T
    moving = (allocated >= lo - 1e-7) & (allocated <= hi + 1e-7)
    return hand.control_inverse * span * moving[:, None]


def fit_dot_trajectory(binding, seed_wrist_world, seed_controls, time_s, tip_centers_world, phases,
                       *, settings=DotIKSettings()):
    """Causal differential IK on independent-dot samples already in the native evaluation world.

    The caller supplies the same episode's verified native binding and reference seed. The
    source reset, ordered finger identities, and provenance are verified before this numerical
    fit. After the seed, only the archived measured centers and times drive the fit.
    """
    hand = binding.hand
    times = np.asarray(time_s, dtype=float).copy()
    targets = np.asarray(tip_centers_world, dtype=float)
    wrist = homogeneous(seed_wrist_world).copy()
    u = np.asarray(seed_controls, dtype=float).copy()
    phases = tuple(phases)
    lo, hi = hand.control_bounds.T
    span = hi-lo
    gids = np.asarray(binding.geom_ids)
    valid_phases = ('settle', 'approach', 'squeeze', 'weight_transfer', 'lift', 'hold')
    if (gids.ndim != 1 or gids.dtype.kind not in 'iu' or not 2 <= len(gids) <= 5
            or (gids < 0).any() or (gids >= hand.model.ngeom).any()
            or times.ndim != 1 or len(times) < 2 or times[0] != 0. or not np.isfinite(times).all()
            or not np.all(np.diff(times) > 0.) or targets.shape != (len(times),len(gids),3)
            or not np.isfinite(targets).all() or len(phases) != len(times)
            or any(p not in valid_phases for p in phases)
            or u.shape != lo.shape or not np.isfinite(u).all() or (u < lo-1e-8).any() or (u > hi+1e-8).any()
            or not all(np.isfinite(v) and v > 0. for v in asdict(settings).values())
            or np.asarray(binding.centers_geom).shape != (len(gids),3) or not np.isfinite(binding.centers_geom).all()
            or len(set(binding.body_names)) != len(gids)
            or tuple(hand.model.body(int(b)).name for b in hand.model.geom_bodyid[gids]) != tuple(binding.body_names)):
        raise ValueError('Invalid native seed, ordered pad binding, independent-dot trajectory or IK settings')
    u = np.clip(u, lo, hi)
    q = hand.controls_to_qpos(u)
    data = mujoco.MjData(hand.model)
    wrists, controls, joints = [wrist.copy()], [u.copy()], [q.copy()]
    seed_centers = _fk(binding, data, q, wrist)
    errors = [np.linalg.norm(targets[0] - seed_centers, axis=1)]
    regularizer = np.diag(np.r_[np.full(3,.01), np.full(3,settings.wrist_rotation_damping_m),
                                np.full(len(u),settings.joint_damping_m)])
    for target, dt in zip(targets[1:], np.diff(times)):
        current, jac = _fk(binding, data, q, wrist, with_jacobian=True)
        residual = target-current
        control_limit = settings.max_control_span_per_s * dt
        bounds = (np.r_[np.full(6,-np.inf), np.maximum(-control_limit, (lo-u)/span)],
                  np.r_[np.full(6, np.inf), np.minimum( control_limit, (hi-u)/span)])
        matrix, rhs = np.vstack((jac,regularizer)), np.r_[residual.ravel(),np.zeros(6+len(u))]
        result = lsq_linear(matrix, rhs,
                            bounds=bounds, method='bvls', tol=1e-9)
        if not result.success or not np.isfinite(result.x).all():
            raise ValueError('Native hand differential IK failed numerically')
        lin_cap, rot_cap = settings.max_wrist_speed_m_s*dt, settings.max_wrist_speed_rad_s*dt
        direct = np.r_[_norm_cap(result.x[:3], lin_cap), _norm_cap(result.x[3:6], rot_cap), result.x[6:]]
        start = NativeHandCommand(wrist,u,q)
        # Backtrack against exact FK and the authored actuator allocation. Any unachievable
        # part remains a measured tracking error, including independently relocated dots.
        for scale in (1., .5, .25, .125, .0625):
            try:
                cmd = _increment(hand, start, direct, scale, span)
            except ValueError:
                continue
            candidate_residual = target - _fk(binding, data, cmd.qpos, cmd.wrist_world)
            if np.linalg.norm(candidate_residual) < np.linalg.norm(residual):
                wrist, u, q = cmd.wrist_world, cmd.controls, cmd.qpos
                residual = candidate_residual
                break
        wrists.append(wrist.copy())
        controls.append(u.copy())
        joints.append(q.copy())
        errors.append(np.linalg.norm(residual, axis=1))
    return DotHandTrajectory(hand, times, phases, np.stack(wrists), np.stack(controls), np.stack(joints),
                             np.stack(errors), settings)
