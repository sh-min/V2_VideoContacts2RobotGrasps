"""Replay measured pad forces on the native hand using the source physics clock."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import mujoco

from .measurements import quat_wxyz
from video_grasps.kinematics import DotHandTrajectory, DotIKSettings


PAD_RADIUS_M = .014
PAD_NORMAL_MIN_DOT = .5
WRIST_SERVO = dict(wrist_position_kp=450., wrist_position_kd=40.,
                   wrist_rotation_kp=15., wrist_rotation_kd=1.1,
                   wrist_force_limit_n=25., wrist_torque_limit_nm=2.)


def set_free(model, data, joint_name, pose):
    address = int(model.joint(joint_name).qposadr[0])
    data.qpos[address:address + 3] = pose[:3, 3]
    data.qpos[address + 3:address + 7] = quat_wxyz(pose[:3, :3])



def limit_wrist_damping(model, binding, wrist_pose, controls):
    """Limit the change in wrist velocity from one explicit damping update."""
    data = mujoco.MjData(model)
    root = int(model.jnt_bodyid[model.joint('robot_free').id])
    set_free(model, data, 'robot_free', wrist_pose)
    joint_addresses = [int(model.joint(name).qposadr[0]) for name in binding.hand.joint_names]
    data.qpos[joint_addresses] = binding.hand.controls_to_qpos(controls)
    mujoco.mj_fwdPosition(model, data)

    mass = np.empty((model.nv, model.nv))
    mujoco.mj_fullM(model, mass, data.qM)
    dt = float(model.opt.timestep)
    mass += dt * np.diag(model.dof_damping)
    wrist_jacobian = np.empty((6, model.nv))
    mujoco.mj_jac(model, data, wrist_jacobian[:3], wrist_jacobian[3:], data.xpos[root], root)
    wrench_map = np.zeros((6, model.nv))
    for wrench, generalized in zip(np.eye(6), wrench_map):
        mujoco.mj_applyFT(model, data, wrench[:3], wrench[3:], data.xipos[root], root, generalized)
    response = wrist_jacobian @ np.linalg.solve(mass, wrench_map.T)
    keys = ('wrist_position_kd', 'wrist_rotation_kd')
    damping = np.repeat([WRIST_SERVO[key] for key in keys], 3)
    velocity_gain = float(np.abs(np.linalg.eigvals(dt * response * damping)).max())
    scale = 1. / max(1., velocity_gain)
    return {**WRIST_SERVO, **{key: scale * WRIST_SERVO[key] for key in keys}}


@dataclass
class DotForceRecording:
    time: np.ndarray
    phases: np.ndarray
    force_object: np.ndarray
    wrist_rise: np.ndarray
    start_mode: str

    @classmethod
    def load(cls, directory, timestep, count):
        with np.load(Path(directory) / 'episode.npz', allow_pickle=False) as trace:
            times, phases = trace['time_s'], trace['phase']
            forces, rotations = trace['contact_force_on_object_world_n'], trace['object_rotation_world']
            goals, mode = trace['probe_goal_world_m'], str(trace['start_mode'])
        sequence = tuple(p for i, p in enumerate(phases) if not i or p != phases[i-1])
        expected = ('settle', 'approach', 'squeeze', 'lift', 'hold') if mode == 'from_approach' else ('settle', 'squeeze', 'lift', 'hold')
        if (mode not in ('from_approach','at_targets') or sequence != expected or phases.shape != times.shape
                or not np.allclose(times, timestep * np.arange(len(times)), atol=1e-9, rtol=0.)
                or forces.shape != (len(times), count, 3) or goals.shape != forces.shape
                or rotations.shape != (len(times), 3, 3) or not np.isfinite(forces).all()
                or not np.isfinite(goals).all() or not np.allclose(rotations.transpose(0,2,1) @ rotations, np.eye(3), atol=1e-6)
                or not np.allclose(np.linalg.det(rotations), 1., atol=1e-6)):
            raise ValueError('Dot force trace must cover the complete native physics clock with one vector per assigned pad')
        # Lift and hold goals share one vertical translation across all probes.
        airborne = (phases == 'lift') | (phases == 'hold')
        delta = goals[airborne] - goals[np.flatnonzero(phases == 'squeeze')[-1]]
        if not np.allclose(delta[:, :, :2], 0.) or not np.allclose(delta[:, :, 2], delta[:, :1, 2]):
            raise ValueError('Expected one shared vertical dot lift')
        rise = np.zeros(len(times))
        rise[airborne] = delta[:, 0, 2]
        local = np.einsum('tkj,tji->tki', forces, rotations)
        return cls(times, phases, local, rise, mode)

    def hand_path(self, hand, initial, opened):
        controls = np.tile(initial.controls, (len(self.time), 1))
        if self.start_mode == 'from_approach':
            approach = self.phases == 'approach'
            begin = self.time[self.phases == 'settle'][-1]
            u = (self.time[approach] - begin) / (self.time[approach][-1] - begin)
            mix = (u*u*(3. - 2.*u))[:, None]
            controls[self.phases == 'settle'] = opened
            controls[approach] = opened + mix * (initial.controls - opened)
        wrists = np.repeat(initial.wrist[None], len(self.time), axis=0)
        wrists[:, 2, 3] += self.wrist_rise
        joints = np.stack([hand.controls_to_qpos(row) for row in controls])
        return DotHandTrajectory(hand, self.time, self.phases, wrists, controls, joints,
                                 np.zeros(self.force_object.shape[:2]), DotIKSettings())

    def index(self, t):
        i = int(round(t / self.time[1]))
        if not 0 <= i < len(self.time) or abs(self.time[i] - t) > 1e-8:
            raise ValueError('Native and dot physics clocks diverged')
        return i
