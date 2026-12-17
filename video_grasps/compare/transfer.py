"""Near-pose approach with measured contact forces and object wrench logging."""
from collections import defaultdict

import mujoco as mj
import numpy as np

from ..files import digest, save_npz
from ..kinematics import _allocation_tangent
from ..stage05_lift import LiftCriteria
from ..stage05_lift.contacts import collision_ids
from ..stage05_lift.normal_lift import Settings, smooth
from ..stage06_robot_hand.dot_recording import DotForceRecording, limit_wrist_damping
from ..stage06_robot_hand.measurements import native_contact_layout
from ..stage06_robot_hand.replay import run_native_hand_replay
from .prepare import write_json


TIP_LIMIT_N = 2.5


def reference(folder, targets, report, loads):
    """Insert a closing phase before squeeze, keeping the original 2 ms dot clock."""
    s = Settings()
    dt = report['timestep_s']
    if (report['targets_sha256'] != digest(folder/'targets.npz') or
            report['scene_sha256'] != digest(folder/'scene.xml') or
            targets['trajectory_sha256'] != digest(folder/'fit.npz')):
        raise ValueError('Unpaired force trial')
    with np.load(folder/'dot/episode.npz') as z:
        for key in ('finger_names', 'model_sha256', 'point_object', 'normal_object', 'geometry_sha256'):
            if not np.array_equal(z[key], targets[key]):
                raise ValueError(f'Mismatched dot {key}')
        time, phases = z['time_s'], z['phase']
        rot = z['object_rotation_world']
        if report['lift_command_started']:
            mode = 'dot_success' if report['success'] else 'failed_dot_diagnostic'
            trace = DotForceRecording.load(folder/'dot', dt, len(loads))
            force, rise = trace.force_object, trace.wrist_rise
            moment = np.einsum('ti,tij->tj', z['contact_moment_on_object_world_nm'], rot)
        else:
            # Never label a normal-command fallback as a measured force transfer.
            mode = 'command_only_diagnostic'
            squeeze, _ = smooth(time - s.settle_s, s.squeeze_s)
            begin = s.settle_s + s.squeeze_s
            rise = s.commanded_lift_m*smooth(time-begin, s.lift_s)[0]
            phases[time > begin+1e-8] = 'lift'
            phases[time > begin+s.lift_s+1e-8] = 'hold'
            force = -squeeze[:,None,None]*loads[None,:,None]*targets['normal_object']
            moment = np.full((len(time),3), np.nan)
    at = np.flatnonzero(phases == 'squeeze')[0]
    count = int(round(.6/dt))
    indices = np.insert(np.arange(len(time)), at, np.full(count, at-1))
    clock = dt*np.arange(len(indices))
    sequence = phases[indices].astype('U8')
    sequence[at:at+count] = 'approach'
    record = DotForceRecording(clock, sequence, force[indices], rise[indices], 'from_approach')
    return mode, record, indices, moment[indices]


class Controller:
    def __init__(self, model, binding, recording, moment, vertices):
        self.binding, self.recording, self.moment = binding, recording, moment
        self.vertices = vertices
        self.trace = defaultdict(list)
        hand = binding.hand
        _, self.obj, self.collider, self.table, self.hands, self.pads = native_contact_layout(model, binding)
        self.parts = collision_ids(model, self.collider)
        groups = hand.entry['finger_groups']
        self.slots = {model.body(b).id: i for i, group in enumerate(groups) for b in group['body_names']}
        self.bodies = [model.body(b).id for b in binding.body_names]
        self.joints = [model.joint(name).id for name in hand.joint_names]
        self.act = [model.actuator(name).id for name in hand.control_names]
        self.dofs = model.jnt_dofadr[self.joints]
        self.control_dt = float(model.opt.timestep)
        self.gain = model.actuator_gainprm[self.act,0]
        self.integral = np.zeros_like(binding.points_body)
        self.weight = -model.body_mass[self.obj]*model.opt.gravity[2]
        self.jac = np.empty((3,model.nv))

    def observe(self, model, data, frame):
        k = self.recording.index(data.time)
        if k != len(self.trace['qpos']):
            raise RuntimeError('Missed a force observation')
        rot = data.xmat[self.obj].reshape(3,3)
        target = self.recording.force_object[k] @ rot.T
        measured, tips = np.zeros_like(target), np.zeros_like(target)
        load = np.zeros(len(target))
        points = np.zeros_like(target)
        force, torque = np.zeros(3), np.zeros(3)
        table_load, depth = 0., 0.
        local = np.empty(6)
        for j, c in enumerate(data.contact):
            a, b = int(c.geom1), int(c.geom2)
            if a not in self.parts and b not in self.parts:
                if self.table in (a,b) and (a in self.hands or b in self.hands):
                    mj.mj_contactForce(model, data, j, local)
                    table_load += max(0.,local[0])
                continue
            other = a if b in self.parts else b
            if other not in self.hands:
                continue
            depth = max(depth, -c.dist)
            mj.mj_contactForce(model, data, j, local)
            sign = 1. if b in self.parts else -1.
            axes = c.frame.reshape(3,3)
            f = sign*(local[:3] @ axes)
            force += f
            torque += np.cross(c.pos - data.xipos[self.obj], f) + sign*(local[3:] @ axes)
            slot = self.slots.get(model.geom_bodyid[other])
            if slot is not None:
                measured[slot] += f
            if other in self.pads:
                i = self.pads[other]
                tips[i] += f
                load[i] += local[0]
                points[i] += local[0]*c.pos
        active = load > 1e-6
        points[active] /= load[active,None]
        points[~active] = np.nan
        self.feedback = (target, tips, points, active, rot)
        clearance = (self.vertices @ rot[2]).min()+data.xpos[self.obj,2]-data.geom_xpos[self.table,2]
        sample = dict(qpos=data.qpos, target_world_n=target, measured_world_n=measured, tip_world_n=tips,
                      tip_load_n=load, contact_world_m=points, hand_force_world_n=force,
                      hand_moment_world_nm=torque, target_moment_world_nm=self.moment[k] @ rot.T,
                      hand_table_n=table_load, table_n=frame['table_force_n'], rise_m=frame['rise_m'],
                      clearance_m=clearance, hand_object_depth_m=depth)
        for key, value in sample.items():
            self.trace[key].append(np.array(value, copy=True))

    def contact_effort(self, model, data):
        """Project contact torques onto the actual actuator coordinates, including tendon sums."""
        target, tips, points, active, rot = self.feedback
        hand = self.binding.hand
        error = (target-tips) @ rot
        self.integral = np.where(active[:,None], self.integral + self.control_dt*error, 0.)
        self.integral = np.clip(self.integral, -.15, .15)
        applied = target + (.2*error + 2.*self.integral) @ rot.T
        magnitude = np.linalg.norm(applied, axis=1, keepdims=True)
        if getattr(self, 'log_force_limit', False):
            self.trace['requested_tip_n'].append(magnitude[:, 0])
        applied /= np.maximum(1., magnitude/TIP_LIMIT_N)
        tau = np.zeros(len(self.dofs))
        for i, body in enumerate(self.bodies):
            point = points[i]
            if not active[i]:
                point = data.xpos[body]+data.xmat[body].reshape(3,3) @ self.binding.points_body[i]
            mj.mj_jac(model, data, self.jac, None, point, body)
            tau += self.jac[:,self.dofs].T @ applied[i]
        if hand.name == 'robotiq_2f85':
            q = data.qpos[model.jnt_qposadr[self.joints]]
            tangent = _allocation_tangent(hand, q)[:,0]
            # Transmission length is the mean of the two driver joint angles.
            speed = .5*(tangent[0]+tangent[4])
            effort = np.array([tangent @ tau / speed if abs(speed)>1e-8 else 0.])
        else:
            effort = hand.control_inverse.T @ tau
        return effort

    def control(self, model, data, nominal):
        k = self.recording.index(data.time)
        if self.recording.phases[k] in ('settle', 'approach'):
            return nominal
        effort = self.contact_effort(model, data)
        low, high = self.binding.hand.control_bounds.T
        correction = np.clip(effort/self.gain, -.12*(high-low), .12*(high-low))
        return np.clip(nominal+correction, low, high)


def transfer(folder, demo, model, binding, fit, targets, report, loads, *, output=None,
             controller_type=Controller, substeps=1, configure_actuation=None):
    output = folder if output is None else output
    mode, rec, index, moment = reference(folder, targets, report, loads)
    hand = binding.hand
    path = rec.hand_path(hand, fit, fit.opened)
    mix = smooth(rec.time-rec.time[rec.phases=='settle'][-1], .6)[0]
    path.wrist_world[:, :3, 3] += (1-mix[:,None])*(fit.start_wrist[:3,3]-fit.wrist[:3,3])
    config = dict(prepared=str(folder), embodiment=hand.name,
                  **limit_wrist_damping(model, binding, fit.start_wrist, fit.opened))
    controller = controller_type(model, binding, rec, moment, demo.vertices)
    controller.log_force_limit = 'force_qp' in report
    native = run_native_hand_replay(config, demo.pose, path=path, support_vertices=demo.vertices,
                                    points_object=targets['point_object'], binding=binding,
                                    physical_object_sha256=report['physical_object_sha256'],
                                    on_frame=controller.observe, control_filter=controller.control,
                                    compensate_wrist_gravity=True, substeps=substeps,
                                    configure_actuation=configure_actuation)
    z = {k:np.asarray(v) for k,v in controller.trace.items()}
    if len(z['qpos']) != len(rec.time):
        raise ValueError('Incomplete native replay')
    criteria = LiftCriteria()
    valid = ((rec.phases=='hold') & (z['table_n'] < criteria.support_threshold_n)
             & (z['hand_table_n'] < criteria.contact_threshold_n)
             & (z['hand_force_world_n'][:,2] >= controller.weight*criteria.min_upward_weight_fraction)
             & (np.minimum(z['rise_m'],z['clearance_m']) >= criteria.success_height_m))
    final_count = np.count_nonzero(np.cumprod(valid[::-1]))
    final_s = max(0, int(final_count)-1)*model.opt.timestep
    supported = np.any(z['table_n'][rec.phases=='settle'] >= criteria.support_threshold_n)
    success = bool(supported and final_s+1e-9 >= criteria.success_hold_s)
    strict = bool(success and native['first_invalid_time_s'] is None and z['hand_object_depth_m'].max() <= 0.)
    lift = rec.phases=='lift'
    target = z['target_world_n'][lift].sum(axis=1)
    actual = z['hand_force_world_n'][lift]
    def rmse(v):
        return float(np.sqrt(np.mean(np.sum(v*v,axis=-1))))
    measured = mode != 'command_only_diagnostic'
    with np.load(folder/'dot/episode.npz') as dot:
        dot_up = dot['contact_force_on_object_world_n'][index[lift]].sum(axis=1)[:,2]

    result = dict(reference=mode, physical_success=success, strict_success=strict,
                  paired_success=bool(report['success'] and success), peak_cm=float(z['rise_m'].max()*100),
                  final_hold_s=final_s, max_overlap_mm=float(z['hand_object_depth_m'].max()*1000),
                  dot_up_n=float(dot_up.mean()) if measured else None,
                  target_up_n=float(target[:,2].mean()) if measured else None,
                  hand_up_n=float(actual[:,2].mean()), force_rmse_n=rmse(actual-target) if measured else None,
                  moment_rmse_nm=rmse(z['hand_moment_world_nm'][lift]-z['target_moment_world_nm'][lift]) if measured else None,
                  all_pad_fraction=float((z['tip_load_n'][lift]>=criteria.contact_threshold_n).all(1).mean()))
    if controller.log_force_limit:
        # One sample per commanded tip per effort update, including squeeze.
        request = z.pop('requested_tip_n')
        over = request[request > TIP_LIMIT_N]
        result.update(tip_commands=int(request.size),
                      tip_clipped=int(over.size),
                      tip_clipped_by_finger=(request > TIP_LIMIT_N).sum(axis=0).tolist(),
                      tip_peak_request_n=float(request.max()),
                      tip_clipped_excess_n=float((over-TIP_LIMIT_N).mean()) if over.size else 0.)
    save_npz(output/'native.npz', dict(z, time_s=rec.time, phase=rec.phases, dot_sample=index,
             finger_names=binding.finger_names, physical_hold_valid=valid, reference=mode))
    write_json(output/'native.json', dict(result, assigned_contact_evaluation=native))
    return result
