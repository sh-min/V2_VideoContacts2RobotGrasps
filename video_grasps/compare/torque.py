"""Compare bounded finger motor commands with position control on paired dot traces."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
import csv
import json
import os
from pathlib import Path
import tempfile

import mujoco as mj
import numpy as np

from .fit import Fit
from .inputs import Demo, HANDS, load_hand
from .posture import DEFAULT_ALPHAS, PostureTrace, check_alphas, publish_sweep
from .prepare import CASES, MODELS, ROOT, write_json
from .transfer import Controller, transfer
from ..files import digest
from ..stage05_lift.contacts import collision_ids

MODES = ('position', 'torque', 'impedance')


def prepare_motors(model, binding, hands, collision, table, *, leap_cap):
    """Preserve the reference contact time constants at shorter physics steps."""
    if binding.hand.name == 'leap_hand':
        # Hand self-contact had a 4 ms refsafe floor in the original 2 ms scene.
        # Equal mixing preserves 4.05 ms for hand-object and hand-table contacts.
        # Object-table is a separate explicitly defined 8 ms pair.
        ids = list(hands)
        parts = collision_ids(model, collision)
        support = [*parts, table]
        all_ids = ids + support
        if not (model.npair == len(parts) and
                {frozenset(pair) for pair in zip(model.pair_geom1, model.pair_geom2)}
                == {frozenset((part, table)) for part in parts}
                and np.all(model.pair_solref[:,0] == .008)
                and np.all(model.geom_solmix[all_ids] == 1)
                and np.all(model.geom_priority[all_ids] == 0)
                and np.all(model.geom_solref[ids,0] == .0001)
                and np.all(model.geom_solref[support,0] == .008)):
            raise ValueError('Unrecognized LEAP contact parameters')
        model.geom_solref[ids,0] = .004
        model.geom_solref[support,0] = .008 + .0001 - .004
        missing = ~model.actuator_forcelimited.astype(bool)
        if not np.isfinite(leap_cap) or leap_cap <= 0:
            raise ValueError('LEAP needs a finite positive simulation effort limit')
        model.actuator_forcerange[missing] = [-leap_cap, leap_cap]
        model.actuator_forcelimited[missing] = 1
    if (not np.all(model.actuator_forcelimited) or not np.all(model.actuator_ctrllimited)
            or not np.isfinite(model.actuator_forcerange).all()
            or np.any(model.actuator_forcerange[:,0] >= 0) or np.any(model.actuator_forcerange[:,1] <= 0)):
        raise ValueError('Every motor must have bounded signed effort')
    if (np.any(model.actuator_dyntype != mj.mjtDyn.mjDYN_NONE)
            or np.any(model.actuator_gaintype != mj.mjtGain.mjGAIN_FIXED)
            or np.any(model.actuator_biastype != mj.mjtBias.mjBIAS_AFFINE)
            or not np.all(model.actuator_gear[:,0] == 1)):
        raise ValueError('Expected stateless, unit-gear position actuators')


def enable_effort(model):
    """Use a unit actuator gain and zero bias, retaining all transmissions and force limits."""
    model.actuator_gainprm[:,0] = 1.
    model.actuator_biasprm[:,:] = 0.
    model.actuator_ctrlrange[:] = model.actuator_forcerange


class MotorController(Controller):
    def __init__(self, *args, mode, alpha=None):
        super().__init__(*args)
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.posture = None
        if alpha is not None:
            check_alphas([alpha])
            if mode != ('torque' if alpha == 0 else 'impedance'):
                raise ValueError('Inconsistent posture weight and control mode')
            self.posture = PostureTrace(alpha)
        self.enabled = False
        self.request = np.zeros(len(self.act))
        self.command = np.zeros(len(self.act))

    def observe(self, model, data, frame):
        super().observe(model, data, frame)
        if np.any(data.qfrc_applied) or np.any(data.xfrc_applied[self.obj]):
            raise ValueError('Unexpected external joint or object force')
        actual = data.actuator_force[self.act].copy()
        self.limits = model.actuator_forcerange[self.act]
        lo, hi = self.limits.T
        if not np.all(np.isfinite(actual) & (actual >= lo-1e-9) & (actual <= hi+1e-9)):
            raise ValueError('Motor force out of range')
        if self.enabled and not np.allclose(actual, self.command, rtol=0., atol=1e-10):
            raise ValueError('Applied actuator force differs from the held effort command')
        # Each observation records the command used in the interval just completed.
        self.trace['motor_enabled'].append(self.enabled)
        self.trace['motor_request'].append(self.request.copy())
        self.trace['motor_command'].append(self.command.copy())
        self.trace['actuator_effort'].append(actual)

    def control(self, model, data, nominal):
        if self.mode == 'position':
            return super().control(model, data, nominal)
        phase = self.recording.phases[self.recording.index(data.time)]
        if phase in ('settle', 'approach'):
            return nominal
        if not self.enabled:
            self.bias = model.actuator_biasprm[self.act,:3].copy()
            enable_effort(model)
            self.enabled = True
        force = self.contact_effort(model, data)
        # Reconstruct the native bias in actuator coordinates. Scale both terms
        # together, leaving the contact PI, passive damping and wrist path fixed.
        b0, bk, bd = self.bias.T
        raw = (nominal*self.gain + b0 + bk*data.actuator_length[self.act]
               + bd*data.actuator_velocity[self.act])
        weight = self.posture.alpha if self.posture is not None else float(self.mode == 'impedance')
        self.request = force + weight*raw
        self.command = np.clip(self.request, *self.limits.T)
        if self.posture is not None:
            self.posture.record(self, model, data, force, raw)
        return self.command


@lru_cache(None)
def get_hand(n, source):
    os.environ['CGR_MODEL_DIR'] = str(MODELS)
    binding = load_hand(n)
    if n == 2:
        with np.load(source/'native_linkage_table.npz') as z:
            binding.hand.lookup = z['controls'], z['qpos']
    return binding


def run_pair(task, *, alphas=None, demo=None, include_position=False):
    source, out, case, n, steps, leap_cap, modes = task
    binding = get_hand(n, source)
    if demo is None:
        demo = Demo(case)
    src = source/case/f'{n}f'
    with np.load(src/'fit.npz') as z:
        fit = Fit(**dict(z))
    with np.load(src/'targets.npz') as z:
        targets = dict(z)
    if (str(targets['hand']) != binding.hand.name or
            not np.array_equal(targets['finger_names'], binding.finger_names)):
        raise ValueError('Hand mismatch')
    report = json.loads((src/'dot/summary.json').read_text())
    loads = np.array(report['controller']['mesh_normal_force_targets_n'])
    model = mj.MjModel.from_xml_path(str(src/'scene.xml'))
    if model.opt.timestep != .002 or report['timestep_s'] != .002:
        raise ValueError('Expected a 2 ms reference clock')
    rows = []
    approach = None
    if alphas is None:
        trials = [(mode, None, mode) for mode in modes]
    else:
        check_alphas(alphas)
        trials = [('torque' if a == 0 else 'impedance', a, f'alpha_{a}') for a in alphas]
        if include_position:
            trials.insert(0, ('position', None, 'position'))
    for mode, alpha, label in trials:
        dst = out/case/f'{n}f'/f'x{steps}'/label
        dst.mkdir(parents=True, exist_ok=False)
        controllers = []
        def create(*args):
            controller = MotorController(*args, mode=mode, alpha=alpha)
            controllers.append(controller)
            return controller
        result = transfer(src, demo, model, binding, fit, targets, report, loads, output=dst,
                          controller_type=create, substeps=steps,
                          configure_actuation=partial(prepare_motors, leap_cap=leap_cap))
        row = dict(case=case, fingers=n, hand=binding.hand.name, mode=mode, substeps=steps,
                   physics_ms=2./steps, control_ms=2., dot=bool(report['success']), **result)
        with np.load(dst/'native.npz') as z:
            before = z['qpos'][np.isin(z['phase'], ['settle','approach'])]
            if approach is None:
                approach = before
            if not np.array_equal(before, approach):
                raise ValueError('Approach trajectories differ')
            row.update(final_cm=float(100*z['rise_m'][-1]), order=z['finger_names'].tolist(),
                       trace=str((dst/'native.npz').relative_to(out)))
            if not np.isfinite(z['qpos']).all() or len(z['time_s'])!=1601:
                raise ValueError('Incomplete trial')
            use = z['motor_enabled']
            if mode != 'position' and not np.array_equal(use[1:], ~np.isin(z['phase'][:-1], ['settle','approach'])):
                raise ValueError('Incorrect motor switch timing')
            saturated = np.abs(z['motor_request'] - z['motor_command']) > 1e-10
            row['saturation_frames'] = int(saturated.any(axis=1).sum())
            row['peak_effort'] = float(np.abs(z['actuator_effort']).max())
            row['first_invalid_s'] = json.loads((dst/'native.json').read_text())['assigned_contact_evaluation']['first_invalid_time_s']
            for phase in ('lift','hold'):
                mask = z['phase']==phase
                diff = z['tip_world_n'][mask] - z['target_world_n'][mask]
                load = z['tip_load_n'][mask]
                mse = np.sum(diff**2,axis=-1)
                row[phase+'_tip_rmse_n'] = float(np.sqrt(mse.mean()))
                row[phase+'_per_tip_n'] = np.sqrt(mse.mean(axis=0)).tolist()
                row[phase+'_contact_pct'] = (100*(load>=.05).mean(axis=0)).tolist()
                row[phase+'_all_pct'] = float(100*(load>=.05).all(axis=1).mean())
                row[phase+'_up_std_n'] = float(z['hand_force_world_n'][mask,2].std())
                row[phase+'_up_rmse_n'] = float(np.sqrt(np.mean((z['hand_force_world_n'][mask,2] -
                                                      z['target_world_n'][mask,:,2].sum(axis=1))**2)))
            row['hold_drop_cm'] = float(100*(z['rise_m'][mask].max()-z['rise_m'][-1]))
            if alpha is not None:
                row['alpha'] = alpha
                controllers[0].posture.finish(z, row, dst, binding, targets['point_object'])
        write_json(dst/'metrics.json',dict(row,actuators=binding.hand.control_names,limits=controllers[0].limits.tolist(),
                                        dot_sha256=digest(src/'dot/episode.npz')))
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT/'runs/timestep_check/inputs')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--objects', choices=CASES, nargs='+', default=list(CASES))
    parser.add_argument('--fingers', type=int, choices=HANDS, nargs='+', default=list(HANDS))
    parser.add_argument('--substeps', type=int, nargs='+', choices=(1,2,4,8,16), default=[8,4,16])
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--leap-cap', type=float, default=.52)
    parser.add_argument('--alphas', type=float, nargs='*', metavar='A',
                        help=f'Sweep global posture weights instead of the three modes. '
                             f'With no values use {DEFAULT_ALPHAS}.')
    args=parser.parse_args()
    if args.alphas is not None:
        args.alphas = args.alphas or list(DEFAULT_ALPHAS)
        try:
            check_alphas(args.alphas)
        except ValueError as error:
            parser.error(str(error))
    if args.workers < 1 or not np.isfinite(args.leap_cap) or args.leap_cap <= 0:
        parser.error('Use a positive worker count and a finite positive limit')
    if any(len(set(x))!=len(x) for x in (args.objects,args.fingers,args.substeps)):
        parser.error('Repeated test condition')
    source=args.source.resolve()
    for case in args.objects:
        for n in args.fingers:
            if not (source/case/f'{n}f'/'dot/episode.npz').is_file():
                parser.error(f'Missing trial in {source}/{case}/{n}f. Supply a run_compare.sh output with --source.')
    if args.output:
        out=args.output.resolve()
        out.mkdir(parents=True,exist_ok=False)
    else:
        (ROOT/'runs').mkdir(exist_ok=True)
        prefix = 'posture_' if args.alphas is not None else 'torque_'
        out=Path(tempfile.mkdtemp(prefix=prefix,dir=ROOT/'runs'))
    print('Output',out,flush=True)
    tasks=[(source,out,case,n,k,args.leap_cap,MODES)
           for k in args.substeps for case in args.objects for n in args.fingers]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group in pool.map(partial(run_pair, alphas=args.alphas), tasks):
            rows.extend(group)
            for r in group:
                label = r['mode'] if args.alphas is None else f"alpha={r['alpha']}"
                print(r['case'],r['fingers'],r['physics_ms'],label,r['reference'],
                      r['physical_success'],round(r['final_cm'],3),r['saturation_frames'],flush=True)
    write_json(out/'summary.json',rows)
    write_json(out/'config.json',dict(mujoco=mj.__version__,source=str(source),leap_cap=args.leap_cap,
                                     modes=list(dict.fromkeys(r['mode'] for r in rows)),
                                     alphas=args.alphas, substeps=args.substeps))
    with (out/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if args.alphas is not None:
        publish_sweep(out, rows)
    else:
        for k in args.substeps:
            for mode in MODES:
                group=[r for r in rows if r['dot'] and r['substeps']==k and r['mode']==mode]
                print(2/k,'ms',mode,sum(r['physical_success'] for r in group),'/',len(group))
    print(out/'summary.csv')


if __name__=='__main__':
    main()
