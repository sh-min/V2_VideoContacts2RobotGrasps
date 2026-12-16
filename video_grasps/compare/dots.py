"""Keep a bounded search and store one measured dot trace per condition."""
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import linprog

from ..files import digest, save_npz
from ..stage05_lift.normal_lift import run_prepared
from ..stage05_lift.episode import object_fingerprint
from .fit import make_scene, solve
from .prepare import write_json


def prepare_pair(folder, demo, binding, row, *, check=False):
    """Fit once and select one measured DOT trajectory for the hand comparisons."""
    row['stage'] = 'targets'
    targets = demo.targets(binding)
    row['stage'] = 'fit'
    _, model = make_scene(demo, binding, folder)
    fit = fit_targets(folder, model, demo, binding, targets, row)
    result = measure_dots(folder, model, demo, binding, targets, row, check=check)
    if not check:
        return model, fit, targets, *result


def fit_targets(folder, model, demo, binding, targets, row):
    row['stage'] = 'fit'
    fit = solve(model, demo, binding, targets)
    row['fit_max_mm'] = float(1000*fit.error.max())
    save_npz(folder/'fit.npz', vars(fit))
    targets['trajectory_sha256'] = digest(folder/'fit.npz')
    return fit


def measure_dots(folder, model, demo, binding, targets, row, *, check=False, **options):
    save_npz(folder/'targets.npz', targets)
    row['stage'] = 'dot'
    with (folder/'dot.log').open('w') as log, redirect_stdout(log):
        result = dot_search(folder, model, demo, targets, binding, check=check, **options)
    if check:
        row['stage'] = 'ready'
        return
    report, loads = result
    row.update(dot_success=report['success'], dot_result=report['result'],
               dot_peak_matched_cm=100*report['peak_matched_rise_m'])
    return report, loads


def load_candidates(points, normals, com, thumb, *, weight_n=.12*9.81):
    """Seed normal loads from gravity equilibrium with an inscribed friction pyramid."""
    if not np.isfinite(weight_n) or weight_n <= 0:
        raise ValueError('Expected positive object weight in N')
    count = len(points)
    rays = []
    for axis in normals:
        u = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        angle = np.arange(8)[:, None]*np.pi/4
        rays.append(-axis + .62*(np.cos(angle)*u + np.sin(angle)*v))
    rays = np.asarray(rays)
    wrench = np.concatenate((rays, np.cross((points-com)[:, None], rays)), axis=2).reshape(-1, 6)
    scale = np.repeat(np.eye(count), 8, axis=1)
    res = linprog(np.ones(len(wrench)), A_eq=wrench.T, b_eq=[0,0, weight_n, 0,0,0],
                  A_ub=np.vstack([scale, -scale]), b_ub=np.repeat([2.5, -.15], count), method='highs')
    base = np.ones(count)
    base[thumb] = count-1
    base /= base.max()
    if res.success:
        yield np.clip(1.15*(scale @ res.x), .075, 2.5)
    for level in (1.3, 2.1, 2.5):
        yield level*base
    if count > 2:
        yield np.full(count, 1.5)


def dot_search(folder, model, demo, targets, binding, *, check=False, fixed_normal_n=None, torsion_m=0.):
    obj = model.body('object').id
    signature = object_fingerprint(model, model.geom('object_collision').id, model.geom('support_surface').id)
    inputs = folder/'scene.xml', targets, demo.vertices, signature
    points = demo.world(targets['point_object'])
    normals = targets['normal_object'] @ demo.rotation.T
    com = demo.world(model.body_ipos[obj])
    thumb = binding.hand.entry['human_fingers'].index(0)
    best = None
    trials = []
    commands = (load_candidates(points, normals, com, thumb) if fixed_normal_n is None
                else [np.full(len(points), fixed_normal_n, dtype=float)])
    for i, loads in enumerate(commands):
        # Unselected trajectories are disposable. Results always go into a fresh run.
        with TemporaryDirectory(dir=folder) as temp:
            out = Path(temp)/'trial'
            run_prepared(folder, demo.folder, demo.pose_path, folder, check,
                         inputs, out, normal_force_targets_n=loads, probe_alignment_m=.002, torsion_m=torsion_m)
            if check:
                return
            report = json.loads((out/'summary.json').read_text())
            score = (report['success'], report['lift_command_started'], report['best_hold_s'],
                     report['peak_matched_rise_m'], -sum(loads))
            trials.append(dict(command_n=loads.tolist(), result=report['result'], peak_m=score[3]))
            if best is None or score > best:
                best, selected = score, i
                for file in out.iterdir():
                    file.replace(folder/file.name)
        if best[0]:
            break
    dot = folder/'dot'
    dot.mkdir()
    for name in ('episode.npz', 'summary.json'):
        (folder/name).rename(dot/name)
    write_json(folder/'search.json', dict(trials=trials, selected=selected))
    return json.loads((dot/'summary.json').read_text()), np.asarray(trials[selected]['command_n'])
