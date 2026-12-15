"""Freeze posture weights on the pilot sweep and report paired HRDexDB evaluations."""
import csv
import json
from collections import Counter, defaultdict
from math import isfinite
from statistics import mean

import numpy as np

from ..stage05_lift import LiftCriteria
from .inputs import HANDS
from .posture import DEFAULT_ALPHAS
from .prepare import CASES


PILOT = {name: int(path.split('/')[1]) for name, path in CASES.items()}


def split_for(name, episode):
    if name not in PILOT:
        return 'unseen'
    return 'calibration' if episode == PILOT[name] else 'seen_object'


def calibrate(rows):
    """Use the same DOT-success pairs for all weights. No test rows are allowed."""
    grid = {(name, n, a) for name in PILOT for n in HANDS for a in DEFAULT_ALPHAS}
    data = {(r['case'], r['fingers'], r['alpha']): r for r in rows}
    if set(data) != grid or len(rows) != len(grid):
        raise ValueError('Expected exactly the seven-weight pilot for three demos and four hands')
    groups = defaultdict(list)
    for (name, n, a), row in data.items():
        if (row['hand'] != HANDS[n] or row['physics_ms'] != .25 or row['control_ms'] != 2.
                or row['dot'] != data[name, n, 0.]['dot']
                or row['dot'] != (row['reference'] == 'dot_success')):
            raise ValueError(f'Unpaired calibration row for {name}/{n}f')
        if row['dot']:
            if not all(isfinite(row[k]) for k in ('lift_tip_rmse_n', 'final_hold_s')):
                raise ValueError('Non-finite calibration metric')
            groups[n, a].append(row)
            groups['shared', a].append(row)

    scores = []
    chosen = {}
    for key in [*HANDS, 'shared']:
        def rank(a):
            g = groups[key, a]
            if not g:
                raise ValueError(f'No eligible pilot trials for {key}')
            wins = sum(r['physical_success'] for r in g)
            rmse = mean(r['lift_tip_rmse_n'] for r in g)
            hold = mean(r['final_hold_s'] for r in g)
            scores.append(dict(fingers=key, alpha=a, eligible=len(g), success=wins,
                               lift_tip_rmse_n=rmse, final_hold_s=hold))
            return -wins, rmse, -hold, a
        chosen[str(key)] = min(DEFAULT_ALPHAS, key=rank)
    return chosen, scores


def policies(chosen, n):
    # Map identical settings to the same physical replay, even across policy names.
    return dict(position=None, torque=0., full_posture=1., shared=chosen['shared'],
                robot_specific=chosen[str(n)])


def diagnose(root, r):
    """Classify observed failure stages. No friction or cancellation threshold implies causation."""
    criteria = LiftCriteria()
    path = root/r['trace']
    with np.load(path) as z:
        phases = z['phase']
        loaded = z['tip_load_n'] >= criteria.contact_threshold_n
        missing = [name for name, any_load in zip(r['order'], loaded[phases == 'squeeze'].any(0))
                   if not any_load]
        height = np.minimum(z['rise_m'], z['clearance_m'])
        reached = height >= criteria.success_height_m
        hold = phases == 'hold'
        supported = z['table_n'] >= criteria.support_threshold_n
        r.update(squeeze_missing=','.join(missing), hold_table_pct=float(100*supported[hold].mean()),
                 final_clearance_cm=float(100*z['clearance_m'][-1]),
                 hold_valid_pct=float(100*z['physical_hold_valid'][hold].mean()))
        if r['physical_success']:
            status = 'success'
        elif not loaded[phases == 'squeeze'].any():
            status = 'no_squeeze_contact'
        elif not reached[(phases == 'lift') | hold].any():
            status = 'below_height'
        elif not reached[-1]:
            status = 'lost_height'
        else:
            status = 'hold_invalid_or_short'
    if 'alpha' in r:
        phases = json.loads(path.with_name('phases.json').read_text())
        for phase in ('lift', 'hold'):
            usage = [x['friction_usage'] for x in phases[phase]['finger'] if x['friction_usage'] is not None]
            r[phase+'_max_mean_friction'] = max(usage, default=None)
    return status


def policy_rows(pair, chosen):
    """Emit every planned arm, retaining even upstream failures in the coverage denominator."""
    base = {k: v for k, v in pair.items() if k != 'replays'}
    replays = {r.get('alpha'): r for r in pair.get('replays', [])}
    for method, a in policies(chosen, pair['fingers']).items():
        r = dict(base, method=method, alpha=a)
        if pair['stage'] == 'complete':
            r.update(replays[a])
        else:
            r['status'] = pair['stage'] + ('_error' if 'error' in pair else '_failed')
        yield r


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        for n in (r['fingers'], 'all'):
            groups[r['split'], n, r['method']].append(r)
    totals = []
    for (split, n, method), group in groups.items():
        eligible = [r for r in group if r.get('dot_success')]
        evaluated = [r for r in eligible if r['stage'] == 'complete']
        success = sum(r['physical_success'] for r in evaluated)
        counts = Counter(r['status'] for r in group)
        summary = dict(split=split, fingers=n, method=method, planned=len(group),
                       dot_success=len(eligible), evaluated=len(evaluated), success=success,
                       strict=sum(r['strict_success'] for r in evaluated),
                       paired_pct=100*success/len(group),
                       transfer_pct=100*success/len(eligible) if eligible else None,
                       errors=sum('error' in r for r in group),
                       invalid_constraints=sum(r['first_invalid_s'] is not None for r in evaluated),
                       overlap=sum(r['max_overlap_mm'] > 0 for r in evaluated),
                       missing_squeeze_pad=sum(bool(r['squeeze_missing']) for r in evaluated),
                       never_all_loaded=sum(r['lift_all_pct'] == 0 for r in evaluated),
                       successes_never_all_loaded=sum(r['physical_success'] and r['lift_all_pct'] == 0
                                                      for r in evaluated))
        for k in ('lift_tip_rmse_n', 'force_rmse_n', 'moment_rmse_nm', 'lift_all_pct'):
            summary[k] = mean(r[k] for r in evaluated) if evaluated else None
        summary.update({f'n_{k}': v for k, v in sorted(counts.items())})
        totals.append(summary)
    return totals


def write_csv(path, rows, columns=None):
    columns = columns or list(dict.fromkeys(k for row in rows for k in row))
    temp = path.with_suffix('.csv.tmp')
    with temp.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def publish(root, pairs, chosen):
    rows, issues, paired = [], [], []
    changes = defaultdict(Counter)
    for pair in sorted(pairs, key=lambda p: (p['object'], p['episode'], p['fingers'])):
        group = {r['method']: r for r in policy_rows(pair, chosen)}
        rows.extend(group.values())
        robot = group.pop('robot_specific')
        if robot['status'] != 'success' or robot['lift_all_pct'] == 0:
            issues.append(robot)
        if pair['stage'] != 'complete':
            continue
        for other in group.values():
            change = int(robot['physical_success']) - int(other['physical_success'])
            for n in (pair['fingers'], 'all'):
                changes[pair['split'], n, other['method']][change] += 1
            paired.append(dict(split=pair['split'], case=pair['case'], fingers=pair['fingers'],
                               baseline=other['method'], success_change=change,
                               tip_rmse_change_n=robot['lift_tip_rmse_n'] - other['lift_tip_rmse_n'],
                               robot_status=robot['status'], baseline_status=other['status']))
    totals = summarize(rows)
    for row in totals:
        if row['method'] != 'robot_specific':
            delta = changes[row['split'], row['fingers'], row['method']]
            row.update(robot_wins=delta[1], robot_losses=delta[-1], ties=delta[0])
    columns = list(dict.fromkeys(k for row in rows for k in row))
    write_csv(root/'summary.csv', rows, columns)
    write_csv(root/'issues.csv', issues, columns)
    write_csv(root/'by_hand.csv', totals)
    write_csv(root/'paired.csv', paired, ['split', 'case', 'fingers', 'baseline', 'success_change',
                                        'tip_rmse_change_n', 'robot_status', 'baseline_status'])
    return totals
