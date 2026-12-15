"""Compare V2, static reranking (B) and archived Stage 3 contacts (C) on matched recordings."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
from functools import partial
from pathlib import Path
import shutil

import mujoco as mj
import numpy as np

from ..files import digest, save_npz
from .ablation import baseline_rows, describe, load_paired, pct
from .dot_selection import archive_index, select_b, select_c, v2_pool
from .dots import fit_targets, measure_dots
from .fit import make_scene
from .full import checkpoint, episode, read, replay_hand
from .inputs import HANDS
from .placement import DotPlacement
from .prepare import ROOT
from .study import write_csv
from .torque import get_hand

ARCHIVE = ROOT.parent/'VideoContacts2RobotGrasps/runs/stage03_dot_sets_smfyer97'


def metrics(report):
    support = report.get('support', {})
    return dict(placement=report['status'], placed=report['status'] == 'placed',
                balanced=support.get('balanced'), residual=support.get('residual'),
                force_error_n=support.get('force_error_n'), torque_error_nm=support.get('torque_error_nm'))


def run_hand(root, demo, pair, chosen, folder, *, baseline, entries, mode, options, budget):
    n = pair['fingers']
    pair['stage'] = 'selection'
    binding = get_hand(n, root)
    xml, model = make_scene(demo, binding, folder)
    placement = DotPlacement(xml, demo)
    pool, anchors, prior = v2_pool(demo, binding, placement)
    original = baseline/pair['case']/folder.name/'targets.npz'
    if original.is_file():
        with np.load(original, allow_pickle=False) as saved:
            if (anchors is None or not np.array_equal(anchors, saved['point_object'])
                    or not np.array_equal(saved['finger_names'], binding.finger_names)
                    or str(saved['model_sha256']) != binding.hand.entry['source']['model_sha256']):
                raise ValueError('Reconstructed V2 targets or hand model differ from baseline')
    pair['prior'] = metrics(prior)
    if root.name == 'B':
        targets, report = select_b(demo, binding, placement, pool, anchors, options=options, budget=budget)
    else:
        targets, report = select_c(demo, binding, placement, entries[n])
        report['archive'] = entries[n]
    evaluate_sites(root, demo, pair, chosen, folder, binding, model, placement, prior, targets, report, mode)


def evaluate_sites(root, demo, pair, chosen, folder, binding, model, placement, prior, targets, report, mode,
                   *, dot_options=None, frozen_folder=None):
    """Use identical reporting, fit, DOT search and transfer for every selector."""
    support = placement.support
    report.update(method=root.name, baseline=prior, com_m=support.com.tolist(),
                  weight_up_object_n=support.weight_up.tolist(), object_radius_m=support.length_m,
                  mu=support.mu, min_normal_n=support.min_normal_n, force_limit_n=support.limit_n,
                  radius_m=placement.radius_m, alignment_m=placement.alignment_m)
    if targets is not None:
        # Keep the proposal available for inspection even if fitting later fails.
        report['sites'] = {k: np.asarray(targets[k]).tolist() for k in (
            'finger_names', 'human_fingers', 'point_object', 'normal_object',
            'triangle_id', 'barycentric', 'source_frame_ids_per_finger', 'alignment_m')}
    checkpoint(folder/'selection.json', report)
    pair.update(selection=dict(metrics(report), tested=report.get('tested')), stage='targets')
    if targets is None:
        pair['status'] = report['status']
        return
    targets.update(selection_sha256=digest(folder/'selection.json'), selection_method=root.name)
    if mode == 'targets':
        save_npz(folder/'targets.npz', targets)
        pair['stage'] = 'targets_ready'
        return
    if mode == 'full':
        if frozen_folder is None:
            fit_targets(folder, model, demo, binding, targets, pair)
        else:
            pair['stage'] = 'fit'
            source = read(frozen_folder/'result.json')
            if source['stage'] == 'fit':
                pair.update(error=source['error'])
                return
            with np.load(frozen_folder/'targets.npz') as old:
                if (str(old['trajectory_sha256']) != digest(frozen_folder/'fit.npz')
                        or str(old['selection_sha256']) != digest(frozen_folder/'selection.json')
                        or any(not np.array_equal(old[k], targets[k]) for k in (
                            'point_object', 'normal_object', 'finger_names', 'geometry_sha256', 'model_sha256'))):
                    raise ValueError('D_surface fit or targets changed')
            shutil.copyfile(frozen_folder/'fit.npz', folder/'fit.npz')
            targets['trajectory_sha256'] = digest(folder/'fit.npz')
            pair['fit_max_mm'] = source['fit_max_mm']
    measure_dots(folder, model, demo, binding, targets, pair, **(dot_options or {}))
    if mode == 'full':
        replay_hand(root, demo, pair, chosen, shared_only=True)
    else:
        pair['status'] = pair['dot_result']


def run_episode(baseline, root, item, hands, entries, config):
    run = partial(run_hand, baseline=baseline, entries=entries, mode=config['mode'],
                  options=config['options'], budget=config['budget'])
    return episode(baseline, root, item, dict(shared=config['shared_alpha']), hands=hands,
                   load_demo=partial(load_paired, contact_source='haco'), run_hand=run)


def records(pair, method, reference, entry, mode):
    """Keep upstream failures and the matched V2 outcome, including missing archive sites."""
    ref = dict(reference, **pair.get('prior', {}))
    if pair['stage'] == 'complete':
        replay, = pair['replays']
        pair = dict(pair, **replay)
    row = describe(pair, method, mode == 'targets')
    row.update(pair.get('selection', {}))
    row['targets_ok'] = bool(row.get('placed'))
    if entry and method == 'C':
        row.update({k: entry[k] for k in ('archive_hand', 'archive_dir', 'archive_status',
                                          'archive_prior', 'archive_balanced')})
    for r, label in ((ref, 'V2'), (row, method)):
        r.pop('contact_source', None)
        r.update(method=label, in_archive=entry is not None)
        if r['stage'] == 'input':
            r.update(placement='input_blocked', placed=False)
        if mode == 'dot':
            for key in ('hand_evaluated', 'hand_ok', 'strict_ok', 'trace', 'lift_tip_rmse_n'):
                r.pop(key, None)
            if r['dot_attempted']:
                r.update(stage='dot', status=r['dot_result'], error='')
    return ref, row


def totals(rows, mode):
    def count(key):
        return sum(bool(r.get(key)) for r in rows)
    size = len(rows)
    placed, balanced = count('placed'), count('balanced')
    out = dict(planned=size, input_blocked=sum(r['stage'] == 'input' for r in rows),
               targets=count('targets_ok'), placed=placed, placed_pct=pct(placed, size),
               static=balanced, static_pct=pct(balanced, size),
               static_given_placed_pct=pct(balanced, placed),
               selection_errors=sum(r['stage'] == 'selection' for r in rows))
    if mode != 'targets':
        out.update(dot_attempts=count('dot_attempted'), dot_success=count('dot_ok'),
                   dot_pct=pct(count('dot_ok'), count('dot_attempted')),
                   dot_overall_pct=pct(count('dot_ok'), size),
                   fit_errors=sum(r['stage'] == 'fit' for r in rows),
                   runtime_errors=sum(r['stage'] in ('dot', 'native') and bool(r['error']) for r in rows))
        for status in (True, False):
            subset = [r for r in rows if r.get('balanced') is status and r['dot_attempted']]
            successes = sum(r['dot_ok'] for r in subset)
            prefix = 'balanced' if status else 'unbalanced'
            out[prefix+'_attempts'] = len(subset)
            out[prefix+'_dot_success'] = successes
            out[prefix+'_dot_pct'] = pct(successes, len(subset))
    if mode == 'full':
        out.update(evaluated=count('hand_evaluated'), hand_success=count('hand_ok'),
                   transfer_pct=pct(count('hand_ok'), count('dot_ok')),
                   overall_pct=pct(count('hand_ok'), size), strict_success=count('strict_ok'))
    return out


def changes(pairs, mode):
    result = dict(planned=len(pairs))
    fields = ['placed', 'balanced']
    if mode != 'targets':
        fields.append('dot_ok')
        tried = [(a, b) for a, b in pairs if a['dot_attempted'] and b['dot_attempted']]
        result.update(common_attempts=len(tried),
                      left_dot_success=sum(a['dot_ok'] for a, _ in tried),
                      right_dot_success=sum(b['dot_ok'] for _, b in tried))
    if mode == 'full':
        fields.append('hand_ok')
        common = [(a, b) for a, b in pairs if a['hand_evaluated'] and b['hand_evaluated']]
        result.update(common_evaluated=len(common), left_hand_success=sum(a['hand_ok'] for a, _ in common),
                      right_hand_success=sum(b['hand_ok'] for _, b in common))
    for field in fields:
        result[field+'_gained'] = sum(not a.get(field) and bool(b.get(field)) for a, b in pairs)
        result[field+'_lost'] = sum(bool(a.get(field)) and not b.get(field) for a, b in pairs)
    return result


def publish(root, results, methods, mode, *, cohorts=None):
    """Use all of V2 for B and a separate paired subset for comparisons involving C."""
    rows, groups, pairs = [], defaultdict(list), defaultdict(list)
    for key, arms in sorted(results.items()):
        rows.extend(arms[label] for label in ['V2', *methods] if label in arms)
        scopes = cohorts(arms) if cohorts else []
        if cohorts is None:
            if 'B' in arms:
                scopes.append(('v2', ['V2', 'B']))
            if 'C' in arms and all(m in arms for m in methods):
                scopes.append(('stage03', ['V2', *methods]))
        for scope, labels in scopes:
            for split in ('all', arms['V2']['split']):
                for n in ('all', key[1]):
                    for j, right in enumerate(labels):
                        groups[scope, split, n, right].append(arms[right])
                        for left in labels[:j]:
                            pairs[scope, split, n, left, right].append((arms[left], arms[right]))
    summary = [dict(scope=s, split=t, fingers=n, method=m, **totals(group, mode))
               for (s, t, n, m), group in groups.items()]
    paired = [dict(scope=s, split=t, fingers=n, left=a, right=b, **changes(group, mode))
              for (s, t, n, a, b), group in pairs.items()]
    if rows:
        write_csv(root/'summary.csv', rows)
    if summary:
        write_csv(root/'by_hand.csv', summary)
        write_csv(root/'paired.csv', paired)
    return summary


def evaluate(args, config, baseline, archive):
    root, mode = args.output, config['mode']
    if args.resume:
        if read(root/'config.json') != config:
            raise ValueError('Changed input, archive or settings. Use a fresh --output.')
    else:
        checkpoint(root/'config.json', config)
    results = defaultdict(dict)
    settings = {k: config[k] for k in ('shared_alpha', 'options', 'budget', 'mode')}

    def collect(method, group):
        for pair in group:
            key = pair['case'], pair['fingers']
            if method in results[key]:
                raise ValueError(f'Duplicate result for {key} {method}')
            ref, row = records(pair, method, baseline[key], archive.get(key), mode)
            if 'V2' in results[key] and results[key]['V2'].get('placement') != ref.get('placement'):
                raise ValueError(f'Baseline feasibility differs between arms for {key}')
            results[key].update(V2=ref, **{method: row})

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {}
        for method in args.methods:
            folder = root/method
            folder.mkdir(exist_ok=True)
            linkage = folder/'native_linkage_table.npz'
            if not linkage.exists():
                tmp = folder/'linkage.tmp'
                shutil.copyfile(args.baseline/linkage.name, tmp)
                tmp.replace(linkage)
            if digest(linkage) != config['linkage_sha256']:
                raise ValueError('Changed Robotiq linkage')
            for item in config['recordings']:
                case = item['case']
                hands = [n for n in args.fingers if method == 'B' or (case, n) in archive]
                if not hands:
                    continue
                entries = {n: archive[case, n] for n in hands} if method == 'C' else {}
                blocked = [baseline[case, n]['stage'] == 'input' for n in hands]
                if any(blocked):
                    if not all(blocked):
                        raise ValueError(f'Inconsistent V2 inputs for {case}')
                    collect(method, [dict(item, fingers=n, hand=HANDS[n], stage='input',
                                          error=baseline[case, n]['error']) for n in hands])
                    continue
                future = pool.submit(run_episode, args.baseline, folder, item, hands, entries, settings)
                jobs[future] = method, case
        for i, future in enumerate(as_completed(jobs), 1):
            method, case = jobs[future]
            group = future.result()
            collect(method, group)
            flags = [f"{p['fingers']}f=" + (p['error'] if 'error' in p else
                     p.get('dot_result', p.get('selection', {}).get('placement', p['stage']))) for p in group]
            print(f'[{i}/{len(jobs)}] {method} {case}', *flags, flush=True)
            if i % 40 == 0:
                publish(root, results, args.methods, mode)
    for method in args.methods:
        expected = baseline if method == 'B' else archive
        if {k for k, arms in results.items() if method in arms} != set(expected):
            raise ValueError(f'Incomplete {method} comparison')
    for row in publish(root, results, args.methods, mode):
        if row['split'] == row['fingers'] == 'all':
            print(row, flush=True)
    print('Results', root/'summary.csv', root/'by_hand.csv', root/'paired.csv')
    if any(r['stage'] == 'selection' for arms in results.values() for r in arms.values()):
        raise RuntimeError('Selection errors recorded. Check summary.csv and per-hand error.log files.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--methods', nargs='+', choices=('B', 'C'), default=['B', 'C'])
    parser.add_argument('--baseline', type=Path, default=ROOT/'runs/full_alpha')
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--objects', nargs='+')
    parser.add_argument('--fingers', type=int, nargs='+', choices=HANDS, default=list(HANDS))
    parser.add_argument('--options', type=int, default=6, choices=range(1, 9))
    parser.add_argument('--budget', type=int, default=24)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--plan', action='store_true', help='Only read manifests and count comparable pairs')
    stop = parser.add_mutually_exclusive_group()
    stop.add_argument('--targets-only', action='store_true', help='Select DOTs and evaluate static equilibrium')
    stop.add_argument('--dot-only', action='store_true', help='Lift with DOTs without IK or hand replay')
    args = parser.parse_args()
    mode = 'targets' if args.targets_only else 'dot' if args.dot_only else 'full'
    args.methods = sorted(set(args.methods))
    args.fingers = sorted(set(args.fingers))
    args.baseline, args.archive = args.baseline.resolve(), args.archive.resolve()
    args.output = (args.output or ROOT/'runs'/f"physics_{''.join(args.methods).lower()}_{mode}").resolve()
    if args.workers < 1 or args.budget < 1 or any(args.output.is_relative_to(path)
                                                 for path in (args.baseline, args.archive)):
        parser.error('Use positive workers and budget and a new output outside both inputs')
    previous = read(args.baseline/'config.json')
    alpha = previous['alpha']['shared']
    if (previous['substeps'], previous['control_ms'], previous['leap_cap'], previous['mujoco']) != (
            8, 2., .52, mj.__version__):
        parser.error('Baseline and current simulator settings differ')
    items = [r for r in previous['recordings'] if not args.objects or r['object'] in args.objects]
    if not items or (args.objects and set(args.objects) != {r['object'] for r in items}):
        parser.error('Unknown baseline object')
    cases = {r['case'] for r in items}
    if len(cases) != len(items) or any(
            r['case'] != f"{r['object']}/{r['episode']}" or r['object'] in ('', '.', '..')
            or Path(r['object']).name != r['object'] or not isinstance(r['episode'], int) for r in items):
        parser.error('Invalid recording manifest')
    summary = args.baseline/'summary.csv'
    refs = baseline_rows(summary, items, alpha, mode == 'targets')
    baseline = {key: value for key, value in refs.items() if key[1] in args.fingers}
    archive = {}
    if 'B' in args.methods:
        print('B planned', len(baseline), 'input blocked', sum(r['stage']=='input' for r in baseline.values()))
    if 'C' in args.methods:
        archive = archive_index(args.archive, cases, args.fingers)
        if not archive:
            parser.error('No archived HRDexDB hand/episode combinations match these filters')
        placed = [key for key, entry in archive.items() if entry['archive_status'] == 'placed']
        print('C planned', len(archive), 'archive placed', len(placed),
              'with V2 input', sum(baseline[key]['stage']!='input' for key in placed),
              '3F mapping shadow_dexee ->', HANDS[3])
    print('Mode', mode, 'shared alpha', alpha, 'output', args.output, flush=True)
    if args.plan:
        return
    config = dict(mode=mode, baseline=str(args.baseline), baseline_sha256=digest(summary),
                  config_sha256=digest(args.baseline/'config.json'), archive=list(archive.values()),
                  linkage_sha256=digest(args.baseline/'native_linkage_table.npz'), recordings=items,
                  methods=args.methods, fingers=args.fingers, options=args.options, budget=args.budget,
                  shared_alpha=alpha, mujoco=mj.__version__, substeps=8, control_ms=2., leap_cap=.52)
    if args.resume:
        if not (args.output/'config.json').is_file():
            parser.error('No checkpoint to resume')
    else:
        if args.output.exists():
            parser.error('Use --resume or a new output directory')
        args.output.mkdir(parents=True)
    with (args.output/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(args, config, baseline, archive)


if __name__ == '__main__':
    main()
