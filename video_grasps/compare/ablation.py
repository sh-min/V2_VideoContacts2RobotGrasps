"""Paired comparison of HRDexDB contact sources against a completed full_alpha run."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import fcntl
from functools import partial
from pathlib import Path
import shutil

import mujoco as mj
import numpy as np

from ..files import digest, save_npz
from .full import checkpoint, compare, episode, read
from .inputs import Demo, HANDS, PROXIMITY_M
from .prepare import ROOT
from .study import write_csv
from .torque import get_hand


VARIANTS = ('geometry_only', 'hrdex_proximity')
BASE = 'haco_geometry'


def load_paired(baseline, root, item, *, contact_source=None):
    """Use the exact baseline frames, geometry and resting pose, including reconstructed poses."""
    saved = read(baseline/item['case']/'source.json')
    if any(saved[key] != value for key, value in item.items()):
        raise ValueError('Recording and baseline manifest differ')
    source = contact_source or root.name
    demo = Demo.from_recording(Path(saved['recording']), Path(saved['pose']), item['episode'],
                               contact_source=source)
    if any(saved['files'][name] != sha for name, sha in demo.hashes.items()):
        raise ValueError('Baseline geometry or settled pose has changed')
    info = dict(saved, files=demo.hashes, contact_source=source,
                human_digit_order=['thumb', 'index', 'middle', 'ring', 'little'],
                active_frames=[int(np.unique(t).size) for _, t in demo.clouds],
                active_vertex_samples=[len(x) for x, _ in demo.clouds])
    if source == 'hrdex_proximity':
        info['proximity_m'] = PROXIMITY_M
    checkpoint(root/item['case']/'source.json', info)
    return demo


def only_targets(root, demo, pair, chosen, folder):
    pair['stage'] = 'targets'
    targets = demo.targets(get_hand(pair['fingers'], root))
    save_npz(folder/'targets.npz', targets)
    pair['stage'] = 'targets_ready'


def describe(row, source, quick):
    """Represent upstream failures explicitly. Never infer a DOT attempt from target availability."""
    result = {k: row[k] for k in ('case', 'object', 'episode', 'split', 'fingers', 'hand', 'stage')}
    result.update(contact_source=source, error=row.get('error', ''),
                  targets_ok=row['stage'] in ('targets_ready', 'fit', 'dot', 'native', 'complete'))
    if quick:
        if result['targets_ok']:
            result.update(stage='targets_ready', error='')
        return result
    result.update(dot_attempted=row.get('dot_success') is not None,
                  dot_ok=bool(row.get('dot_success')), dot_result=row.get('dot_result'),
                  fit_max_mm=row.get('fit_max_mm'), hand_evaluated=row['stage'] == 'complete',
                  hand_ok=bool(row.get('physical_success')), strict_ok=bool(row.get('strict_success')),
                  status=row.get('status') or (row['stage'] + ('_error' if result['error'] else '_failed')),
                  trace=row.get('trace'), lift_tip_rmse_n=row.get('lift_tip_rmse_n'))
    if result['trace'] and source != BASE:
        result['trace'] = f"{source}/{result['trace']}"
    return result


def baseline_rows(path, items, alpha, quick):
    expected = {(item['case'], n): item for item in items for n in HANDS}
    rows = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for r in csv.DictReader(stream):
            if r['method'] != 'shared':
                continue
            r['fingers'], r['episode'] = int(r['fingers']), int(r['episode'])
            key = r['case'], r['fingers']
            if key not in expected:
                continue
            if (key in rows or r['hand'] != HANDS[r['fingers']] or float(r['alpha']) != alpha
                    or any(r[k] != expected[key][k] for k in ('object', 'episode', 'split'))):
                raise ValueError(f'Inconsistent baseline for {key}')
            for field in ('dot_success', 'physical_success', 'strict_success'):
                r[field] = {'': None, 'True': True, 'False': False}[r[field]]
            if (r['stage'] == 'complete') != (r['physical_success'] is not None):
                raise ValueError(f'Incomplete native result for {key}')
            rows[key] = describe(r, BASE, quick)
    if set(rows) != set(expected):
        raise ValueError('The baseline must contain every requested demonstration and hand')
    return rows


def run_variant(baseline, root, item, alpha, quick):
    runner = only_targets if quick else partial(compare, shared_only=True)
    records = episode(baseline, root, item, dict(shared=alpha), load_demo=load_paired, run_hand=runner)
    group = []
    for pair in records:
        if pair['stage'] == 'input':
            raise ValueError(f"Input mismatch for {item['case']}: {pair['error']}")
        if pair['stage'] == 'complete':
            replay, = pair['replays']
            if replay['alpha'] != alpha:
                raise ValueError('Unexpected controller setting')
            pair.update(replay)
        group.append(describe(pair, root.name, quick))
    return group


def pct(n, d):
    return 100*n/d if d else None


def summarize(group, quick):
    def count(k):
        return sum(r[k] for r in group)
    total = len(group)
    result = dict(planned=total, input_blocked=sum(r['stage'] == 'input' for r in group),
                  missing_evidence=sum('Missing contact evidence' in r['error'] for r in group),
                  targets=count('targets_ok'), targets_pct=pct(count('targets_ok'), total))
    if not quick:
        result.update(dot_attempts=count('dot_attempted'), dot_success=count('dot_ok'),
                      dot_pct=pct(count('dot_ok'), count('dot_attempted')),
                      dot_overall_pct=pct(count('dot_ok'), total),
                      evaluated=count('hand_evaluated'), hand_success=count('hand_ok'),
                      transfer_pct=pct(count('hand_ok'), count('dot_ok')),
                      overall_pct=pct(count('hand_ok'), total), strict_success=count('strict_ok'),
                      runtime_errors=sum(r['stage'] in ('dot', 'native') and bool(r['error']) for r in group))
    return result


def paired_counts(pairs, quick):
    counts = dict(planned=len(pairs))
    for key in (['targets_ok'] if quick else ['targets_ok', 'dot_ok', 'hand_ok']):
        counts[key+'_gained'] = sum(not a[key] and b[key] for a, b in pairs)
        counts[key+'_lost'] = sum(a[key] and not b[key] for a, b in pairs)
    missing = [(a, b) for a, b in pairs if 'Missing contact evidence' in a['error']]
    counts.update(baseline_missing=len(missing), missing_recovered=sum(b['targets_ok'] for _, b in missing))
    if not quick:
        common = [(a, b) for a, b in pairs if a['hand_evaluated'] and b['hand_evaluated']]
        counts.update(recovered_dot_success=sum(b['dot_ok'] for _, b in missing),
                      recovered_hand_success=sum(b['hand_ok'] for _, b in missing),
                      common_evaluated=len(common),
                      baseline_transfer_pct=pct(sum(a['hand_ok'] for a, _ in common), len(common)),
                      variant_transfer_pct=pct(sum(b['hand_ok'] for _, b in common), len(common)))
    return counts


def publish(root, baseline, variants, quick):
    rows, groups, matched = [], defaultdict(list), defaultdict(list)
    for key, ref in sorted(baseline.items()):
        # Publish only matched episodes during a partial run.
        if not all(key in v for v in variants.values()):
            continue
        for r in [ref, *(v[key] for v in variants.values())]:
            row = dict(r)
            if r is not ref:
                for flag in (['targets_ok'] if quick else ['targets_ok', 'dot_ok', 'hand_ok']):
                    row[flag+'_change'] = int(r[flag]) - int(ref[flag])
            rows.append(row)
            for split in ('all', r['split']):
                for hand in ('all', r['fingers']):
                    index = split, hand, r['contact_source']
                    groups[index].append(r)
                    if r is not ref:
                        matched[index].append((ref, r))
    totals = [dict(split=s, fingers=n, contact_source=c, **summarize(g, quick))
              for (s, n, c), g in groups.items()]
    changes = [dict(split=s, fingers=n, contact_source=c, **paired_counts(g, quick))
               for (s, n, c), g in matched.items()]
    if rows:
        write_csv(root/'summary.csv', rows)
        write_csv(root/'by_hand.csv', totals)
        write_csv(root/'paired.csv', changes)
    return totals


def evaluate(args, config, baseline):
    root = args.output
    if args.resume:
        if read(root/'config.json') != config:
            raise ValueError('Resume requires the same baseline, settings and recordings')
    else:
        checkpoint(root/'config.json', config)
    variants = {name: {} for name in VARIANTS}
    for name in variants:
        folder = root/name
        folder.mkdir(exist_ok=True)
        table = folder/'native_linkage_table.npz'
        if not table.exists():
            temp = folder/'linkage.tmp'
            shutil.copyfile(args.baseline/table.name, temp)
            temp.replace(table)
        if digest(table) != config['linkage_sha256']:
            raise ValueError('Different Robotiq linkage')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = []
        for item in config['recordings']:
            key = item['case']
            refs = [baseline[key, n] for n in HANDS]
            blocked = [r['stage'] == 'input' for r in refs]
            if any(blocked) and not all(blocked):
                raise ValueError(f'Inconsistent baseline input failures for {key}')
            for name, results in variants.items():
                if all(blocked):
                    # A contact change cannot fix a missing common resting pose.
                    for r in refs:
                        results[key, r['fingers']] = dict(r, contact_source=name)
                    continue
                jobs.append(pool.submit(run_variant, args.baseline, root/name, item,
                                        config['shared_alpha'], args.targets_only))
        for i, future in enumerate(as_completed(jobs), 1):
            group = future.result()
            for row in group:
                variants[row['contact_source']][row['case'], row['fingers']] = row
            print(f"[{i}/{len(jobs)}] {row['case']} {row['contact_source']}"
                  f"  targets={sum(r['targets_ok'] for r in group)}/{len(group)}", flush=True)
            if i % 40 == 0:
                publish(root, baseline, variants, args.targets_only)
    if any(set(v) != set(baseline) for v in variants.values()):
        raise ValueError('Incomplete comparison')
    for row in publish(root, baseline, variants, args.targets_only):
        if row['fingers'] == 'all' and row['split'] in ('all', 'unseen'):
            print(row, flush=True)
    print('Results', root/'by_hand.csv', root/'paired.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=ROOT/'runs/full_alpha')
    parser.add_argument('--targets-only', action='store_true', help='Stop after selecting contact sites')
    parser.add_argument('--objects', nargs='+', help='Restrict the baseline by object ID')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--plan', action='store_true', help='Read baseline counts without running trials')
    args = parser.parse_args()
    args.baseline = args.baseline.resolve()
    name = 'ablation_targets' if args.targets_only else 'ablation_contacts'
    args.output = (args.output or ROOT/'runs'/name).resolve()
    if args.workers < 1 or args.output.is_relative_to(args.baseline):
        parser.error('Use positive workers and an output outside the baseline')
    previous = read(args.baseline/'config.json')
    alpha = previous['alpha']['shared']
    if (previous['substeps'], previous['control_ms'], previous['leap_cap'], previous['mujoco']) != (
            8, 2., .52, mj.__version__):
        parser.error('Baseline and current simulator settings differ')
    items = previous['recordings']
    if args.objects:
        items = [it for it in items if it['object'] in args.objects]
        if set(args.objects) != {it['object'] for it in items}:
            parser.error('Unknown baseline object')
    if not items or len({it['case'] for it in items}) != len(items) or any(
            it['case'] != f"{it['object']}/{it['episode']}" or Path(it['case']).is_absolute()
            or '..' in Path(it['case']).parts for it in items):
        parser.error('Invalid episode manifest')
    summary = args.baseline/'summary.csv'
    baseline = baseline_rows(summary, items, alpha, args.targets_only)
    config = dict(baseline=str(args.baseline), baseline_sha256=digest(summary),
                  linkage_sha256=digest(args.baseline/'native_linkage_table.npz'),
                  source_config_sha256=digest(args.baseline/'config.json'), recordings=items,
                  variants=list(VARIANTS), proximity_m=PROXIMITY_M, targets_only=args.targets_only,
                  shared_alpha=alpha, mujoco=mj.__version__)
    print('Baseline', summarize(list(baseline.values()), args.targets_only), flush=True)
    print('Variants', VARIANTS, 'output', args.output, flush=True)
    if args.plan:
        return
    if args.resume:
        if not (args.output/'config.json').is_file():
            parser.error('No ablation checkpoint to resume')
    else:
        if args.output.exists():
            parser.error('Use --resume or a new output directory')
        args.output.mkdir(parents=True)
    with (args.output/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(args, config, baseline)


if __name__ == '__main__':
    main()
