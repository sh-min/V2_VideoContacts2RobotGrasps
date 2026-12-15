"""Paired ablations of the frozen D_surface benchmark. No training or success-based tuning."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import replace
import fcntl
from functools import partial
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
import shutil
import traceback

import mujoco
import numpy as np

from ..files import digest
from ..stage05_lift.episode import object_fingerprint
from . import decomposition, recovery, recovery_batch, refine_sites, surface_sites
from .ablation import load_paired
from .full import checkpoint, episode, read
from .inputs import HANDS
from .physics import changes, evaluate_sites, records, totals
from .placement import DotPlacement
from .prepare import ROOT
from .study import write_csv
from .torque import get_hand

CONTROL = 'D_surface'
KINDS = ('coacd', 'force', 'soft', 'position')


def arms(args):
    methods = {}
    if len(set(args.experiments)) != len(args.experiments):
        raise ValueError('Duplicate experiment')
    if not np.isfinite([*args.forces, args.torsion_mm, args.radius_mm, args.threshold]).all():
        raise ValueError('All method parameters must be finite')
    if (not 0 < args.threshold <= 1 or args.max_parts < 1 or args.radius_mm <= 0.
            or args.torsion_mm <= 0. or args.passes < 1):
        raise ValueError('Invalid geometry, torsion or search parameters')
    for kind in args.experiments:
        if kind == 'force':
            if len(set(args.forces)) != len(args.forces) or not all(.05 <= f <= 5/np.hypot(1,.8) for f in args.forces):
                raise ValueError('Use distinct normal commands from 0.05 through 3.904 N')
            for value in args.forces:
                methods[f'force_{value}N'] = dict(kind=kind, fixed_normal_n=value)
        elif kind == 'coacd':
            methods[kind] = dict(kind=kind, options=dict(threshold=args.threshold, seed=0,
                                                         max_convex_hull=args.max_parts))
        elif kind == 'soft':
            if 2 in args.fingers:
                methods[kind] = dict(kind=kind, torsion_m=args.torsion_mm/1000.)
        else:
            methods[kind] = dict(kind=kind, radius=args.radius_mm/1000., passes=args.passes)
    if not methods:
        raise ValueError('Soft-finger comparison requires the 2-finger hand')
    return methods


def plan(args):
    reference = args.reference.resolve()
    pinned = read(ROOT/'benchmarks/d_surface_v1/config.json')
    original = read(reference/'config.json')
    if (digest(reference/'summary.csv') != pinned['original_summary_sha256']
            or any(original[k] != v for k,v in pinned.items()
                   if k not in ('original_summary_sha256','baseline','reference','control','batch'))):
        raise ValueError('Expected the archived d-surface-v1 run including summary.csv')
    methods = arms(args)
    mode = 'targets' if args.targets_only else 'full'
    config, items, _ = recovery.reference_data(Path(original['reference']), mode)
    if any(config[k] != original[k] for k in ('linkage_sha256','weight','options','budget','shared_alpha',
                                              'reference_manifest','object_folds','reference_summary')):
        raise ValueError('The frozen model or dataset split differs from D_surface')
    objects = set(args.objects or (it['object'] for it in items.values()))
    if not objects <= set(config['object_folds']):
        raise ValueError('Unknown HRDexDB object')
    with (reference/'summary.csv').open(encoding='utf-8-sig') as stream:
        raw = {(r['case'], int(r['fingers'])): r for r in csv.DictReader(stream) if r['method'] == CONTROL}
    if len(raw) != 1624 or len(items) != 406:
        raise ValueError('Incomplete D_surface baseline')
    previous, jobs = {}, []
    for case, item in items.items():
        if item['object'] not in objects:
            continue
        for n in sorted(set(args.fingers)):
            row = raw[case,n]
            old = recovery_batch.baseline_row(reference, item, n, row, mode)
            previous[case,n] = dict(old, method=CONTROL, pose_kind=row['pose_kind'])
            if old['stage'] != 'input' and not (reference/CONTROL/case/f'{n}f/selection.json').is_file():
                raise FileNotFoundError(f'Missing frozen sites for {case}, {n}F')
        for label, spec in methods.items():
            hands = [n for n in sorted(set(args.fingers)) if (spec['kind'] != 'soft' or n == 2)
                     and previous[case,n]['stage'] != 'input']
            if hands:
                jobs.append((label, item, hands))
    if not previous:
        raise ValueError('Empty cohort')
    packages = ['mujoco', 'numpy', 'scipy', 'trimesh']
    if 'coacd' in methods:
        packages.append('coacd')
    if 'coacd' in methods or 'position' in methods:
        packages.append('point-cloud-utils')
    source = Path(__file__).parent
    files = [path for name in ('compare', 'stage03_surface_targets', 'stage05_lift', 'stage06_robot_hand')
             for path in (source.parent/name).glob('*.py')]
    config.update(methods=methods, control=str(reference), control_hash=pinned['original_summary_sha256'],
                  baseline=str(reference/CONTROL), samples=original['samples'],
                  unranked_objects=original['unranked_objects'], objects=sorted(objects),
                  fingers=sorted(set(args.fingers)), packages={p: version(p) for p in packages},
                  code={str(p.relative_to(source.parent)): digest(p) for p in files})
    return config, previous, jobs


def load_demo(baseline, root, item, *, config, spec):
    demo = load_paired(baseline, root, item, contact_source='haco')
    path = root/item['case']/'source.json'
    source = read(path)
    demo.pose_kind = source['pose_kind']
    demo.checked_surfaces = {}
    if spec['kind'] == 'coacd':
        demo.parts, file = decomposition.decompose(demo.vertices, demo.faces, root/'parts', spec['options'])
        decomposition.material_observations(demo)
        # Keep the V1 pose. Record any difference in support height introduced by decomposition.
        bottom = min(float(demo.world(v)[:,2].min()) for v,_ in demo.parts)
        source.update(parts=len(demo.parts), parts_sha256=digest(file), collider_bottom_m=bottom)
        demo.collider_bottom_m = bottom
    elif spec['kind'] == 'position':
        demo.variant_weights, demo.variant_info = recovery.observations(demo, 'D')
    else:
        saved = read(baseline/item['case']/'source.json')
        demo.variant_info = {k:saved[k] for k in ('contact_source','active_frames','active_vertex_samples')}
    checkpoint(path, dict(source, **demo.variant_info))
    return demo


def select(demo, binding, placement, model, config, pair, selection, spec):
    kind = spec['kind']
    if kind == 'coacd':
        if abs(demo.collider_bottom_m) > .001:
            return None, dict(status='collider_height', parts=len(demo.parts),
                              collider_bottom_m=demo.collider_bottom_m, tested=0)
        key = object_fingerprint(model, model.geom('object_collision').id, model.geom('support_surface').id)
        if key not in demo.checked_surfaces:
            demo.checked_surfaces[key] = surface_sites.checked_sites(
                demo, placement, config['samples'], normals_for=partial(decomposition.part_normals, demo.parts))
        _, targets, report = surface_sites.select(
            demo, binding, placement, demo.checked_surfaces[key], config, pair,
            material_prior=np.asarray(selection['sites']['point_object']))
        report.update(parts=len(demo.parts), collider_bottom_m=demo.collider_bottom_m)
        return targets, report
    sites = refine_sites.frozen_sites(demo, binding, selection, placement)
    if kind == 'position':
        return refine_sites.optimize(demo, binding, sites, placement, spec['radius'], spec['passes'])
    if kind == 'soft':
        placement.support = replace(placement.support, torsion_m=spec['torsion_m'])
    support = placement.support.solve(sites['point'], sites['normal'])
    report = dict(status='placed', tested=1, support=support)
    if kind == 'force':
        # Distinguish existence of any equilibrium from equilibrium at this command.
        report['command_support'] = placement.support.solve(sites['point'], sites['normal'],
                                                            fixed_normal_n=spec['fixed_normal_n'])
    return refine_sites.targets(demo, binding, sites), report


def run_hand(root, demo, pair, chosen, folder, *, config, spec):
    pair.update(stage='selection', pose_kind=demo.pose_kind, evidence=demo.variant_info)
    binding = get_hand(pair['fingers'], root)
    frozen = Path(config['baseline'])/pair['case']/folder.name
    selection = read(frozen/'selection.json')
    xml = folder/'scene.xml'
    shutil.copyfile(frozen/'scene.xml', xml)
    model = mujoco.MjModel.from_xml_path(str(xml))
    if spec['kind'] == 'coacd':
        model = decomposition.compound_scene(xml, model, demo.parts)
    placement = DotPlacement(xml, demo, check_surface_gap=spec['kind'] == 'coacd')
    targets, report = select(demo, binding, placement, model, config, pair, selection, spec)
    report.update(experiment=spec, control_selection=digest(frozen/'selection.json'), evidence=demo.variant_info)
    if 'command_support' in report:
        pair['command_balanced'] = report['command_support']['balanced']
    if 'displacement_mm' in report:
        pair['max_move_mm'] = max(report['displacement_mm'])
    if 'parts' in report:
        pair.update(parts=report['parts'], collider_bottom_m=report['collider_bottom_m'])
    prior = dict(status=selection['status'], support=selection['support'])
    options = {k:spec[k] for k in ('fixed_normal_n','torsion_m') if k in spec}
    evaluate_sites(root, demo, pair, chosen, folder, binding, model, placement, prior, targets, report,
                   config['mode'], dot_options=options, frozen_folder=frozen if options else None)
    if pair.get('dot_success') is not None and spec['kind'] == 'force':
        with np.load(folder/'dot/episode.npz') as trace:
            phase = trace['phase']
            mask = (phase == 'lift') | (phase == 'hold')
            if mask.any():
                pair['mean_load_n'] = float(trace['normal_load_n'][mask].mean())
                motors = np.linalg.norm(trace['motor_force_world_n'][mask], axis=-1)
                pair['motor_saturation_fraction'] = float((motors >= placement.support.limit_n-1.e-6).mean())


def needs_retry(pair):
    # Failing to find a collision-free start is an evaluated outcome.
    return bool(pair.get('error')) and not (
        pair['stage'] == 'fit' and pair['error'] == recovery_batch.FIT_FAILURE)


def run_group(root, config, label, item, hands):
    spec = config['methods'][label]
    dest = root/label
    for n in hands:
        file = dest/item['case']/f'{n}f/result.json'
        if file.is_file():
            pair = read(file)
            if needs_retry(pair):
                file.rename(file.with_name('failed_result.json'))
    return episode(Path(config['baseline']), dest, item, dict(shared=config['shared_alpha']), hands=hands,
                   load_demo=partial(load_demo, config=config, spec=spec),
                   run_hand=partial(run_hand, config=config, spec=spec))


def cohort(previous, spec):
    return {k:r for k,r in previous.items() if spec['kind'] != 'soft' or k[1] == 2}


def result(root, label, pair, old, mode):
    if needs_retry(pair):
        raise RuntimeError(f"{label} {pair['case']} {pair['fingers']}F {pair['error']}")
    if any(pair[k] != old[k] for k in ('case','fingers','object','episode','hand','split')):
        raise ValueError('Unmatched checkpoint')
    _, row = records(pair, label, old, None, mode)
    recovery_batch.add_contact_metrics(root, row)
    for key in ('pose_kind', 'command_balanced', 'max_move_mm', 'parts', 'collider_bottom_m',
                'mean_load_n', 'motor_saturation_fraction'):
        if key in pair:
            row[key] = pair[key]
    return row


def force_responses(methods, previous, current):
    """Keep every trial, including cases where squeezing harder loses a lift."""
    levels = sorted((s['fixed_normal_n'], m) for m,s in methods.items() if s['kind'] == 'force')
    if not levels:
        return []
    responses = []
    for key, old in sorted(previous.items()):
        record = dict(case=key[0], fingers=key[1], baseline_dot=old['dot_ok'], baseline_hand=old['hand_ok'])
        successes, lost, attempts = [], False, 0
        for load, label in levels:
            row = current[label][key]
            record[label+'_dot'] = row['dot_ok'] if row['dot_attempted'] else None
            record[label+'_hand'] = row['hand_ok'] if row['hand_evaluated'] else None
            if row['dot_attempted']:
                attempts += 1
                if row['dot_ok']:
                    successes.append(load)
                elif successes:
                    lost = True
        record.update(attempts=attempts, first_success_n=min(successes, default=None),
                      lost_at_higher_force=lost if attempts == len(levels) else None)
        responses.append(record)
    return responses


def publish(root, config, previous, current):
    mode = config['mode']
    fields = dict(placed='DOT 배치', static='정적 평형')
    if mode == 'full':
        fields.update(dot_success='DOT 인양', hand_success='손 인양', assigned_success='지정 접촉',
                      strict_success='엄격 성공')
    lines = ['# D_surface 기준 실험 비교', '',
             '초기화 실패도 분모에 포함한다. Soft Finger는 2지만 비교한다.',
             '힘별 실험은 모든 손끝에 같은 법선력 한 가지를 명령한다. 기준 실험은 여러 하중 후보를 탐색한다.',
             '정적 평형은 허용 범위 내 힘의 존재 여부다. 지정한 하중에서의 평형은 별도로 집계한다.', '',
             '| 실험 | 손 | 방법 | ' + ' | '.join(fields.values()) + ' |',
             '|---|---|---|' + '---:|'*len(fields)]
    flat, groups, comparisons = {}, [], []
    for label, spec in config['methods'].items():
        old = cohort(previous, spec)
        new = current[label]
        if old.keys() != new.keys():
            raise ValueError(f'Incomplete paired results for {label}')
        for side in (old, new):
            for k, row in side.items():
                flat[row['method'], k] = row
        for hand in ['all', *sorted({k[1] for k in old})]:
            pairs = [(old[k], new[k]) for k in sorted(old) if hand == 'all' or k[1] == hand]
            diff = changes(pairs, mode)
            for f in ('placed','balanced','dot_ok','hand_ok'):
                if f+'_lost' in diff:
                    diff[f+'_retained'] = sum(bool(a.get(f) and b.get(f)) for a,b in pairs)
            comparisons.append(dict(experiment=label, fingers=hand, **diff))
            for rows in zip(*pairs):
                method = rows[0]['method']
                stats = dict(experiment=label, fingers=hand, method=method, **totals(rows, mode))
                if mode == 'full':
                    stats['assigned_success'] = sum(bool(r.get('assigned_ok')) for r in rows)
                if method != CONTROL and spec['kind'] == 'force':
                    stats['command_balanced'] = sum(bool(r.get('command_balanced')) for r in rows)
                groups.append(stats)
                scope = '전체' if hand == 'all' else f'{hand}지'
                if hand == 'all' or len(old) > len(rows):
                    scores = [recovery.rate(stats[f], len(rows)) for f in fields]
                    lines.append('| ' + ' | '.join([label, scope, method, *scores]) + ' |')
    lines.extend(['', '## 같은 시연과 손에서의 변화', '',
                  '| 실험 | 항목 | 기존 성공 유지 | 신규 성공 | 기존 성공 중 실패 | 순증 |',
                  '|---|---|---:|---:|---:|---:|'])
    for diff in comparisons:
        if diff['fingers'] != 'all':
            continue
        for f, name in [('placed','DOT 배치'),('balanced','정적 평형'),('dot_ok','DOT 인양'),('hand_ok','손 인양')]:
            if f+'_lost' in diff:
                kept, lost, gained = (diff[f+'_'+s] for s in ('retained','lost','gained'))
                lines.append(f"| {diff['experiment']} | {name} | {recovery.rate(kept, kept+lost)} "
                             f"| {gained} | {lost} | {gained-lost:+d} |")
    for g in groups:
        if g['fingers'] == 'all' and 'command_balanced' in g:
            lines.append(f"\n{g['method']} 지정 하중에서의 평형은 {recovery.rate(g['command_balanced'], g['planned'])}이다.")
    if mode == 'full':
        responses = force_responses(config['methods'], previous, current)
        if responses:
            write_csv(root/'force_response.csv', responses)
            matched = [r for r in responses if r['lost_at_higher_force'] is not None and r['attempts'] > 1]
            if matched:
                lost = sum(r['lost_at_higher_force'] for r in matched)
                lines.append(f"\n모든 하중을 시도한 사례 중 더 높은 하중에서 성공을 잃은 비율은 "
                             f"{recovery.rate(lost,len(matched))}이다.")
    write_csv(root/'summary.csv', [flat[k] for k in sorted(flat)])
    write_csv(root/'by_hand.csv', groups)
    write_csv(root/'paired.csv', comparisons)
    (root/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(root/'report.md')


def evaluate(root, config, previous, jobs, workers):
    recovery.prepare_linkage(root, config)
    current = {m:{k:dict(r, method=m) for k,r in cohort(previous, spec).items() if r['stage']=='input'}
               for m, spec in config['methods'].items()}
    expected = sum(len(hands) for _,_,hands in jobs)
    done = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        tasks = {pool.submit(run_group, root, config, m, it, hands):(m, it['case']) for m,it,hands in jobs}
        try:
            for future in as_completed(tasks):
                method, case = tasks[future]
                try:
                    pairs = future.result()
                except Exception as exc:
                    # Input projection runs before the per-hand error handler.
                    log = root/method/case/'group_error.log'
                    log.parent.mkdir(parents=True, exist_ok=True)
                    with log.open('a', encoding='utf-8') as stream:
                        traceback.print_exc(file=stream)
                    raise RuntimeError(f'{method} {case} failed, see {log}') from exc
                for pair in pairs:
                    key = pair['case'], pair['fingers']
                    if key in current[method]:
                        raise ValueError(f'Duplicate {method} trial for {key}')
                    current[method][key] = result(root, method, pair, previous[key], config['mode'])
                    done += 1
                print(f'[{done}/{expected}] {method} {key[0]}', flush=True)
        except BaseException:
            for future in tasks:
                future.cancel()
            raise
    publish(root, config, previous, current)


def resume_config(root, config, *, check_only):
    """Permit only the two pinned mesh projection repairs on existing runs."""
    path = root/'config.json'
    if not path.is_file():
        raise SystemExit('Missing config.json for resume')
    saved = read(path)
    if saved == config:
        return
    migration = read(Path(__file__).with_name('mesh_retry.json'))
    backups = {'before':'config.before-mesh-retry.json',
               'zero_area_fix':'config.before-thin-triangle-retry.json'}
    source = next((key for key in backups if set(migration[key]) == set(migration['after'])
                   and saved == dict(config, code={**config['code'], **migration[key]})), None)
    if source is None or any(config['code'].get(k) != sha for k, sha in migration['after'].items()):
        raise SystemExit('Resume requires the same inputs, code and settings')
    print('Compatible mesh projection fix. Existing results will be reused.', flush=True)
    if not check_only:
        backup = root/backups[source]
        if backup.exists() and read(backup) != saved:
            raise SystemExit('Unexpected pre-repair configuration backup')
        if not backup.exists():
            checkpoint(backup, saved)
        checkpoint(path, config)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=ROOT/'runs/haco_d_surface_all_full')
    parser.add_argument('--experiments', choices=KINDS, nargs='+', default=list(KINDS))
    parser.add_argument('--forces', type=float, nargs='+', default=[1.,2.5,3.75], help='Normal force per DOT in N')
    parser.add_argument('--torsion-mm', type=float, default=2., help='Soft finger torsional coefficient in mm')
    parser.add_argument('--radius-mm', type=float, default=10., help='Maximum displacement from each D_surface site')
    parser.add_argument('--passes', type=int, default=2)
    parser.add_argument('--threshold', type=float, default=.05, help='CoACD concavity threshold')
    parser.add_argument('--max-parts', type=int, default=32)
    parser.add_argument('--fingers', type=int, choices=list(HANDS), nargs='+', default=list(HANDS))
    parser.add_argument('--objects', nargs='+')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--targets-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--output', type=Path)
    return parser.parse_args(argv)


def main():
    args = arguments()
    if args.workers < 1:
        raise SystemExit('Expected positive workers')
    config, previous, jobs = plan(args)
    name = 'all' if tuple(args.experiments) == KINDS else '_'.join(args.experiments)
    root = (args.output or ROOT/'runs'/f"d_surface_v1_{name}_{config['mode']}").resolve()
    print(root)
    for label, spec in config['methods'].items():
        rows = cohort(previous, spec)
        n = sum(r['stage'] != 'input' for r in rows.values())
        print(f'{label}  {len(rows)} paired cases, {n} eligible, {len(rows)-n} blocked')
    total = sum(len(hands) for _,_,hands in jobs)
    print(f"{total} eligible trials, {config['mode']}", flush=True)
    if args.plan:
        if args.resume:
            resume_config(root, config, check_only=True)
            saved = 0
            for label, item, hands in jobs:
                for n in hands:
                    path = root/label/item['case']/f'{n}f/result.json'
                    if path.is_file():
                        pair = read(path)
                        if needs_retry(pair):
                            continue
                        result(root, label, pair, previous[item['case'], n], config['mode'])
                        saved += 1
            print(f'{saved} reusable checkpoints, {total-saved} pending')
        return
    original = read(args.reference/'config.json')
    inputs = [config['control'], config['reference'], *(original[k] for k in ('baseline','control','batch'))]
    if any(root.is_relative_to(Path(path).resolve()) for path in inputs):
        raise SystemExit('Choose an output outside the original inputs')
    if not args.resume:
        if root.exists():
            raise SystemExit('Use --resume or a fresh --output')
        root.mkdir(parents=True)
    elif not root.is_dir():
        raise SystemExit('Missing output directory for resume')
    with (root/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            resume_config(root, config, check_only=False)
        else:
            checkpoint(root/'config.json', config)
        evaluate(root, config, previous, jobs, args.workers)


if __name__ == '__main__':
    main()
