"""Train and compare FK-only and physics-guided attention against the frozen B/C study."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import fcntl
from functools import partial
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
import shutil

import mujoco
import numpy as np

from ..files import digest
from ..stage03_surface_targets.dot_sets import screen
from .ablation import load_paired
from .attention_training import bank_path, folds, make_bank, train_and_rank
from .dot_selection import fixed_set
from .fit import make_scene
from .full import checkpoint, episode, read
from .inputs import HANDS
from .physics import changes, evaluate_sites, publish, records
from .placement import DotPlacement
from .prepare import ROOT
from .torque import get_hand

ARMS = ('K', 'KP')


def previous_results(path, mode):
    rows = defaultdict(dict)
    with path.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            n = row['fingers'] = int(row['fingers'])
            row['episode'] = int(row['episode'])
            method = row['method']
            arms = rows[row['case'], n]
            if (method not in ('V2','B','C') or method in arms or row['hand'] != HANDS[n]
                    or row['stage'] == 'selection'):
                raise ValueError('Expected completed, unique B/C results')
            for key in ('in_archive','targets_ok','placed','balanced','dot_attempted','dot_ok',
                        'hand_evaluated','hand_ok','strict_ok','archive_balanced','archive_prior'):
                row[key] = {'True': True, 'False': False, '': None}[row[key]]
            if mode != 'full':
                for key in ('hand_evaluated','hand_ok','strict_ok','trace','lift_tip_rmse_n'):
                    row.pop(key)
                if row['dot_attempted']:
                    row.update(stage='dot', status=row['dot_result'], error='')
            if mode == 'targets':
                for key in ('dot_attempted','dot_ok','dot_result','fit_max_mm','status'):
                    row.pop(key)
                if row['placed']:
                    row.update(stage='targets_ready', error='')
            arms[method] = row
    for key, arms in rows.items():
        if not {'V2','B'} <= arms.keys() or ('C' in arms) != arms['V2']['in_archive']:
            raise ValueError(f'Incomplete B/C results for {key}')
        if arms['V2']['placed'] and not arms['B']['placed']:
            raise ValueError('A V2 winner was missing from the common candidate pool')
    return rows


def cohorts(arms):
    if not all(m in arms for m in ARMS):
        return []
    methods = ['V2', 'B', *ARMS]
    groups = [('v2', methods)]
    if arms['V2']['placed']:
        groups.append(('same_candidates', methods))
    if 'C' in arms:
        groups.append(('stage03', ['V2', 'B', 'C', *ARMS]))
    return groups


def write_report(root, config, rows, totals):
    mode = config['mode']
    lines = ['# 접촉점 선정 방식 비교', '',
             f"물체 {len(config['object_folds'])}종을 물체별로 나눠 물리 분기의 예측을 평가했다. "
             f"KP의 물리 점수 가중치는 {config['weight']:g}이다.",
             'K는 로봇 손끝 자세와 영상 후보 점수를 사용한다. KP는 같은 점수에 예측한 평형 잔차의 log(1 + 잔차)를 더한다.',
             'V2·B·C는 이전 실험 기록이다. C의 3지 접촉점은 DexEE에서 선택해 Wonik 순서로 재배열했다.', '']
    if mode == 'dot':
        lines.extend(['K와 KP는 IK를 건너뛴다. 기존 방식은 IK 이후의 DOT 시도를 집계했다. '
                      '동일 시도 비교는 paired.csv의 common_attempts에서 확인한다.', ''])
    if mode == 'full':
        lines.extend([f"네 손에 공통 α = {config['shared_alpha']}를 적용했다. 전달률의 분모는 DOT 인양 성공 수다. "
                      '최종 성공은 물리 인양 기준이다. 엄격한 성공 수는 별도로 표시한다.', ''])
    columns = ['손','방식','전체','배치','정적 평형']
    if mode != 'targets':
        columns.append('DOT 성공/시도')
    if mode == 'full':
        columns.extend(['전달 성공/DOT 성공','최종 성공/전체','엄격한 성공'])

    def ratio(a, b):
        return f'{a}/{b} ({100*a/b:.1f}%)' if b else '—'

    for scope, title in [('v2','전체 계획'), ('same_candidates','V2 선택점을 포함한 공통 후보'),
                         ('stage03','C 기록이 있는 동일한 시연과 손')]:
        selected = [t for t in totals if t['scope'] == scope and t['split'] == 'all']
        if not selected:
            continue
        lines.extend(['## '+title, '', '| '+' | '.join(columns)+' |', '|'+'---|'*len(columns)])
        for n in ['all', *HANDS]:
            for t in selected:
                if t['fingers'] != n:
                    continue
                fields = ['전체' if n == 'all' else f'{n}지', t['method'], t['planned'], t['placed'], t['static']]
                if mode != 'targets':
                    fields.append(ratio(t['dot_success'], t['dot_attempts']))
                if mode == 'full':
                    fields += [ratio(t['hand_success'], t['dot_success']),
                               ratio(t['hand_success'], t['planned']), t['strict_success']]
                lines.append('| '+' | '.join(map(str, fields))+' |')
        lines.append('')
    pairs = [(arms['K'], arms['KP']) for arms in rows.values() if arms['K']['placed'] and arms['KP']['placed']]
    diff = changes(pairs, mode)
    changed = sum(k['winner'] != kp['winner'] for k, kp in pairs)
    lines.extend(['## 물리 점수를 추가한 효과', '',
                  f'K와 KP가 모두 배치한 {len(pairs)}건 중 {changed}건에서 선택이 달라졌다.', ''])
    for key, label in [('balanced','정적 평형'), ('dot_ok','DOT 인양'), ('hand_ok','로봇손 인양')]:
        if key+'_gained' in diff:
            lines.append(f"- {label}은 KP에서 새로 성공한 사례가 {diff[key+'_gained']}건, "
                         f"기존 성공을 잃은 사례가 {diff[key+'_lost']}건이다.")
    lines.extend(['', '실행 오류와 개별 판정은 summary.csv, 물체 분할별 잔차 예측 오차는 validation.csv에 있다.'])
    (root/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def select_learned(root, demo, binding, placement, case):
    """Read only the held-out scores for selection. Re-solve the LP after choosing."""
    n = len(binding.finger_names)
    path = bank_path(root.parent, case, n)
    with (np.load(path, allow_pickle=False) as data,
          np.load(root.parent/'scores'/case/path.name, allow_pickle=False) as scores):
        if (str(data['geometry_sha256']) != demo.hashes['geometry.npz']
                or str(data['pose_sha256']) != demo.hashes[demo.pose_path.name]
                or str(data['model_sha256']) != binding.hand.entry['source']['model_sha256']
                or not np.array_equal(data['finger_names'], binding.finger_names)):
            raise ValueError('Recording, pose or hand changed since scoring')
        values = scores[root.name]
        if values.shape != data['prior'].shape or not np.isfinite(values).all():
            raise ValueError('Invalid held-out scores')
        j = int(values.argmin())
        targets = demo.hull_targets(binding, data['hull'][j], data['frame'][j])
        if (not np.array_equal(targets['point_object'], data['points'][j])
                or not np.array_equal(targets['normal_object'], data['normals'][j])):
            raise ValueError('Shortlisted point or normal changed')
        cloud = screen(dict(point=targets['point_object'], normal=targets['normal_object'],
                            tri=targets['triangle_id'], bary=targets['barycentric']),
                       demo.vertices, demo.faces, placement)
        report = fixed_set(cloud, placement)
        if report['status'] != 'placed' or not np.isclose(report['support']['residual'],
                                                        data['residual'][j], atol=1.e-7, rtol=1.e-6):
            raise ValueError('Static validation differs from candidate generation')
        targets.update(aligned_centers_object_m=cloud['center'], alignment_m=cloud['offset'])
        report.update(tested=len(values), winner=j, fold=int(scores['fold']),
                      kinematic=float(scores['kinematic'][j]), predicted_log1p=float(scores['predicted_log1p'][j]),
                      atlas_index=int(scores['atlas_index'][j]), prior_cost=float(data['prior'][j]),
                      score=float(values[j]), candidates_sha256=digest(path))
    return targets, report


def run_hand(root, demo, pair, chosen, folder, *, mode, reference):
    n, case = pair['fingers'], pair['case']
    pair['stage'] = 'selection'
    binding = get_hand(n, root)
    xml, model = make_scene(demo, binding, folder)
    placement = DotPlacement(xml, demo)
    targets, report = select_learned(root, demo, binding, placement, case)
    prior = read(reference/'B'/case/f'{n}f/selection.json')['baseline']
    pair['ranking'] = {k: report[k] for k in ('winner','fold','kinematic','predicted_log1p','score')}
    evaluate_sites(root, demo, pair, chosen, folder, binding, model, placement, prior, targets, report, mode)


def compare(root, config, rows, jobs, workers):
    mode = config['mode']
    run = partial(run_hand, mode=mode, reference=Path(config['reference']))
    load = partial(load_paired, contact_source='haco')
    for arms in rows.values():
        if not arms['B']['placed']:
            for method in ARMS:
                arms[method] = dict(arms['B'], method=method)
    futures = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        for item, hands in jobs:
            for method in ARMS:
                future = pool.submit(episode, Path(config['baseline']), root/method, item,
                                     dict(shared=config['shared_alpha']), hands=hands, load_demo=load, run_hand=run)
                futures[future] = method
        for i, future in enumerate(as_completed(futures), 1):
            method = futures[future]
            pairs = future.result()
            for pair in pairs:
                arms = rows[pair['case'], pair['fingers']]
                _, r = records(pair, method, arms['V2'], arms.get('C'), mode)
                r.update(pair.get('ranking', {}))
                arms[method] = r
                if r['error']:
                    print(pair['case'], method, pair['fingers'], r['error'], flush=True)
            print(f"[{i}/{len(futures)}] {method} {pairs[0]['case']}", flush=True)
            if i % 40 == 0:
                publish(root, rows, ['B','C',*ARMS], mode, cohorts=cohorts)
    if any(not all(m in arms for m in ARMS) for arms in rows.values()):
        raise ValueError('Incomplete comparison')
    totals = publish(root, rows, ['B','C',*ARMS], mode, cohorts=cohorts)
    for row in totals:
        if row['split'] == row['fingers'] == 'all':
            print(row, flush=True)
    print('Results', root/'by_hand.csv', root/'paired.csv')
    if any(r['selection_errors'] for r in totals):
        raise RuntimeError('Selection errors. Inspect summary.csv and error.log before interpreting results.')
    write_report(root, config, rows, totals)
    print('Report', root/'report.md')


def evaluate(root, config, rows, workers):
    reference, baseline = Path(config['reference']), Path(config['baseline'])
    for folder in (root, root/'K', root/'KP'):
        folder.mkdir(exist_ok=True)
        path = folder/'native_linkage_table.npz'
        if not path.exists():
            tmp = path.with_suffix('.tmp')
            shutil.copyfile(baseline/path.name, tmp)
            tmp.replace(path)
        if digest(path) != config['linkage_sha256']:
            raise ValueError('Changed native linkage')
    keys = sorted(k for k, arms in rows.items() if arms['B']['placed'])
    eligible = defaultdict(list)
    for case, n in keys:
        eligible[case].append(n)
    jobs = [(item, eligible[item['case']]) for item in config['recordings'] if item['case'] in eligible]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        tasks = [pool.submit(make_bank, root, reference, baseline, item, hands,
                             config['options'], config['budget']) for item, hands in jobs]
        for i, f in enumerate(as_completed(tasks), 1):
            f.result()
            if i % 20 == 0 or i == len(tasks):
                print(f'Candidate sets {i}/{len(tasks)} recordings', flush=True)
    train_and_rank(root, config, keys)
    compare(root, config, rows, jobs, workers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=ROOT/'runs/physics_bc_full')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--seed', type=int, default=2027)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--fk-epochs', type=int, default=8)
    parser.add_argument('--physics-epochs', type=int, default=20)
    parser.add_argument('--weight', type=float, default=1.)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--plan', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--targets-only', action='store_true')
    mode.add_argument('--dot-only', action='store_true')
    args = parser.parse_args()
    mode = 'targets' if args.targets_only else 'dot' if args.dot_only else 'full'
    root = (args.output or ROOT/'runs'/f'attention_{mode}').resolve()
    previous = args.reference.resolve()
    source = read(previous/'config.json')
    baseline = Path(source['baseline']).resolve()
    if (min(args.workers, args.fk_epochs, args.physics_epochs) < 1 or args.seed < 0
            or args.weight < 0 or not np.isfinite(args.weight) or root.is_relative_to(previous)
            or root.is_relative_to(baseline)):
        parser.error('Check output path, workers, seed, epochs and fusion weight')
    if (source['mode'] != 'full' or source['methods'] != ['B','C']
            or (source['substeps'], source['leap_cap'], source['control_ms'], source['mujoco']) != (
                8, .52, 2., mujoco.__version__)
            or digest(baseline/'config.json') != source['config_sha256']
            or digest(baseline/'summary.csv') != source['baseline_sha256']):
        parser.error('Require the matching completed full B/C and full_alpha study')
    rows = previous_results(previous/'summary.csv', mode)
    for arms in rows.values():
        for method, row in arms.items():
            if row.get('trace'):
                row['trace'] = str((baseline if method == 'V2' else previous)/row['trace'])
    items = source['recordings']
    if (not items or len({it['case'] for it in items}) != len(items)
            or any(it['case'] != f"{it['object']}/{it['episode']}" or it['object'] in ('', '.', '..')
                   or Path(it['object']).name != it['object'] or not isinstance(it['episode'], int) for it in items)
            or set(rows) != {(it['case'], n) for it in items for n in HANDS}):
        parser.error('Incomplete B/C manifest or missing hands')
    ids = folds([it['object'] for it in items], args.folds, args.seed)
    config = dict(reference=str(previous), reference_sha256=digest(previous/'summary.csv'),
                  reference_config_sha256=digest(previous/'config.json'), baseline=str(baseline),
                  linkage_sha256=source['linkage_sha256'], recordings=items, object_folds=ids,
                  mode=mode, seed=args.seed, fk_epochs=args.fk_epochs, physics_epochs=args.physics_epochs,
                  weight=args.weight, shared_alpha=source['shared_alpha'], torch=version('torch'),
                  options=source['options'], budget=source['budget'], mujoco=mujoco.__version__)
    print('Mode', mode, 'objects', len(ids), 'folds', args.folds, 'pairs', len(rows),
          'eligible', sum(r['B']['placed'] for r in rows.values()), 'output', root, flush=True)
    if args.plan:
        return
    if args.resume:
        if not (root/'config.json').exists() or read(root/'config.json') != config:
            parser.error('Resume requires matching inputs and settings')
    else:
        if root.exists():
            parser.error('Use --resume or a fresh --output')
        root.mkdir(parents=True)
    with (root/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume:
            checkpoint(root/'config.json', config)
        evaluate(root, config, rows, args.workers)


if __name__ == '__main__':
    main()
