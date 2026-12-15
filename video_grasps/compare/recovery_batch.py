"""Compare contact evidence on the full KP cohort using the original frozen models."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
from functools import partial
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path

from ..files import digest
from .ablation import load_paired
from .full import checkpoint, episode, read
from .inputs import HANDS
from .physics import changes, records, totals
from .prepare import ROOT
from .recovery import METHODS, PILOT, prepare_linkage, prepare_source, rate, reference_data, run_hand
from .study import write_csv

FIT_FAILURE = 'ValueError: No clear near-grasp start for this hand and demonstration'
PILOT_KEYS = {(case, n) for case, n, _, _ in PILOT}


def add_contact_metrics(root, row):
    """Use the exact same native recording fields for the stored KP and new replays."""
    if row['stage'] != 'complete':
        return
    path = root/row['trace']
    data = read(path.with_name('native.json'))
    if (data['physical_success'] != row['hand_ok'] or data['strict_success'] != row['strict_ok']
            or data['reference'] != 'dot_success' or not row['dot_ok']):
        raise ValueError(f'Inconsistent measured transfer for {path}')
    row.update(trace=str(path), assigned_ok=data['assigned_contact_evaluation']['success'],
               all_pad_fraction=data['all_pad_fraction'], target_up_n=data['target_up_n'],
               hand_up_n=data['hand_up_n'], force_rmse_n=data['force_rmse_n'])


def baseline_row(reference, item, n, raw, mode):
    if (raw['hand'] != HANDS[n] or any(raw[k] != str(item[k]) for k in ('case', 'object', 'episode', 'split'))
            or (raw['stage'] == 'input') != (raw['placement'] == 'input_blocked')
            or raw['stage'] not in ('input', 'targets', 'fit', 'dot', 'complete')
            or (raw['error'] and raw['stage'] != 'input'
                and not (raw['stage'] == 'fit' and raw['error'] == FIT_FAILURE))):
        raise ValueError(f"Unmatched or incomplete KP result for {item['case']} {n}F")
    row = dict(item, fingers=n, hand=HANDS[n], method='KP', stage=raw['stage'], placement=raw['placement'],
               error=raw['error'], residual=raw['residual'])
    row.pop('source', None)
    flags = ['placed', 'balanced', 'targets_ok']
    if mode == 'full':
        flags += ['dot_attempted', 'dot_ok', 'hand_evaluated', 'hand_ok', 'strict_ok']
        row.update({k: raw[k] for k in ('status', 'dot_result', 'fit_max_mm', 'trace', 'lift_tip_rmse_n')})
    elif raw['placed'] == 'True':
        row.update(stage='targets_ready', error='')
    for key in flags:
        row[key] = {'True': True, 'False': False, '': None}[raw[key]]
    if (row['placed'] != (row['placement'] == 'placed') or
            (mode == 'full' and (row['dot_ok'] != (row['stage'] == 'complete')
                                 or row['hand_evaluated'] != row['dot_ok']))):
        raise ValueError(f"Inconsistent KP outcomes for {item['case']} {n}F")
    add_contact_metrics(reference, row)
    return row


def plan(reference, mode, methods, failed_only):
    config, items, raw = reference_data(reference, mode)
    if not methods or len(set(methods)) != len(methods) or not set(methods) <= METHODS.keys():
        raise ValueError('Select distinct methods A, B, C or D')
    successful_objects = {r['object'] for r in raw.values() if r['placed'] == 'True'}
    config.update(methods={m: METHODS[m] for m in methods}, failed_only=failed_only,
                  unranked_objects=sorted(set(config['object_folds']) - successful_objects),
                  batch_runner=digest(Path(__file__)))
    results, jobs = {}, []
    for case, item in items.items():
        if (case != f"{item['object']}/{item['episode']}" or Path(item['object']).name != item['object']
                or item['object'] in ('', '.', '..') or item['object'] not in config['object_folds']):
            raise ValueError(f'Invalid case or missing model fold for {case}')
        hands = []
        for n in HANDS:
            key = (case, n)
            prior = baseline_row(reference, item, n, raw[key], mode)
            if failed_only and prior['placed']:
                continue
            arms = results[key] = {'KP': prior}
            if prior['stage'] == 'input':
                # Same unavailable resting pose in all arms. Keep in the denominator.
                for method in methods:
                    arms[method] = dict(prior, method=method)
            else:
                hands.append(n)
        if hands:
            if not (Path(config['baseline'])/case/'source.json').is_file():
                raise FileNotFoundError(f'Missing paired input for {case}')
            jobs.append((item, hands))
    return config, results, jobs


def load_variant(baseline, root, item):
    demo = load_paired(baseline, root, item, contact_source='haco')
    prepare_source(demo, root/item['case']/'source.json', root.name)
    return demo


def run_group(root, method, config, item, hands):
    # Only one worker writes a given recording and method, even on resume.
    return episode(Path(config['baseline']), root/method, item, dict(shared=config['shared_alpha']),
                   hands=hands, load_demo=load_variant, run_hand=partial(run_hand, config=config))


def group_results(results, methods, mode):
    """Pair by recording AND native hand, keeping the original sample frame fixed."""
    labels = ['KP', *methods]
    groups = defaultdict(list)
    flat = []
    for key, arms in sorted(results.items()):
        if set(arms) != set(labels) or any(
                (r['case'], r['fingers'], r['method']) != (*key, m) for m, r in arms.items()):
            raise ValueError(f'Incomplete comparison for {key}')
        flat.extend(arms[m] for m in labels)
        groups['all', 'all'].append(arms)
        groups['all', key[1]].append(arms)
        if key not in PILOT_KEYS:
            groups['outside_pilot', 'all'].append(arms)
        if not arms['KP']['placed']:
            groups['kp_placement_failed', 'all'].append(arms)
    summaries, paired = [], []
    for (scope, hand), block in groups.items():
        for method in labels:
            rows = [arms[method] for arms in block]
            s = dict(scope=scope, fingers=hand, method=method, **totals(rows, mode))
            if mode == 'full':
                evaluated = [r for r in rows if r['hand_evaluated']]
                s['assigned_success'] = sum(r['assigned_ok'] for r in evaluated)
                for flag, suffix in ((True, 'with_contact'), (False, 'without_contact')):
                    subset = [r for r in evaluated if (r['all_pad_fraction'] > 0) == flag]
                    s[suffix] = len(subset)
                    s[suffix+'_success'] = sum(r['hand_ok'] for r in subset)
            summaries.append(s)
        for a, b in combinations(labels, 2):
            pairs = [(arms[a], arms[b]) for arms in block]
            diff = changes(pairs, mode)
            for field in ['placed', 'balanced'] + (['dot_ok', 'hand_ok'] if mode == 'full' else []):
                diff[field+'_retained'] = sum(bool(x.get(field) and y.get(field)) for x, y in pairs)
            paired.append(dict(scope=scope, fingers=hand, left=a, right=b, **diff))
    return flat, summaries, paired


def publish(root, config, results):
    full = config['mode'] == 'full'
    rows, groups, paired = group_results(results, config['methods'], config['mode'])
    write_csv(root/'summary.csv', rows)
    write_csv(root/'by_hand.csv', groups)
    write_csv(root/'paired.csv', paired)
    text = ['# 접촉 후보 생성 방식 비교', '',
            f"시연과 로봇손 조합은 방법별 {len(results):,}건이다. "
            f"초기 자세를 확보하지 못한 {groups[0]['input_blocked']}건도 분모에 포함한다.",
            'KP는 기존 6 mm 결과다. 모든 방법에 같은 물체별 분할과 KP 가중치를 사용했다.',
            ' · '.join(f'{m} {name}' for m, name in config['methods'].items()), '']
    headings = ['범위', '방법', 'DOT 배치', '정적 평형']
    fields = ['placed', 'static']
    if full:
        headings += ['DOT 인양', '손 인양', '지정 접촉 성공', '엄격 성공', '손 성공/DOT 성공']
        fields += ['dot_success', 'hand_success', 'assigned_success', 'strict_success']
    text += ['| ' + ' | '.join(headings) + ' |', '|---|' + '---|'*(len(headings)-1)]
    scopes = {'all': '전체', 'outside_pilot': '파일럿 제외', 'kp_placement_failed': '기존 배치 실패'}
    for s in groups:
        label = scopes[s['scope']] if s['fingers'] == 'all' else f"{s['fingers']}지"
        values = [label, s['method'], *(rate(s[k], s['planned']) for k in fields)]
        if full:
            values.append(rate(s['hand_success'], s['dot_success']))
        text.append('| ' + ' | '.join(values) + ' |')
    text += ['', '## 같은 시연과 손에서 달라진 결과', '',
             '| 비교 | 단계 | 기존 성공 유지 | 기존 성공 중 실패 | 기존 실패 중 성공 | 순증 |',
             '|---|---|---:|---:|---:|---:|']
    measures = dict(placed='DOT 배치')
    if full:
        measures.update(dot_ok='DOT 인양', hand_ok='손 인양')
    for p in paired:
        if p['scope'] != 'all' or p['fingers'] != 'all':
            continue
        for key, label in measures.items():
            kept, lost, gained = (p[key+'_'+suffix] for suffix in ('retained', 'lost', 'gained'))
            old = kept+lost
            text.append(f"| {p['left']} → {p['right']} | {label} | {rate(kept, old)} | {rate(lost, old)} "
                        f"| {rate(gained, p['planned']-old)} | {gained-lost:+d} |")
    if full:
        text += ['', '## 손 인양을 시도한 사례의 동시 접촉과 성공률', '',
                 '인양 구간에 모든 손끝이 동시에 0.05 N 이상을 기록한 프레임이 한 번이라도 있는지로 나눴다. '
                 '이 구분은 관측 결과이며 인과관계를 뜻하지 않는다.', '',
                 '| 방법 | 동시 접촉 있음 | 동시 접촉 없음 |', '|---|---:|---:|']
        for s in groups:
            if s['scope'] == 'all' and s['fingers'] == 'all':
                text.append(f"| {s['method']} | {rate(s['with_contact_success'], s['with_contact'])} "
                            f"| {rate(s['without_contact_success'], s['without_contact'])} |")
    (root/'report.md').write_text('\n'.join(text)+'\n', encoding='utf-8')
    print('\n'.join(text[:9+len(config['methods'])]), '\n', root/'report.md')


def evaluate(root, config, results, jobs, workers):
    prepare_linkage(root, config)
    expected = sum(len(hands) for _, hands in jobs)*len(config['methods'])
    done = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        tasks = {pool.submit(run_group, root, m, config, item, hands): m
                 for item, hands in jobs for m in config['methods']}
        for task in as_completed(tasks):
            method = tasks[task]
            for pair in task.result():
                key = pair['case'], pair['fingers']
                arms = results[key]
                if method in arms:
                    raise ValueError(f'Duplicate result for {key}, {method}')
                _, row = records(pair, method, arms['KP'], None, config['mode'])
                if row['error'] and not (row['stage'] == 'fit' and row['error'] == FIT_FAILURE):
                    # Keep the log. The next --resume archives this folder and retries it.
                    file = root/method/key[0]/f'{key[1]}f/result.json'
                    file.rename(file.with_name('failed_result.json'))
                    for future in tasks:
                        future.cancel()
                    raise RuntimeError(f"{file.parent}: {row['error']}")
                add_contact_metrics(root, row)
                arms[method] = row
                done += 1
            if done % 20 == 0 or done == expected:
                print(f'[{done}/{expected}] {method} {key[0]}', flush=True)
    publish(root, config, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=ROOT/'runs/attention_full')
    parser.add_argument('--methods', nargs='+', choices=list(METHODS), default=['C', 'D'])
    parser.add_argument('--failed-only', action='store_true', help='Only original KP placement failures')
    parser.add_argument('--targets-only', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.workers < 1 or len(set(args.methods)) != len(args.methods):
        parser.error('Use positive workers and distinct methods')
    mode = 'targets' if args.targets_only else 'full'
    scope = 'failed' if args.failed_only else 'all'
    reference = args.reference.resolve()
    label = ''.join(args.methods).lower()
    root = (args.output or ROOT/f'runs/recovery_{label}_{scope}_{mode}').resolve()
    config, results, jobs = plan(reference, mode, args.methods, args.failed_only)
    blocked = sum(arms['KP']['stage'] == 'input' for arms in results.values())
    print(f"KP + {' + '.join(args.methods)}, {len(results)} cases/arm, {blocked} blocked/arm, "
          f"{(len(results)-blocked)*len(args.methods)} new trials, {mode}, {root}", flush=True)
    if args.plan:
        return
    if any(root.is_relative_to(p) for p in (reference, Path(config['baseline']).resolve())):
        parser.error('Choose an output outside the original runs')
    if args.resume:
        if not (root/'config.json').is_file() or read(root/'config.json') != config:
            parser.error('Resume requires the original inputs and configuration')
    elif root.exists():
        parser.error('Use --resume or a fresh --output')
    else:
        root.mkdir(parents=True)
    with (root/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume:
            checkpoint(root/'config.json', config)
        evaluate(root, config, results, jobs, args.workers)


if __name__ == '__main__':
    main()
