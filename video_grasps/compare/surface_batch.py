"""Compare stored HACO D with mesh face sampling and physical tabletop recovery."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import fcntl
from functools import partial
from multiprocessing import get_context
from pathlib import Path

from ..files import digest
from ..stage05_lift.episode import object_fingerprint
from . import recovery, recovery_batch, support_pose, surface_sites
from .ablation import load_paired
from .fit import make_scene
from .full import checkpoint, episode, read
from .inputs import HANDS
from .physics import changes, evaluate_sites, records, totals
from .placement import DotPlacement
from .prepare import ROOT
from .study import write_csv
from .torque import get_hand

METHOD = 'D_surface'


def plan(control, mode, failed_only, samples):
    old = read(control/'config.json')
    config, items, kp = recovery.reference_data(Path(old['reference']), mode)
    if (old['mode'] != 'full' or old.get('failed_only') or old['methods'].get('D') != 'soft_fusion'
            or any(old.get(k) != v for k, v in config.items() if k != 'mode')):
        raise ValueError('Expected a complete HACO D control using the same frozen KP checkpoints')
    manifest = Path(config['baseline'])/'config.json'
    base = read(manifest)
    if base['recordings'] != list(items.values()):
        raise ValueError('The original HRDexDB manifest has changed')
    path = control/'summary.csv'
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['method'] == 'D']
    lookup = {(r['case'], int(r['fingers'])): r for r in rows}
    if len(lookup) != len(rows) or lookup.keys() != kp.keys():
        raise ValueError('Expected one HACO D result per recording and hand')
    blocked, previous, jobs = {}, {}, []
    for case, item in items.items():
        if case != f"{item['object']}/{item['episode']}" or Path(item['object']).name != item['object']:
            raise ValueError(f'Invalid recording {case}')
        inputs = [lookup[case, n]['stage'] == 'input' for n in HANDS]
        if any(inputs):
            if not all(inputs) or not item['source']:
                raise ValueError(f'Inconsistent shared pose for {case}')
            blocked[case] = support_pose.input_hashes(base['batch'], item)
        hands = []
        for n in HANDS:
            raw = lookup[case, n]
            if failed_only and raw['placed'] == 'True':
                continue
            row = recovery_batch.baseline_row(control, item, n, raw, mode)
            previous[case, n] = dict(row, method='D')
            hands.append(n)
        if hands:
            jobs.append((item, hands))
    if not jobs:
        raise ValueError('No selected D cases')
    files = ['surface_batch.py', 'surface_sites.py', 'support_pose.py', 'inputs.py',
             'recovery_batch.py', '../stage04_approach/open_closure.py']
    config.update(control=str(control), control_summary=digest(path), control_config=digest(control/'config.json'),
                  methods={METHOD: recovery.METHODS['D']}, failed_only=failed_only, samples=samples,
                  batch=base['batch'], manifest=digest(manifest), blocked_inputs=blocked,
                  unranked_objects=old['unranked_objects'],
                  code={f: digest(Path(__file__).parent/f) for f in files},
                  settling=dict(duration_s=24., window_s=.60, linear_m_s=.005, angular_rad_s=.10,
                                max_tilt_deg=15.))
    return config, previous, jobs


def load_demo(baseline, root, item, *, config):
    path = root/item['case']/'source.json'
    if item['case'] in config['blocked_inputs']:
        demo, kind = support_pose.recover(root, item, config)
        checkpoint(path, dict(item, recording=str(demo.folder), pose=str(demo.pose_path), files=demo.hashes,
                              contact_source='haco', active_frames=[len(set(t)) for _, t in demo.clouds],
                              active_vertex_samples=[len(x) for x, _ in demo.clouds]))
    else:
        demo = load_paired(baseline, root, item, contact_source='haco')
        kind = 'original'
    recovery.prepare_source(demo, path, 'D')
    demo.pose_kind = kind
    demo.checked_surfaces = {}
    checkpoint(path, dict(read(path), pose_kind=kind))
    return demo


def run_hand(root, demo, pair, chosen, folder, *, config):
    pair.update(stage='selection', pose_kind=demo.pose_kind, evidence=demo.variant_info)
    binding = get_hand(pair['fingers'], root)
    xml, model = make_scene(demo, binding, folder)
    placement = DotPlacement(xml, demo)
    fingerprint = object_fingerprint(model, model.geom('object_collision').id, model.geom('support_surface').id)
    if fingerprint not in demo.checked_surfaces:
        demo.checked_surfaces[fingerprint] = surface_sites.checked_sites(demo, placement, config['samples'])
    prior, targets, report = surface_sites.select(demo, binding, placement, demo.checked_surfaces[fingerprint],
                                                   config, pair)
    report.update(selector='KP', evidence=demo.variant_info, pose_kind=demo.pose_kind)
    pair['face_dots'] = report.get('face_dots')
    evaluate_sites(root, demo, pair, chosen, folder, binding, model, placement, prior, targets, report, config['mode'])


def run_group(root, config, item, hands):
    dest = root/METHOD
    try:
        return episode(Path(config['baseline']), dest, item, dict(shared=config['shared_alpha']),
                       hands=hands, load_demo=partial(load_demo, config=config),
                       run_hand=partial(run_hand, config=config))
    except support_pose.Unsettled as exc:
        # The per-recording support.json is the checkpoint for this shared failure.
        return [dict(item, stage='input', pose_kind='blocked', fingers=n, hand=HANDS[n], error=str(exc))
                for n in hands]


def result(root, pair, previous, mode):
    _, row = records(pair, METHOD, previous, None, mode)
    if row['error'] and row['stage'] != 'input' and not (
            row['stage'] == 'fit' and row['error'] == recovery_batch.FIT_FAILURE):
        path = root/METHOD/row['case']/f"{row['fingers']}f/result.json"
        path.rename(path.with_name('failed_result.json'))
        raise RuntimeError(f"{path.parent} {row['error']}")
    if row['stage'] != 'input' and pair['evidence']['contact_source'] != 'soft_fusion':
        raise ValueError('Changed contact evidence')
    row.update(pose_kind=pair['pose_kind'], face_dots=pair.get('face_dots'),
               original_placement=previous['placement'])
    recovery_batch.add_contact_metrics(root, row)
    return row


def publish(root, previous, current, mode):
    if previous.keys() != current.keys():
        raise ValueError('Missing paired cases')
    pairs = [(previous[k], current[k]) for k in sorted(previous)]
    scopes = {'전체': pairs, **{f'{n}지': [p for p in pairs if p[0]['fingers'] == n] for n in HANDS}}
    for key, label in [('input_blocked', '기존 초기화 실패'), ('overlap', '기존 중첩'),
                       ('missing_site', '기존 후보 부족'), ('placed', '기존 배치 성공')]:
        scopes[label] = [p for p in pairs if p[0]['placement'] == key]
    fields = dict(placed='DOT 배치', static='정적 평형')
    if mode == 'full':
        fields.update(dot_success='DOT 인양', hand_success='손 인양', assigned_success='지정 접촉 성공',
                      strict_success='엄격 성공')
    lines = ['# HACO D의 표면 샘플링 및 초기 자세 복구', '',
             f'각 방법의 분모에 초기화 실패를 포함한 {len(pairs):,}건을 유지했다.',
             'D는 저장된 기준 결과이며 D_surface는 새 방법이다.', '',
             '| 범위 | 방법 | 초기화 실패 | ' + ' | '.join(fields.values()) + ' |',
             '|---|---|' + '---:|'*(len(fields)+1)]
    groups, diff = [], []
    for scope, group in scopes.items():
        if not group:
            continue
        diff.append(dict(scope=scope, **changes(group, mode)))
        for rows in zip(*group):
            stats = dict(scope=scope, method=rows[0]['method'], **totals(rows, mode))
            if mode == 'full':
                stats['assigned_success'] = sum(bool(r.get('assigned_ok')) for r in rows)
            groups.append(stats)
            rates = [recovery.rate(stats[f], len(rows)) for f in ('input_blocked', *fields)]
            lines.append('| ' + ' | '.join([scope, stats['method'], *rates]) + ' |')
    lines.extend(['', '## 동일 사례에서 바뀐 결과', '',
                  '| 지표 | 기존 성공 유지 | 새로 성공 | 새로 실패 | 순증 |', '|---|---:|---:|---:|---:|'])
    for key, label in [('placed', 'DOT 배치'), ('balanced', '정적 평형'),
                       ('dot_ok', 'DOT 인양'), ('hand_ok', '손 인양')]:
        if key+'_gained' not in diff[0]:
            continue
        gained, lost = diff[0][key+'_gained'], diff[0][key+'_lost']
        count = sum(bool(a.get(key)) for a, _ in pairs)
        lines.append(f'| {label} | {recovery.rate(count-lost, count)} | {gained} | {lost} | {gained-lost:+d} |')
    write_csv(root/'summary.csv', [r for pair in pairs for r in pair])
    write_csv(root/'by_hand.csv', groups)
    write_csv(root/'paired.csv', diff)
    (root/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines[:9]), '\n', root/'report.md')


def evaluate(root, config, previous, jobs, workers):
    recovery.prepare_linkage(root, config)
    current = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        tasks = [pool.submit(run_group, root, config, item, hands) for item, hands in jobs]
        try:
            for future in as_completed(tasks):
                for pair in future.result():
                    key = pair['case'], pair['fingers']
                    if key in current:
                        raise ValueError(f'Duplicate case {key}')
                    current[key] = result(root, pair, previous[key], config['mode'])
                print(f'[{len(current)}/{len(previous)}] {key[0]}', flush=True)
        except BaseException:
            for task in tasks:
                task.cancel()
            raise
    publish(root, previous, current, config['mode'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, default=ROOT/'runs/recovery_abcd_all_full')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--samples', type=int, default=2048, help='Extra mesh samples per recording')
    parser.add_argument('--failed-only', action='store_true', help='Original D placement failures including inputs')
    parser.add_argument('--targets-only', action='store_true')
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.workers < 1 or args.samples < 1:
        parser.error('Use a positive number of workers and samples')
    mode = 'targets' if args.targets_only else 'full'
    scope = 'failed' if args.failed_only else 'all'
    root = (args.output or ROOT/f'runs/haco_d_surface_{scope}_{mode}').resolve()
    config, previous, jobs = plan(args.control.resolve(), mode, args.failed_only, args.samples)
    print(f"D vs {METHOD}, {len(previous)} cases/arm, {len(jobs)} recordings, "
          f"{len(config['blocked_inputs'])} poses to retry, {mode}, {root}", flush=True)
    if args.plan:
        return
    if any(root.is_relative_to(Path(config[k]).resolve()) for k in ('baseline', 'reference', 'control', 'batch')):
        parser.error('Choose an output outside the inputs')
    if not args.resume:
        root.mkdir(parents=True, exist_ok=False)
    elif not (root/'config.json').is_file() or read(root/'config.json') != config:
        parser.error('Resume requires the original configuration and inputs')
    with (root/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume:
            checkpoint(root/'config.json', config)
        evaluate(root, config, previous, jobs, args.workers)


if __name__ == '__main__':
    main()
