"""Paired contact-evidence pilot on 12 missing-digit failures. Reuse frozen KP."""
import argparse
import csv
import fcntl
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache, partial
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ..files import digest
from ..stage03_surface_targets import fingerprint_attention as fk
from ..stage03_surface_targets.dot_sets import shortlist
from ..stage03_surface_targets.learned_dots import physics_model, physics_tokens, score_sets
from .ablation import load_paired
from .dot_selection import v2_pool
from .fit import make_scene
from .full import checkpoint, episode, read
from .physics import evaluate_sites
from .placement import DotPlacement
from .prepare import ROOT
from .study import write_csv
from .torque import get_hand

# One missing human digit per demonstration. Selection uses the original masks only.
PILOT = (
    ('bamboo_basket/4', 2, 1, 'haco_only'),
    ('blue_alarm/2', 2, 1, 'vertex_mismatch'),
    ('pastel_blue_cup/2', 2, 1, 'geometry_only'),
    ('pingpong/2', 3, 2, 'haco_only'),
    ('icecream_scoop/2', 3, 1, 'frame_mismatch'),
    ('bamboo_box/0', 3, 1, 'neither'),
    ('beige_brush/0', 4, 3, 'haco_only'),
    ('plant_pot/3', 4, 3, 'geometry_only'),
    ('donut/2', 4, 1, 'frame_mismatch'),
    ('apple/1', 5, 4, 'haco_only'),
    ('coffee_tin/0', 5, 4, 'vertex_mismatch'),
    ('cactus3/2', 5, 4, 'neither'),
)
METHODS = dict(A='haco_8mm', B='haco_10mm', C='haco_projected', D='soft_fusion')
DIGITS = ('엄지', '검지', '중지', '약지', '새끼')
CAUSES = dict(haco_only='HaCO만 검출', geometry_only='기하 접촉만 검출',
              vertex_mismatch='정점 불일치', frame_mismatch='프레임 불일치', neither='모두 미검출')


def failure_kind(haco, geometry):
    if (haco & geometry).any():
        raise ValueError('The selected digit already had a valid observation')
    if not haco.any():
        return 'geometry_only' if geometry.any() else 'neither'
    if not geometry.any():
        return 'haco_only'
    return 'vertex_mismatch' if (haco.any(1) & geometry.any(1)).any() else 'frame_mismatch'


def evidence(method, haco, geometry, probability, distance, moved):
    """Operate on aligned (frame, MANO vertex) arrays. Preserve penetration corrections."""
    if method in ('A', 'B'):
        radius = .008 if method == 'A' else .010
        return haco & (geometry | (distance <= radius)), None
    if method == 'C':
        return haco, None
    if method != 'D':
        raise ValueError(method)
    proximity = np.exp(-.5*(np.where(moved, 0., distance)/.006)**2)
    confidence = .5*(probability + proximity)
    return confidence >= .30, confidence


def observations(demo, method, sample=None, roles=None):
    # load_paired already verified frame IDs, hashes and resting pose. Geometry stores
    # the closest point on the collision surface even outside the 6 mm contact mask.
    with (np.load(demo.folder/'geometry.npz') as g, np.load(demo.folder/'haco_reference.npz') as h):
        pose = g['object_pose_cv']
        local = (g['raw_mano_cv'] - pose[:, None, :3, 3]) @ pose[:, :3, :3]
        points, labels = g['contact_points_object'], g['finger_labels']
        distance = np.linalg.norm(local - points, axis=-1)
        haco, geometry = h['contact_mask'], g['contact_mask']
        prob, moved = h['probabilities'], g['moved_vertices']
    if (distance.shape != prob.shape or distance.shape != moved.shape or not np.isfinite(distance).all()
            or not np.isfinite(prob).all() or (prob < 0).any() or (prob > 1).any()):
        raise ValueError('Invalid distances or HaCO probabilities')
    info = dict(contact_source=METHODS[method])
    if sample is not None:
        digit = sample['digit']
        part = labels == digit
        if ([i for i in roles if not len(demo.clouds[i][0])] != [digit]
                or failure_kind(haco[:, part], geometry[:, part]) != sample['cause']):
            raise ValueError('The baseline failure no longer matches the fixed pilot')
        gaps = distance[haco & part]
        info.update(digit=digit, cause=sample['cause'], haco_frames=int(haco[:, part].any(1).sum()),
                    geometry_frames=int(geometry[:, part].any(1).sum()),
                    min_haco_gap_mm=float(1000*gaps.min()) if gaps.size else None)
    mask, confidence = evidence(method, haco, geometry, prob, distance, moved)
    clouds, weights = [], []
    for i in range(5):
        r, c = np.nonzero(mask & (labels == i))
        clouds.append((points[r, c], demo.frame_ids[r]))
        if confidence is not None:
            weights.append(confidence[r, c])
    demo.clouds = clouds
    info.update(active_frames=[len(np.unique(t)) for _, t in clouds],
                active_vertex_samples=[len(p) for p, _ in clouds])
    return weights or None, info


@lru_cache(maxsize=None)
def frozen(models, n, fold):
    import torch
    torch.set_num_threads(1)
    atlas = fk.load_data(models/f'fingerprints_{n}.npz')
    kin = torch.load(models/'kinematic.pt', map_location='cpu', weights_only=True)
    phys = torch.load(models/f'wrench_{fold}.pt', map_location='cpu', weights_only=True)
    if (kin['schema'] != fk.SCHEMA or phys['schema'] != 'wrench_log1p_v1'
            or kin['models'][n] != str(atlas['model_sha256']) or int(atlas['finger_count']) != n):
        raise ValueError('Incompatible frozen KP checkpoints')
    k, p = fk.model_factory(torch), physics_model(torch)
    k.load_state_dict(kin['weights'])
    p.load_state_dict(phys['weights'])
    return k.eval(), p.eval(), atlas, set(phys['held_out_objects']), set(phys['train_objects'])


def rank(config, binding, item, points, normals, prior, support):
    import torch
    fold = config['object_folds'][item['object']]
    k, p, atlas, held, trained = frozen(Path(config['reference'])/'models', item['fingers'], fold)
    entry = binding.hand.entry
    # An object without a single original shortlist has no held-out score row.
    # Use its preassigned fold only after excluding its presence in training.
    if (item['object'] in trained
            or (item['object'] not in held and item['object'] not in config.get('unranked_objects', ()))
            or entry['source']['model_sha256'] != str(atlas['model_sha256'])
            or not np.array_equal(binding.finger_names, atlas['finger_names'])
            or not np.array_equal(entry['human_fingers'], atlas['human_fingers'])):
        raise ValueError('Unverified held-out object or changed hand')
    costs = fk.predict_cost(torch, k, fk.contact_tokens(points, normals), atlas['atlas_tokens'])
    with torch.inference_mode():
        predicted = p(torch.from_numpy(physics_tokens(points, normals, support))).numpy()
    values = score_sets(costs.min(1), predicted, prior, config['weight'])['KP']
    j = int(values.argmin())
    return dict(winner=j, fold=fold, atlas_index=int(costs[j].argmin()), kinematic=float(costs[j].min()),
                predicted_log1p=float(predicted[j]), prior_cost=float(prior[j]), score=float(values[j]))


def select(demo, binding, placement, weights, config, pair):
    pool, anchors, prior = v2_pool(demo, binding, placement, weights=weights)
    if pool is None:
        return prior, None, dict(prior, tested=0)
    ix, costs, report = shortlist(pool, pair['fingers'], placement.radius_m, placement.support,
                                  anchors=anchors, options=config['options'], budget=config['budget'])
    if ix is None:
        return prior, None, report
    points, normals = pool['point'][ix], pool['normal'][ix]
    report.update(rank(config, binding, pair, points, normals, costs, placement.support))
    j = report['winner']
    pick = ix[j]
    targets = demo.hull_targets(binding, pool['hull'][pick], pool['frame'][pick])
    targets.update(aligned_centers_object_m=pool['center'][pick], alignment_m=pool['offset'][pick],
                   source_quality=pool['quality'][pick], contact_source=pair['evidence']['contact_source'])
    report.update(status='placed', tested=len(ix), support=placement.support.solve(points[j], normals[j]))
    return prior, targets, report


def prepare_source(demo, path, method, sample=None, roles=None):
    """Replace the evidence once per recording, shared across all requested hands."""
    weights, info = observations(demo, method, sample, roles)
    source = read(path)
    for key in ('contact_source', 'active_frames', 'active_vertex_samples'):
        source['baseline_' + key] = source[key]
    checkpoint(path, dict(source, **info))
    demo.variant_weights, demo.variant_info = weights, info


def run_hand(root, demo, pair, chosen, folder, *, sample=None, config):
    pair['stage'] = 'selection'
    binding = get_hand(pair['fingers'], root)
    if sample is not None:
        prepare_source(demo, folder.parent/'source.json', root.name, sample, binding.hand.entry['human_fingers'])
    weights, info = demo.variant_weights, demo.variant_info
    pair['evidence'] = info
    xml, model = make_scene(demo, binding, folder)
    placement = DotPlacement(xml, demo)
    prior, targets, report = select(demo, binding, placement, weights, config, pair)
    report.update(evidence=info, selector='KP')
    evaluate_sites(root, demo, pair, chosen, folder, binding, model, placement, prior, targets, report, config['mode'])


def run_trial(root, method, sample, config):
    runner = partial(run_hand, config=config, sample=sample)
    pair, = episode(Path(config['baseline']), root/method, sample['item'], dict(shared=config['shared_alpha']),
                    hands=[sample['fingers']], load_demo=partial(load_paired, contact_source='haco'), run_hand=runner)
    return pair


def reference_data(reference, mode):
    source = read(reference/'config.json')
    verified = read(reference/'models/ranked.json')
    if (verified['config'] != digest(reference/'config.json') or source['mode'] != 'full'
            or any(source[k] != version(k) for k in ('torch', 'mujoco'))):
        raise ValueError('Expected the original full KP configuration and runtime')
    items = {it['case']: it for it in source['recordings']}
    with (reference/'summary.csv').open(encoding='utf-8-sig', newline='') as f:
        kp = [r for r in csv.DictReader(f) if r['method'] == 'KP']
    rows = {(r['case'], int(r['fingers'])): r for r in kp}
    if (len(rows) != len(kp) or len(items) != len(source['recordings'])
            or set(rows) != {(case, n) for case in items for n in range(2, 6)}):
        raise ValueError('Expected one original KP result per recording and hand')
    folds = source['object_folds']
    files = ['kinematic.pt', *(f'fingerprints_{n}.npz' for n in range(2, 6)),
             *(f'wrench_{fold}.pt' for fold in set(folds.values()))]
    for name in files:
        if digest(reference/'models'/name) != verified['files']['models/'+name]:
            raise ValueError(f'Changed KP checkpoint {name}')
    keys = ('baseline', 'linkage_sha256', 'shared_alpha', 'weight', 'options', 'budget', 'torch', 'mujoco')
    config = dict({k: source[k] for k in keys}, mode=mode, object_folds=folds,
                  reference=str(reference), reference_summary=digest(reference/'summary.csv'),
                  reference_manifest=digest(reference/'models/ranked.json'), runner=digest(Path(__file__)))
    return config, items, rows


def configuration(reference, mode):
    config, items, rows = reference_data(reference, mode)
    samples, folds = [], {}
    for case, n, digit, cause in PILOT:
        row = rows[case, n]
        if (row['placement'] != 'missing_site' or row['placed'] != 'False' or row['stage'] != 'targets'
                or row['error'] or row['object'] != items[case]['object']):
            raise ValueError(f'Expected a KP missing-site failure for {case} {n}f')
        samples.append(dict(item=items[case], fingers=n, digit=digit, cause=cause))
        folds[row['object']] = config['object_folds'][row['object']]
    return dict(config, methods=METHODS, samples=samples, object_folds=folds)


def result_row(root, method, sample, pair):
    info = pair.get('evidence', {})
    digit = sample['digit']
    selection = pair.get('selection', {})
    error = pair.get('error', '')
    failed_fit = pair['stage'] == 'fit' and error.startswith('ValueError: No clear near-grasp start')
    row = dict(method=method, case=pair['case'], fingers=pair['fingers'], hand=pair['hand'],
               cause=sample['cause'], digit=DIGITS[digit], haco_frames=info.get('haco_frames'),
               geometry_frames=info.get('geometry_frames'), min_haco_gap_mm=info.get('min_haco_gap_mm'),
               recovered_frames=info['active_frames'][digit] if info else None,
               recovered=bool(info and info['active_frames'][digit]), stage=pair['stage'],
               placement=selection.get('placement'), placed=bool(selection.get('placed')),
               balanced=selection.get('balanced'), residual=selection.get('residual'),
               dot_ok=pair.get('dot_success'), dot_result=pair.get('dot_result'),
               hand_ok=None, assigned_ok=None, strict_ok=None, trace=None, fit_failed=failed_fit,
               error='' if failed_fit else error)
    if pair['stage'] == 'complete':
        replay, = pair['replays']
        trace = Path(method)/replay['trace']
        native = read((root/trace).with_name('native.json'))
        row.update(trace=str(trace), hand_ok=replay['physical_success'], strict_ok=replay['strict_success'],
                   assigned_ok=native['assigned_contact_evaluation']['success'])
    return row


def outcome(r):
    if r['error']:
        return '실행 오류'
    if not r['recovered']:
        return '후보 없음'
    if not r['placed']:
        return '배치 실패'
    if r['fit_failed']:
        return '접근 실패'
    if r['hand_ok'] is not None:
        return '손 성공' if r['hand_ok'] else '손 실패'
    if r['dot_ok'] is not None:
        return 'DOT 성공' if r['dot_ok'] else 'DOT 실패'
    return '배치 성공'


def rate(success, total):
    return f'{success}/{total} ({100*success/total:.1f}%)' if total else '—'


def publish(root, rows, mode):
    metrics = dict(recovered='누락 손가락 후보', placed='DOT 배치', balanced='정적 평형')
    if mode != 'targets':
        metrics.update(dot_ok='DOT 인양')
    if mode == 'full':
        metrics.update(hand_ok='손 인양', assigned_ok='지정 접촉 인양', strict_ok='엄격 성공')
    metrics.update(error='실행 오류')
    groups = {m: [r for r in rows if r['method'] == m] for m in METHODS}
    keys = [(r['case'], r['fingers']) for r in groups['A']]
    if (not keys or len(set(keys)) != len(keys)
            or any([(r['case'], r['fingers']) for r in group] != keys for group in groups.values())):
        raise ValueError('Unpaired results')
    n = len(keys)
    text = ['# 기존 KP 배치 실패 시연 비교', '',
            f'기존 6 mm 배치 성공 0/{n}건. 각 방법의 분모는 동일한 {n}건이며 미시도도 포함한다.',
            '정적 평형은 별도 진단 지표다. 실행 오류가 있으면 해당 기록부터 확인한다.', '',
            '| 방법 | ' + ' | '.join(metrics.values()) + ' |', '|---' + '|---:'*len(metrics) + '|']
    totals = []
    for method, group in groups.items():
        counts = {k: sum(bool(r[k]) for r in group) for k in metrics}
        totals.append(dict(method=method, total=n, **counts,
                           dot_attempted=sum(r['dot_ok'] is not None for r in group),
                           hand_attempted=sum(r['hand_ok'] is not None for r in group)))
        rates = [rate(v, n) for v in counts.values()]
        text.append(f'| {method} {METHODS[method]} | ' + ' | '.join(rates) + ' |')
    text += ['', '## 누락 손가락의 기존 HaCO 검출 여부별 DOT 배치', '',
             'A·B·C는 HaCO 검출이 필수다. 첫 행에서 네 방법의 공통 적용 범위를 비교한다.', '',
             '| 기존 HaCO | A | B | C | D |', '|---|---:|---:|---:|---:|']
    for detected, label in [(True, '검출'), (False, '미검출')]:
        values = []
        for group in groups.values():
            subset = [r for r in group if (r['cause'] not in ('geometry_only', 'neither')) == detected]
            values.append(rate(sum(r['placed'] for r in subset), len(subset)))
        text.append(f'| {label} | ' + ' | '.join(values) + ' |')
    text += ['', '## 시연별 결과', '', '| 시연 | 손 | 누락 | 기존 원인 | A | B | C | D |',
             '|---|---|---|---|---|---|---|---|']
    for group in zip(*groups.values()):
        r = group[0]
        label = f"| {r['case']} | {r['fingers']}지 | {r['digit']} | {CAUSES[r['cause']]} | "
        text.append(label + ' | '.join(map(outcome, group)) + ' |')
    write_csv(root/'summary.csv', rows)
    write_csv(root/'by_method.csv', totals)
    (root/'report.md').write_text('\n'.join(text)+'\n', encoding='utf-8')
    print('\n'.join(text), '\n', root/'report.md')
    if any(r['error'] for r in rows):
        raise RuntimeError('Inspect summary.csv and per-trial error.log before interpreting results')


def prepare_linkage(root, config):
    for method in config['methods']:
        dest = root/method/'native_linkage_table.npz'
        dest.parent.mkdir(exist_ok=True)
        if not dest.exists():
            tmp = dest.with_suffix('.tmp')
            shutil.copyfile(Path(config['baseline'])/dest.name, tmp)
            tmp.replace(dest)
        if digest(dest) != config['linkage_sha256']:
            raise ValueError('Changed native linkage')


def evaluate(root, config, workers):
    prepare_linkage(root, config)
    rows = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        jobs = {pool.submit(run_trial, root, m, s, config): (m, s)
                for s in config['samples'] for m in METHODS}
        for i, future in enumerate(as_completed(jobs), 1):
            method, sample = jobs[future]
            row = rows[future] = result_row(root, method, sample, future.result())
            print(f"[{i}/{len(jobs)}] {method} {row['case']} {row['fingers']}F {outcome(row)}", flush=True)
    publish(root, [rows[job] for job in jobs], config['mode'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=ROOT/'runs/attention_full')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--resume', action='store_true')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--targets-only', action='store_true')
    group.add_argument('--dot-only', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Expected at least one worker')
    mode = 'targets' if args.targets_only else 'dot' if args.dot_only else 'full'
    root = (args.output or ROOT/f'runs/recovery_{mode}').resolve()
    config = configuration(args.reference.resolve(), mode)
    print(f'{len(PILOT)} cases × {len(METHODS)} methods = {len(PILOT)*len(METHODS)} trials, {mode}, {root}')
    if args.plan:
        for case, n, digit, cause in PILOT:
            print(case, f'{n}F', DIGITS[digit], CAUSES[cause])
        return
    if any(root.is_relative_to(Path(config[k]).resolve()) for k in ('baseline', 'reference')):
        parser.error('Choose an output outside the original runs')
    if args.resume:
        if not (root/'config.json').is_file() or read(root/'config.json') != config:
            parser.error('Resume requires identical settings and checkpoints')
    elif root.exists():
        parser.error('Use --resume or a fresh --output')
    else:
        root.mkdir(parents=True)
    with (root/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume:
            checkpoint(root/'config.json', config)
        evaluate(root, config, args.workers)


if __name__ == '__main__':
    main()
