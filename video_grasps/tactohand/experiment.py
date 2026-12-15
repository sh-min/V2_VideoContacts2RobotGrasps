"""Use TactoHand probabilities with exactly the V2 geometry, KP selector and replay."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ..compare import recovery, recovery_batch as batch
from ..compare.ablation import load_paired
from ..compare.full import checkpoint, episode, read
from ..compare.physics import records
from ..compare.study import write_csv
from ..files import digest
from . import ROOT
from .predict import path_for, read_probs, recording

METHODS = {'TH_6mm': 'TactoHand ∩ Geometry 6 mm', 'TH_C': 'TactoHand 표면 투영', 'TH_D': 'TactoHand 연속 점수 결합'}
THRESHOLD = .52  # Matched to the frozen HACO baseline. D consumes the continuous probabilities.


def get_plan(pilot, mode):
    config, previous, todo = batch.plan(ROOT/'runs/attention_full', mode, ['C', 'D'], False)
    keys = batch.PILOT_KEYS if pilot else set(previous)
    results = {}
    for key in sorted(keys):
        prior = previous[key]['KP']
        arms = results[key] = {'KP': prior}
        if prior['stage'] == 'input':
            arms.update({m: dict(prior, method=m) for m in METHODS})
    jobs = []
    baseline = Path(config['baseline'])
    for item, hands in todo:
        selected = [n for n in hands if (item['case'], n) in results]
        if selected:
            jobs.append((item, selected, recording(baseline, item)))
    config.update(methods=METHODS, threshold=THRESHOLD, pilot=pilot, experiment=digest(Path(__file__)))
    return config, results, jobs


def observations(method, demo, prob, g):
    """Reuse measured geometry only. Never consume a HACO probability or contact mask."""
    points, labels = g['contact_points_object'], g['finger_labels']
    geometry = g['contact_mask']
    if (prob.shape != geometry.shape or not np.array_equal(g['source_frame_ids'], demo.frame_ids)
            or points.shape != (*prob.shape, 3) or not np.isfinite(points).all()):
        raise ValueError('Misaligned TactoHand and object geometry')
    detected = prob >= THRESHOLD
    weights = None
    if method == 'TH_6mm':
        mask = detected & geometry
    elif method == 'TH_C':
        mask = detected
    elif method == 'TH_D':
        pose = g['object_pose_cv']
        local = (g['raw_mano_cv'] - pose[:, None, :3, 3]) @ pose[:, :3, :3]
        distances = np.linalg.norm(local - points, axis=-1)
        if not np.isfinite(distances).all():
            raise ValueError('Invalid MANO to surface distances')
        mask, weights = recovery.evidence('D', detected, geometry, prob, distances, g['moved_vertices'])
    else:
        raise ValueError(method)
    clouds, scores, detected_frames = [], [], []
    for digit in range(5):
        part = labels == digit
        rows, cols = np.nonzero(mask & part)
        clouds.append((points[rows, cols], demo.frame_ids[rows]))
        detected_frames.append(int(detected[:, part].any(1).sum()))
        if weights is not None:
            scores.append(weights[rows, cols])
    demo.clouds = clouds
    demo.contact_source = method
    demo.variant_weights = scores or None
    demo.variant_info = dict(contact_source=method, estimator='TactoHand', threshold=THRESHOLD,
                             detected_frames=detected_frames,
                             active_frames=[len(np.unique(t)) for _, t in clouds],
                             active_vertex_samples=[len(p) for p, _ in clouds])


def load_demo(baseline, root, item, *, meta, expected):
    demo = load_paired(baseline, root, item, contact_source='geometry_only')
    path = path_for(item['case'])
    if digest(path) != expected or meta['geometry_sha256'] != demo.hashes['geometry.npz']:
        raise ValueError(f'Changed TactoHand inputs for {path}')
    prob = read_probs(path, meta)
    with np.load(demo.folder/'geometry.npz', allow_pickle=False) as g:
        observations(root.name, demo, prob, g)
    demo.variant_info.update(tactohand_sha256=expected)
    source = root/item['case']/'source.json'
    checkpoint(source, dict(read(source), prediction=str(path), **demo.variant_info))
    return demo


def run_group(root, method, config, item, hands, meta, expected):
    loader = partial(load_demo, meta=meta, expected=expected)
    return episode(Path(config['baseline']), root/method, item, dict(shared=config['shared_alpha']),
                   hands=hands, load_demo=loader, run_hand=partial(recovery.run_hand, config=config))


def result(root, method, pair, prior, mode):
    if pair.get('error') and not (pair['stage'] == 'fit' and pair['error'] == batch.FIT_FAILURE):
        raise RuntimeError(f"{method} {pair['case']} {pair['fingers']}f {pair['error']}")
    _, row = records(pair, method, prior, None, mode)
    batch.add_contact_metrics(root, row)
    info = pair['evidence']
    row.update(contact_source=info['contact_source'], active_frames=info['active_frames'],
               detected_frames=info.get('detected_frames'))
    return row


def evaluate(root, config, jobs, hashes, workers):
    recovery.prepare_linkage(root, config)
    total = sum(len(hands) for _, hands, _ in jobs)*len(METHODS)
    done = 0
    # Avoid serializing the whole cache index on every worker submission.
    worker_config = {k: v for k, v in config.items() if k != 'predictions'}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        tasks = {pool.submit(run_group, root, method, worker_config, item, hands, meta, hashes[item['case']]): method
                 for item, hands, meta in jobs for method in METHODS}
        for task in as_completed(tasks):
            method = tasks[task]
            try:
                pairs = task.result()
                for pair in pairs:
                    if pair.get('error') and not (pair['stage'] == 'fit' and pair['error'] == batch.FIT_FAILURE):
                        # Preserve the traceback. episode() archives incomplete runs when resumed.
                        p = root/method/pair['case']/f"{pair['fingers']}f/result.json"
                        p.rename(p.with_name('failed_result.json'))
                        raise RuntimeError(f"{p.parent}: {pair['error']}")
                done += len(pairs)
                print(f"[{done}/{total}] {method} {pairs[0]['case']}", flush=True)
            except BaseException:
                for pending in tasks:
                    pending.cancel()
                raise


def controls(config, results):
    """Only join complete HACO C/D pairs from the same KP experiment, never partial percentages."""
    roots = [ROOT/'runs/recovery_abcd_all_full', ROOT/'runs/recovery_cd_all_full']
    if config['pilot']:
        roots.append(ROOT/'runs/recovery_full')
    for folder in roots:
        path = folder/'config.json'
        if not path.is_file():
            continue
        other = read(path)
        fields = ('reference_summary', 'reference_manifest', 'shared_alpha', 'weight', 'options', 'budget',
                  'mujoco', 'torch', 'linkage_sha256')
        if (other.get('mode') != 'full' or other.get('failed_only')
                or any(other.get(k) != config[k] for k in fields)
                or any(other['methods'].get(m) != recovery.METHODS[m] for m in ('C', 'D'))):
            continue
        paths = [(key, m, folder/m/key[0]/f'{key[1]}f/result.json')
                 for key, arms in results.items() if arms['KP']['stage'] != 'input' for m in ('C','D')]
        if not all(p.is_file() for _, _, p in paths):
            continue
        rows = {}
        for key, method, p in paths:
            pair = read(p)
            if ((pair['case'], pair['fingers']) != key
                    or pair.get('evidence', {}).get('contact_source') != recovery.METHODS[method]):
                raise ValueError(f'Inconsistent HACO control: {p}')
            row = result(folder, method, pair, results[key]['KP'], config['mode'])
            rows[key, method] = dict(row, method='HACO_'+method)
        for key, arms in results.items():
            for m in ('C','D'):
                label = 'HACO_'+m
                arms[label] = rows.get((key, m), dict(arms['KP'], method=label))
        return folder
    return None


def publish(root, config, results):
    for (case, n), arms in results.items():
        if arms['KP']['stage'] == 'input':
            continue
        for method in METHODS:
            p = root/method/case/f'{n}f/result.json'
            if not p.is_file():
                raise FileNotFoundError(f'Incomplete TactoHand run. Resume run before reporting: {p}')
            pair = read(p)
            if (pair['evidence']['contact_source'] != method
                    or pair['evidence']['tactohand_sha256'] != config['predictions'][case]):
                raise ValueError(f'Inconsistent TactoHand checkpoint: {p}')
            arms[method] = result(root, method, pair, arms['KP'], config['mode'])
    source = controls(config, results)
    methods = (['HACO_C', 'HACO_D'] if source else []) + list(METHODS)
    rows, totals, paired = batch.group_results(results, methods, config['mode'])
    for row in [*rows, *totals, *paired]:
        for field in ('method', 'left', 'right'):
            if row.get(field) == 'KP':
                row[field] = 'HACO_6mm'
    write_csv(root/'summary.csv', rows)
    write_csv(root/'by_hand.csv', totals)
    write_csv(root/'paired.csv', paired)
    write_report(root, config, totals, paired, source)


def write_report(root, config, totals, paired, source):
    full = config['mode'] == 'full'
    fields = dict(placed='DOT 배치', static='정적 평형')
    metrics = dict(placed='DOT 배치')
    if full:
        fields.update(dot_success='DOT 인양', hand_success='손 인양', assigned_success='지정 접촉 성공',
                      strict_success='엄격 성공')
        metrics.update(dot_ok='DOT 인양', hand_ok='손 인양')
    lines = ['# TactoHand와 HACO 접촉 확률 비교', '',
             f"방법당 총 {totals[0]['planned']:,}건에 입력 실패 {totals[0]['input_blocked']}건을 포함한다.",
             'TH는 TactoHand다. 두 모델 모두 6mm와 C에 0.52를 적용하고 D는 연속 확률을 사용한다.',
             'C는 표면 투영, D는 접촉 확률과 기하 근접도의 결합이다. KP 가중치와 손 제어 조건을 고정했다.',
             f'기존 HACO C와 D는 `{source}`에서 읽었다.' if source else
             '일치하는 HACO C와 D의 전체 결과가 아직 없어 두 조건을 제외했다. 기존 평가 완료 후 report로 다시 집계할 수 있다.',
             '']
    headings = ['범위', '방법', *fields.values()] + (['손 성공/DOT 성공'] if full else [])
    lines.extend(['| ' + ' | '.join(headings) + ' |', '|---'*len(headings)+'|'])
    scope = {'all':'전체', 'outside_pilot':'파일럿 제외', 'kp_placement_failed':'기존 배치 실패'}
    for row in totals:
        label = scope[row['scope']] if row['fingers'] == 'all' else f"{row['fingers']}지"
        counts = [recovery.rate(row[k], row['planned']) for k in fields]
        if full:
            counts.append(recovery.rate(row['hand_success'], row['dot_success']))
        lines.append('| ' + ' | '.join([label, row['method'], *counts]) + ' |')
    lines += ['', '## 동일 조건에서 접촉 추정기만 교체했을 때의 변화', '',
              '| 조건 | 지표 | 성공 유지 | 기존 성공 중 실패 | 기존 실패 중 성공 | 순증 |',
              '|---|---|---|---|---|---|']
    for row in paired:
        if (row['scope'] != 'all' or row['fingers'] != 'all' or not row['left'].startswith('HACO_')
                or row['right'] != 'TH_'+row['left'][5:]):
            continue
        for metric, label in metrics.items():
            kept, lost, gained = [row[metric+'_'+suffix] for suffix in ('retained','lost','gained')]
            old = kept+lost
            lines.append(f"| {row['left'][5:]} | {label} | {recovery.rate(kept, old)} | "
                         f"{recovery.rate(lost, old)} | {recovery.rate(gained, row['planned']-old)} | {gained-lost:+d} |")
    (root/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines[:8+sum(t['scope']=='all' and t['fingers']=='all' for t in totals)]))
    print(root/'report.md')
