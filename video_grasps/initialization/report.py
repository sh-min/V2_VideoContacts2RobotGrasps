"""Stage coverage and paired outcomes. Keep every requested recording in the denominator."""

from collections import Counter

from ..compare import experiments
from ..compare.full import read
from ..compare.physics import changes, totals
from ..compare.recovery import rate
from ..compare.study import write_csv


def result(root, label, pair, old, mode):
    row = experiments.result(root, label, pair, old, mode)
    for key in (
        'generated',
        'missing_roles',
        'initialized',
        'height_only_ok',
        'pose_change_deg',
        'bottom_m',
        'material_bottom_m',
        'attempts',
        'support_sha256',
    ):
        row[key] = pair[key]
    row.update(previous_placement=old['placement'], previous_method=old['method'])
    if row['placed'] and not (row['generated'] and row['initialized']):
        raise ValueError('Placed without candidates or support')
    return row


def summarize(rows, mode, measured):
    data = totals(rows, mode)
    if measured:
        for key in ('generated', 'height_only_ok', 'initialized'):
            data[key] = sum(r[key] for r in rows)
        data['both_ready'] = sum(r['generated'] and r['initialized'] for r in rows)
        data['placed_given_ready_pct'] = (
            100 * data['placed'] / data['both_ready'] if data['both_ready'] else None
        )
    if mode == 'full':
        data['assigned_success'] = sum(bool(r.get('assigned_ok')) for r in rows)
    return data


def registrations(root, label, rows):
    for case in sorted({key[0] for key in rows}):
        report = read(root / label / case / 'support.json')
        attempts = report['attempts']
        winner = report['selected']
        selected = attempts[winner] if winner is not None else {}
        outcomes = Counter(t['status'] for t in attempts)
        violations = Counter()
        for attempt in attempts:
            if attempt['status'] != 'accepted':
                violations.update(attempt['violations'])
        yield {
            'method': label,
            'case': case,
            'attempts': len(attempts),
            'accepted': outcomes['accepted'],
            'unsettled': outcomes['unsettled'],
            'collider_height': outcomes['collider_height'],
            'height_only_ok': report['height_only_ok'],
            'initialized': report['initialized'],
            'winner': winner,
            'initial_bottom_m': report['initial_bottom_m'],
            'bottom_m': selected.get('bottom_m'),
            'material_bottom_m': selected.get('material_bottom_m'),
            'rotation_deg': selected.get('rotation_deg'),
            'translation_m': selected.get('translation_m'),
            'longest_stable_s': max(t['longest_stable_s'] for t in attempts),
            'unsuccessful_attempt_violations': dict(violations),
        }


def publish(root, config, controls, results):
    mode = config['mode']
    fields = {
        'generated': '접촉 후보',
        'initialized': '물체 정착',
        'placed': 'DOT 배치',
        'static': '정적 평형',
    }
    if mode == 'full':
        fields.update(
            dot_success='DOT 인양',
            hand_success='손 인양',
            assigned_success='지정 접촉',
            strict_success='엄격 성공',
        )
    lines = [
        '# 접촉 후보 생성과 물체 정착 결과',
        '',
        '이전 배치 실패 사례만 포함한 결과다.' if config['failed_only'] else '선택한 시연과 손의 전체 결과다.',
        '접촉 후보는 필요한 손가락마다 관측으로 점수를 매긴 메시 후보가 있는 경우다. 정착은 손과 독립적으로 검사한다.',
        '각 열의 분모는 초기화 실패까지 포함한 해당 행의 전체 건수다. 이전 실험에서 분리 측정하지 않은 항목은 —로 표시한다.',
        '',
        '| 조건 | 손 | 방법 | ' + ' | '.join(fields.values()) + ' |',
        '|---|---|---|' + '---:|' * len(fields),
    ]
    combined, by_hand, paired, poses = [], [], [], []
    for label, old in controls.items():
        new = results[label]
        if new.keys() != old.keys():
            raise ValueError(f'Incomplete cohort for {label}')
        poses.extend(registrations(root, label, new))
        combined.extend(r for key in sorted(old) for r in (old[key], new[key]))
        for n in ['all', *sorted({k[1] for k in old})]:
            matches = [(old[k], new[k]) for k in sorted(old) if n == 'all' or k[1] == n]
            diff = changes(matches, mode)
            for key in ('placed', 'balanced', 'dot_ok', 'hand_ok'):
                if key + '_gained' in diff:
                    diff[key + '_retained'] = sum(bool(a.get(key) and b.get(key)) for a, b in matches)
            paired.append(dict(experiment=label, fingers=n, **diff))
            for index, group in enumerate(zip(*matches)):
                stats = summarize(group, mode, index == 1)
                method = group[0]['method']
                by_hand.append(dict(experiment=label, fingers=n, method=method, **stats))
                if n == 'all' or len(group) != len(old):
                    scope = '전체' if n == 'all' else f'{n}지'
                    values = [rate(stats[k], len(group)) if k in stats else '—' for k in fields]
                    lines.append('| ' + ' | '.join([label, scope, method, *values]) + ' |')
    lines += [
        '',
        '## 물체 자세를 시연별로 한 번씩 집계한 결과',
        '',
        '| 조건 | 높이만 보정 | 추가 지지면 탐색 포함 | 높이 보정 실패 중 복구 |',
        '|---|---:|---:|---:|',
    ]
    for label in controls:
        group = [p for p in poses if p['method'] == label]
        h = sum(p['height_only_ok'] for p in group)
        c = sum(p['initialized'] for p in group)
        recovered = rate(c - h, len(group) - h)
        lines.append(f'| {label} | {rate(h, len(group))} | {rate(c, len(group))} | {recovered} |')
    lines += [
        '',
        '## 같은 손과 시연에서의 DOT 배치 변화',
        '',
        '| 조건 | 이전 성공 유지 | 기존 실패 중 복구 | 기존 성공 중 실패 |',
        '|---|---:|---:|---:|',
    ]
    for diff in paired:
        if diff['fingers'] != 'all':
            continue
        kept, gained, lost = (diff['placed_' + x] for x in ('retained', 'gained', 'lost'))
        recovered = rate(gained, diff['planned'] - kept - lost)
        retained = rate(kept, kept + lost)
        lines.append(f'| {diff["experiment"]} | {retained} | {recovered} | {rate(lost, kept + lost)} |')
    lines += [
        '',
        '## 이전 실패 유형별 복구',
        '',
        '| 조건 | 이전 실패 | 접촉 후보 | 물체 정착 | DOT 배치 복구 |',
        '|---|---|---:|---:|---:|',
    ]
    for label, rows in results.items():
        for cause, name in [('input_blocked', '초기 자세'), ('collider_height', '충돌 형상 높이')]:
            subset = [r for r in rows.values() if r['previous_placement'] == cause]
            if subset:
                values = [
                    rate(sum(bool(r[k]) for r in subset), len(subset))
                    for k in ('generated', 'initialized', 'placed')
                ]
                lines.append('| ' + ' | '.join([label, name, *values]) + ' |')
    lines += [
        '',
        '## 이번 실험의 DOT 배치 실패',
        '',
        '두 단계가 모두 실패하면 접촉 후보 부족으로 한 번만 집계한다. 세부 판정은 summary.csv에 기록한다.',
        '',
        '| 조건 | 접촉 후보 부족 | 후보 확보 후 정착 실패 | 정착 후 배치 실패 | 전체 실패 |',
        '|---|---:|---:|---:|---:|',
    ]
    for label, rows in results.items():
        total = len(rows)
        missing = sum(not r['generated'] for r in rows.values())
        unsettled = sum(r['generated'] and not r['initialized'] for r in rows.values())
        failed = sum(not r['placed'] for r in rows.values())
        counts = [missing, unsettled, failed - missing - unsettled, failed]
        lines.append('| ' + ' | '.join([label, *(rate(n, total) for n in counts)]) + ' |')
    write_csv(root / 'summary.csv', combined)
    write_csv(root / 'by_hand.csv', by_hand)
    write_csv(root / 'paired.csv', paired)
    write_csv(root / 'registration.csv', poses)
    (root / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(root / 'report.md')
