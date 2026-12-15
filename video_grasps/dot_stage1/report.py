"""Keep Stage 1 generation and subsequent physical outcomes on separate axes."""

from collections import Counter

from ..compare.full import checkpoint
from ..compare.recovery import rate
from ..compare.study import write_csv
from ..files import digest


def describe(pair, stage2):
    selection = pair['stage1'] if stage2 else pair['selection']
    row = {
        key: pair[key]
        for key in (
            'case',
            'object',
            'episode',
            'split',
            'hand',
            'fingers',
            'previous_placed',
            'candidates',
            'missing_roles',
        )
    }
    row.update(
        placed=selection['placed'],
        placement=selection['placement'],
        balanced=selection.get('balanced'),
        residual=selection.get('residual'),
        max_move_mm=pair.get('max_move_mm'),
    )
    if row['placed'] and not row['candidates']:
        raise ValueError('Missing contact evidence')
    if stage2:
        native = pair['replays'][0] if pair['stage'] == 'complete' else {}
        row.update(
            initialized=pair['initialized'],
            rechecked=pair.get('selection', {}).get('placed', False),
            balanced_at_rest=pair.get('selection', {}).get('balanced'),
            dot_attempted='dot_success' in pair,
            dot_ok=pair.get('dot_success', False),
            hand_ok=native.get('physical_success', False),
            status=native.get('status') or pair.get('status') or pair.get('dot_result') or pair['stage'],
            error=pair.get('error', ''),
        )
    return row


def publish(root, config, pairs):
    expected = {(j['item']['case'], n) for j in config['jobs'] for n in j['hands']}
    hashes = {(r['case'], r['fingers']): r['result_sha256'] for r in pairs}
    if len(pairs) != len(expected) or hashes.keys() != expected:
        raise ValueError('Incomplete Stage 1 cohort')
    stage2 = config['mode'] == 'full'
    rows = [describe(r, stage2) for r in sorted(pairs, key=lambda r: (r['case'], r['fingers']))]
    fields = {
        'previous_placed': '기존 배치',
        'candidates': '손가락별 후보',
        'placed': '최종 DOT 생성',
        'balanced': '정적 평형',
    }
    if stage2:
        fields.update(
            initialized='물체 정착',
            rechecked='정착 후 배치 유효',
            balanced_at_rest='정착 후 평형',
            dot_attempted='인양 시도',
            dot_ok='DOT 인양',
            hand_ok='손 인양',
        )
    lines = [
        '# ' + ('2단계 고정 DOT 인양' if stage2 else '1단계 영상 자세에서의 DOT 생성'),
        '',
        '기존 D_surface 배치 실패 사례만 집계했다.'
        if config['failed_only']
        else '선택한 시연과 손의 모든 사례를 포함했다.',
        '초기 자세에서 높이만 보정했다. 최종 DOT은 손가락 수에 맞고 물체·탁자·DOT 간 충돌 검사를 통과한 조합이다.',
        '정적 평형은 별도로 기록한다. 각 열의 분모는 해당 행의 전체 건수다.',
        '',
        '| 손 | ' + ' | '.join(fields.values()) + ' |',
        '|---|' + '---:|' * len(fields),
    ]
    stats = []
    for n in ['all', *sorted({r['fingers'] for r in rows})]:
        group = [r for r in rows if n == 'all' or n == r['fingers']]
        totals = {k: sum(bool(r[k]) for r in group) for k in fields}
        stats.append(dict(fingers=n, planned=len(group), **totals))
        label = '전체' if n == 'all' else f'{n}지'
        lines.append('| ' + ' | '.join([label, *[rate(v, len(group)) for v in totals.values()]]) + ' |')
    old = [r for r in rows if r['previous_placed']]
    blocked = [r for r in rows if not r['previous_placed']]
    lines += ['', '## 기존 D_surface와 동일 사례 비교', '']
    for g, label in [(blocked, '이전 실패 중 생성'), (old, '이전 성공 중 유지')]:
        if g:
            lines.append(f'- {label} {rate(sum(r["placed"] for r in g), len(g))}')
    counts = Counter(r['placement'] for r in rows if not r['placed'])
    if counts:
        lines += [
            '',
            '## 1단계 실패 사유',
            '',
            *[f'- {k} {rate(v, len(rows))}' for k, v in sorted(counts.items())],
        ]
    if stage2:
        lines += ['', '물체 정착과 재검사에서 실패한 사례도 1단계 결과를 유지한다.']
    write_csv(root / 'summary.csv', rows)
    write_csv(root / 'by_hand.csv', stats)
    (root / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    checkpoint(
        root / 'completed.json',
        {
            'config': digest(root / 'config.json'),
            'results': {f'{c}/{n}f': v for (c, n), v in sorted(hashes.items())},
        },
    )
    print('\n'.join(lines), root / 'report.md', sep='\n')
