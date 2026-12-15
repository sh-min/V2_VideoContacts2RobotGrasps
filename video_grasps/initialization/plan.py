"""Pair raw HRDexDB recordings with the frozen D_surface and CoACD controls."""

import csv
from pathlib import Path

from ..compare import experiments, recovery_batch
from ..compare.full import read
from ..files import digest
from .settling import DEFAULTS


def source_info(config, item, batch, hands):
    case = item['case']
    folder = Path(config['baseline']) / case
    attempt = Path(batch) / item['source']
    raw = attempt / attempt.parent.name
    initial = raw / 'initial_object_pose_world.npy'
    if (folder / 'source.json').exists():
        record = read(folder / 'source.json')
        recording = Path(record['recording'])
    else:
        # These recordings have a support failure report but no D_surface hand files.
        record = read(folder / 'support.json')
        recording = raw
    if record['case'] != case or not initial.is_file():
        raise ValueError(f'Missing original input for {case}')
    files = {key: record['files'][key] for key in ('geometry.npz', 'haco_reference.npz')}
    for key in files:
        if not (recording / key).is_file():
            raise FileNotFoundError(recording / key)
    anchors = {}
    for n in hands:
        selection = folder / f'{n}f' / 'selection.json'
        if selection.is_file():
            anchors[f'{n}f'] = digest(selection)
    return {
        'recording': str(recording),
        'files': files,
        'initial': str(initial),
        'initial_sha256': digest(initial),
        'episode': item['episode'],
        'anchors': anchors,
    }


def controls(path, config, items, keys):
    historical = read(path / 'config.json')
    for key in (
        'control_hash',
        'shared_alpha',
        'reference_manifest',
        'reference_summary',
        'object_folds',
        'samples',
        'mode',
        'options',
        'budget',
        'weight',
    ):
        if historical[key] != ('full' if key == 'mode' else config[key]):
            raise ValueError(f'Incompatible CoACD reference: {key}')
    if historical['methods']['coacd'] != config['methods']['coacd']:
        raise ValueError('Different CoACD parameters')
    rows = {}
    with (path / 'summary.csv').open(encoding='utf-8-sig') as stream:
        for raw in csv.DictReader(stream):
            k = raw['case'], int(raw['fingers'])
            if raw['method'] != 'coacd' or k not in keys:
                continue
            if k in rows:
                raise ValueError('Duplicate CoACD control')
            row = recovery_batch.baseline_row(path, items[k[0]], k[1], raw, config['mode'])
            rows[k] = dict(row, method='coacd')
    if rows.keys() != keys:
        raise ValueError('Incomplete CoACD reference cohort')
    return rows


def make_plan(args):
    if (
        args.workers < 1
        or args.max_faces < 0
        or not 0 < args.max_tilt_deg <= 90
        or len(set(args.colliders)) != len(args.colliders)
    ):
        raise ValueError('Invalid worker count, face count, tilt or duplicate collider')
    base = experiments.arguments(['--experiments', 'coacd' if 'coacd' in args.colliders else 'position'])
    base.reference, base.fingers, base.objects, base.targets_only = (
        args.reference,
        args.fingers,
        args.objects,
        args.targets_only,
    )
    config, hull, _ = experiments.plan(base)
    manifest = read(Path(config['reference']) / 'config.json')['recordings']
    items = {it['case']: it for it in manifest}
    batch = read(args.reference / 'config.json')['batch']
    old = {'hull': hull}
    options = None
    if 'coacd' in args.colliders:
        options = config['methods']['coacd']['options']
        previous = args.previous.resolve()
        old['coacd'] = controls(previous, config, items, hull.keys())
        config.update(
            previous=str(previous),
            previous_sha256=digest(previous / 'summary.csv'),
            previous_config=digest(previous / 'config.json'),
        )
    cases = {k[0] for k in hull}
    requested = set(args.cases or cases)
    if not requested <= cases:
        raise ValueError(f'Unknown or filtered cases: {sorted(requested - cases)}')
    methods, sources, jobs, pairs = {}, {}, [], {}
    for collider in args.colliders:
        label = 'abc_' + collider
        selected = {
            k: v
            for k, v in old[collider].items()
            if k[0] in requested and (not args.failed_only or not v['placed'])
        }
        if not selected:
            continue
        methods[label] = {'collider': collider}
        pairs[label] = selected
        for case in sorted({k[0] for k in selected}):
            it = items[case]
            if case != f'{it["object"]}/{it["episode"]}' or Path(it['object']).name != it['object']:
                raise ValueError('Invalid recording key')
            if case not in sources:
                sources[case] = source_info(config, it, batch, config['fingers'])
            hands = [n for n in config['fingers'] if (case, n) in selected]
            jobs.append((label, it, hands))
    if not jobs:
        raise ValueError('No selected recording and hand pairs')
    package = Path(__file__).parent
    config['code'].update({str(f.relative_to(package.parent)): digest(f) for f in package.glob('*.py')})
    config.update(
        methods=methods,
        coacd_options=options,
        batch=batch,
        sources=sources,
        failed_only=args.failed_only,
        objects=sorted({items[k]['object'] for k in sources}),
        settling=dict(DEFAULTS, max_faces=args.max_faces, max_tilt_deg=args.max_tilt_deg),
    )
    return config, pairs, jobs
