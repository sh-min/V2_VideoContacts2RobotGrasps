"""Generate final DOT sets without settling. Optionally lift a completed run separately."""

import argparse
import csv
import fcntl
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path

from ..compare import experiments, recovery
from ..compare.full import BATCH, checkpoint, episode, read
from ..compare.inputs import HANDS
from ..compare.prepare import ROOT
from ..files import digest
from ..initialization.settling import DEFAULTS
from . import generate, lift
from .report import publish


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', type=Path, default=ROOT / 'runs/attention_full')
    p.add_argument('--batch', type=Path, default=BATCH)
    p.add_argument('--failed-only', action='store_true', help='Original D_surface placement failures')
    p.add_argument('--cases', nargs='+', help='Recording keys, e.g. orange/0')
    p.add_argument('--objects', nargs='+')
    p.add_argument('--fingers', nargs='+', type=int, choices=HANDS)
    p.add_argument('--lift-from', type=Path, help='Read a completed Stage 1 folder and run Stage 2 separately')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--output', type=Path)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--plan', action='store_true')
    return p.parse_args(argv)


def plan(args):
    if args.workers < 1:
        raise ValueError('Expected positive --workers')
    source = Path(__file__).resolve().parents[1]
    code = {
        str(p.relative_to(source)): digest(p)
        for folder in (
            'dot_stage1',
            'compare',
            'stage03_surface_targets',
            'stage05_lift',
            'stage06_robot_hand',
        )
        for p in (source / folder).glob('*.py')
    }
    packages = {name: version(name) for name in ('numpy', 'scipy', 'trimesh', 'point-cloud-utils', 'mujoco')}
    code['initialization/settling.py'] = digest(source / 'initialization/settling.py')
    if args.lift_from:
        if args.cases or args.objects or args.failed_only or args.fingers:
            raise ValueError('--lift-from uses the exact Stage 1 cohort')
        root = args.lift_from.resolve()
        cfg = read(root / 'config.json')
        manifest = read(root / 'completed.json')
        if cfg['mode'] != 'targets' or manifest['config'] != digest(root / 'config.json'):
            raise ValueError('Expected a completed Stage 1 run')
        cfg.update(
            mode='full',
            lift_from=str(root),
            stage1_manifest=digest(root / 'completed.json'),
            results=manifest['results'],
            settling=DEFAULTS,
            code=code,
            packages=packages,
            methods={'lift': 'position'},
        )
        return cfg
    pinned = ROOT / 'benchmarks/d_surface_v1'
    spec = read(pinned / 'config.json')
    cfg, items, _ = recovery.reference_data(args.reference.resolve(), 'targets')
    for k in (
        'options',
        'budget',
        'weight',
        'object_folds',
        'reference_manifest',
        'shared_alpha',
        'linkage_sha256',
    ):
        if cfg[k] != spec[k]:
            raise ValueError(f'Changed D_surface model or settings: {k}')
    with (pinned / 'summary.csv').open(encoding='utf-8-sig') as f:
        old = {
            (r['case'], int(r['fingers'])): r['placed'] == 'True'
            for r in csv.DictReader(f)
            if r['method'] == 'D_surface'
        }
    if old.keys() != {(case, n) for case in items for n in HANDS}:
        raise ValueError('Unmatched D_surface benchmark')
    if set(args.objects or []) - {i['object'] for i in items.values()} or set(args.cases or []) - items.keys():
        raise ValueError('Unknown recording or object')
    batch = args.batch.resolve()
    jobs = []
    for case, it in items.items():
        if (args.objects and it['object'] not in args.objects) or (args.cases and case not in args.cases):
            continue
        hands = sorted(n for n in set(args.fingers or HANDS) if not args.failed_only or not old[case, n])
        if not hands:
            continue
        if (
            case != f'{it["object"]}/{it["episode"]}'
            or Path(it['object']).name != it['object']
            or it['object'] in ('', '.', '..')
            or not it['source']
        ):
            raise ValueError('Invalid recording')
        attempt = batch / it['source']
        raw = attempt / attempt.parent.name
        for key in ('geometry.npz', 'haco_reference.npz', 'initial_object_pose_world.npy'):
            if not (raw / key).is_file():
                raise FileNotFoundError(raw / key)
        jobs.append({'item': it, 'hands': hands, 'previous': [n for n in hands if old[case, n]]})
    if not jobs:
        raise ValueError('No matching hand cases')
    cfg.update(
        batch=str(batch),
        jobs=jobs,
        methods={'dots': 'position'},
        failed_only=args.failed_only,
        samples=spec['samples'],
        unranked_objects=spec['unranked_objects'],
        radius_m=0.010,
        passes=2,
        code=code,
        packages=packages,
    )
    return cfg


def group(root, config, job):
    it, hands = job['item'], job['hands']
    stage2 = config['mode'] == 'full'
    method = 'lift' if stage2 else 'dots'
    dest = root / method
    case = it['case']
    source = Path(config['lift_from']) if stage2 else Path(config['batch'])
    if stage2:
        source = source / 'dots'
    elif (dest / case / 'source.json').exists():
        generate.verify_inputs(dest / case)
    for n in hands:
        rel = f'{case}/{n}f'
        if stage2:
            if digest(source / rel / 'result.json') != config['results'][rel]:
                raise ValueError(f'Changed Stage 1 result: {rel}')
            lift.verify(source / rel, read(source / rel / 'result.json'))
        file = dest / rel / 'result.json'
        if file.exists() and experiments.needs_retry(read(file)):
            file.rename(file.with_name('failed_result.json'))
    pairs = episode(
        source,
        dest,
        it,
        {'shared': config['shared_alpha']},
        hands=hands,
        load_demo=partial(lift.prepare, config=config) if stage2 else generate.prepare,
        run_hand=partial(lift.lift if stage2 else generate.generate, config=config),
    )
    for pair in pairs:
        n = pair['fingers']
        folder = dest / case / f'{n}f'
        if experiments.needs_retry(pair):
            raise RuntimeError(f'{folder}/error.log: {pair["error"]}')
        if stage2:
            if (
                pair['stage1_sha256'] != config['results'][f'{case}/{n}f']
                or digest(folder.parent / 'support.json') != pair['support_sha256']
            ):
                raise ValueError('Mixed lift checkpoints')
        else:
            lift.verify(folder, pair)
        pair.update(previous_placed=n in job['previous'], result_sha256=digest(folder / 'result.json'))
    return pairs


def evaluate(root, config, workers):
    if config['mode'] == 'full':
        recovery.prepare_linkage(root, config)
    rows = []
    count = sum(len(j['hands']) for j in config['jobs'])
    shared = {k: v for k, v in config.items() if k not in ('jobs', 'results')}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        tasks = []
        for job in config['jobs']:
            case = job['item']['case']
            saved = (
                {f'{case}/{n}f': config['results'][f'{case}/{n}f'] for n in job['hands']}
                if 'results' in config
                else {}
            )
            tasks.append(pool.submit(group, root, dict(shared, results=saved), job))
        try:
            for future in as_completed(tasks):
                pairs = future.result()
                rows.extend(pairs)
                print(f'[{len(rows)}/{count}] {pairs[0]["case"]}', flush=True)
        except BaseException:
            for task in tasks:
                task.cancel()
            raise
    publish(root, config, rows)


def main():
    args = arguments()
    config = plan(args)
    label = 'failed' if config['failed_only'] else 'all'
    name = 'dot_stage2' if args.lift_from else 'dot_stage1'
    root = (args.output or ROOT / 'runs' / f'{name}_{label}').resolve()
    if any(
        root.is_relative_to(Path(config[k]).resolve())
        for k in ('baseline', 'reference', 'batch', 'lift_from')
        if k in config
    ):
        raise SystemExit('Choose an output outside the input directories')
    jobs = config['jobs']
    print(root)
    print(
        f'{len(jobs)} recordings, {sum(len(j["hands"]) for j in jobs)} hand cases, '
        f'{sum(len(j["hands"]) - len(j["previous"]) for j in jobs)} previously unplaced, '
        f'settling={"enabled" if args.lift_from else "disabled"}',
        flush=True,
    )
    if args.resume and (not (root / 'config.json').exists() or read(root / 'config.json') != config):
        raise SystemExit('Resume requires the same code, scope and settings')
    if args.plan:
        return
    if not args.resume:
        if root.exists():
            raise SystemExit('Use --resume or choose a new --output')
        root.mkdir(parents=True)
    with (root / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume:
            checkpoint(root / 'config.json', config)
        evaluate(root, config, args.workers)


if __name__ == '__main__':
    main()
