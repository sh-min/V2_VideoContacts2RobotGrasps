"""Generate object-frame contact candidates, register colliders and evaluate matched hands."""

import argparse
import fcntl
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

from ..compare import recovery
from ..compare.full import checkpoint, read
from ..compare.inputs import HANDS
from ..compare.prepare import ROOT
from .pipeline import run_group
from .plan import make_plan
from .settling import DEFAULTS


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', type=Path, default=ROOT / 'runs/haco_d_surface_all_full')
    p.add_argument('--previous', type=Path, default=ROOT / 'runs/d_surface_v1_all_full')
    p.add_argument('--colliders', choices=['hull', 'coacd'], nargs='+', default=['hull', 'coacd'])
    p.add_argument('--fingers', type=int, choices=list(HANDS), nargs='+', default=list(HANDS))
    p.add_argument('--objects', nargs='+')
    p.add_argument('--cases', nargs='+', help='Recording keys such as orange/0')
    p.add_argument('--failed-only', action='store_true', help='Previously unplaced cases for each collider')
    p.add_argument('--targets-only', action='store_true', help='Stop after DOT placement and static balance')
    p.add_argument(
        '--max-faces',
        type=int,
        default=DEFAULTS['max_faces'],
        help='Additional support planes, 0 for height only',
    )
    p.add_argument('--max-tilt-deg', type=float, default=DEFAULTS['max_tilt_deg'])
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--plan', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--output', type=Path)
    return p.parse_args(argv)


def evaluate(root, config, controls, jobs, workers):
    from .report import publish, result

    recovery.prepare_linkage(root, config)
    results = {label: {} for label in controls}
    total = sum(len(hands) for _, _, hands in jobs)
    done = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        futures = {}
        for label, it, hands in jobs:
            case = it['case']
            subset = dict(config, sources={case: config['sources'][case]})
            future = pool.submit(run_group, root, subset, label, it, hands)
            futures[future] = (label, case)
        try:
            for future in as_completed(futures):
                label, case = futures[future]
                try:
                    for pair in future.result():
                        key = case, pair['fingers']
                        if key in results[label]:
                            raise ValueError('Duplicate checkpoint')
                        results[label][key] = result(root, label, pair, controls[label][key], config['mode'])
                        done += 1
                except Exception as exc:
                    error = root / label / case / 'group_error.log'
                    error.parent.mkdir(parents=True, exist_ok=True)
                    with error.open('a', encoding='utf-8') as stream:
                        traceback.print_exc(file=stream)
                    raise RuntimeError(f'{label} {case} failed, see {error}') from exc
                print(f'[{done}/{total}] {label} {case}', flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    publish(root, config, controls, results)


def main():
    args = arguments()
    config, controls, jobs = make_plan(args)
    scope = 'failed' if args.failed_only else 'all'
    root = (args.output or ROOT / 'runs' / f'init_abc_{scope}_{config["mode"]}').resolve()
    print(root)
    for label, rows in controls.items():
        print(
            f'{label}: {len({k[0] for k in rows})} recordings, {len(rows)} hand cases, '
            f'{sum(not r["placed"] for r in rows.values())} previously unplaced'
        )
    print(f'{len(jobs)} registrations, {sum(map(len, controls.values()))} hand cases', flush=True)
    if any(
        root.is_relative_to(Path(config[k]).resolve())
        for k in ('control', 'reference', 'previous', 'batch', 'baseline')
        if k in config
    ):
        raise SystemExit('Use an output outside source directories')
    if args.resume and (not (root / 'config.json').is_file() or read(root / 'config.json') != config):
        raise SystemExit('Resume requires the original code, inputs and settings')
    if args.plan:
        if args.resume:
            from ..compare.experiments import needs_retry

            saved = [root / m / it['case'] / f'{n}f/result.json' for m, it, ns in jobs for n in ns]
            print(sum(path.is_file() and not needs_retry(read(path)) for path in saved), 'stored results')
        return
    if not args.resume:
        if root.exists():
            raise SystemExit('Use --resume or a new --output')
        root.mkdir(parents=True)
    with (root / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume:
            checkpoint(root / 'config.json', config)
        evaluate(root, config, controls, jobs, args.workers)


if __name__ == '__main__':
    main()
