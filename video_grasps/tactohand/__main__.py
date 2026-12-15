"""Manage TactoHand prediction and evaluation without changing the HACO runs."""
import argparse
import fcntl
import subprocess

from ..compare.full import checkpoint, read
from ..files import digest
from . import ENV, ROOT, RUNS
from .experiment import METHODS, evaluate, get_plan, publish
from .predict import path_for, read_probs


def predictions(manifest, entries, command):
    missing = [m for m in entries if not path_for(m['case']).is_file()]
    if missing:
        if command == 'report':
            raise FileNotFoundError('Run prediction and evaluation before creating a report')
        py = ENV/'bin/python'
        if not py.is_file():
            raise RuntimeError('Run bash run_tactohand.sh setup first')
        checkpoint(manifest, missing)
        subprocess.run([str(py), '-B', '-m', 'video_grasps.tactohand.predict',
                        '--manifest', str(manifest)], cwd=ROOT, check=True)
    checksums = {}
    for meta in entries:
        path = path_for(meta['case'])
        read_probs(path, meta)
        checksums[meta['case']] = digest(path)
    return checksums


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('plan', 'predict', 'run', 'report'))
    parser.add_argument('--pilot', action='store_true', help='The same 12 failures as the original pilot')
    parser.add_argument('--targets-only', action='store_true', help='Stop at placement and static equilibrium')
    parser.add_argument('--workers', type=int, default=4, help='CPU workers for KP and MuJoCo')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Expected at least one worker')
    mode = 'targets' if args.targets_only else 'full'
    scope = 'pilot' if args.pilot else 'all'
    root = RUNS/f'{scope}_{mode}'
    config, results, jobs = get_plan(args.pilot, mode)
    entries = [meta for _, _, meta in jobs]
    available = sum(len(hands) for _, hands, _ in jobs)
    cached = sum(path_for(m['case']).is_file() for m in entries)
    print(f"TactoHand {scope}: {len(entries)} videos ({cached} cached), {sum(m['frames'] for m in entries)} frames. "
          f"{len(results)} cases/arm, {len(results)-available} input blocked/arm. "
          f"{len(METHODS)} × {available} = {len(METHODS)*available} evaluations.\n{root}", flush=True)
    if args.command == 'plan':
        return
    if args.command == 'report' and not (root/'config.json').is_file():
        parser.error(f'No evaluation under {root}')
    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        hashes = predictions(RUNS/'pending.json', entries, args.command)
        if args.command == 'predict':
            print(f"Verified {len(hashes)} predictions in {RUNS/'contacts'}")
            return
        config.update(predictions=hashes)
        path = root/'config.json'
        if path.exists():
            if read(path) != config:
                parser.error(f'Changed code, predictions or inputs. Preserve the previous run separately: {root}')
        else:
            root.mkdir()
            checkpoint(path, config)
        if args.command == 'run':
            evaluate(root, config, jobs, hashes, args.workers)
        publish(root, config, results)


if __name__ == '__main__':
    main()
