"""Run a 3-demonstration × 4-hand comparison. No learning or raw video processing."""
import argparse
import os
from pathlib import Path
import tempfile
import traceback

os.environ.setdefault('MUJOCO_GL', 'egl')

from .prepare import CASES, MODELS, ROOT, write_json
os.environ['CGR_MODEL_DIR'] = str(MODELS)

from .dots import prepare_pair
from .inputs import Demo, HANDS, load_hand
from .review import publish, video
from .transfer import transfer


def trial(folder, demo, binding, check, render, row):
    result = prepare_pair(folder, demo, binding, row, check=check)
    if check:
        return
    model, fit, targets, report, loads = result
    row['stage'] = 'native'
    row.update(transfer(folder, demo, model, binding, fit, targets, report, loads))
    row['stage'] = 'complete'
    if render:
        try:
            video(folder, demo, row['fingers'])
            row['video'] = row['folder']+'/comparison.mp4'
        except Exception as error:
            row['video_error'] = str(error)
            (folder/'video_error.log').write_text(traceback.format_exc())
            print('Video error:', error, flush=True)


def batch(root, args):
    check = args.action == 'plan'
    hands = {n:load_hand(n) for n in args.fingers}
    if 2 in hands:
        hands[2].hand.prepare_linkage(root)
    rows = []
    total = len(hands)*len(args.objects)
    for name in args.objects:
        demo = Demo(name)
        for n, binding in hands.items():
            key = f'{name}/{n}f'
            print(f'[{len(rows)+1}/{total}] {key}  {binding.hand.name}', flush=True)
            folder = root/key
            folder.mkdir(parents=True)
            row = dict(object=name, episode=demo.episode, fingers=n, hand=binding.hand.name, folder=key)
            try:
                trial(folder, demo, binding, check, not args.no_video, row)
                if check:
                    print(f"  ready  max pad error {row['fit_max_mm']:.1f} mm", flush=True)
                else:
                    print(f"  DOT={row['dot_success']}  hand={row['physical_success']}  "
                          f"strict={row['strict_success']}  peak={row['peak_cm']:.2f} cm  {row['reference']}", flush=True)
            except Exception as error:
                row['error'] = str(error)
                (folder/'error.log').write_text(traceback.format_exc())
                traceback.print_exc()
            rows.append(row)
            if not check:
                write_json(folder/'result.json', row)
                publish(root, rows)
    errors = sum('error' in r or 'video_error' in r for r in rows)
    if check:
        print(f'Input and pose checks: {len(rows)-errors}/{total}. No lift trials run.')
    else:
        dots = sum(bool(r.get('dot_success')) for r in rows)
        pairs = sum(bool(r.get('paired_success')) for r in rows)
        print(f'DOT successes {dots}/{total}, paired physical successes {pairs}/{dots}, errors {errors}')
        print('Report:', (root/'index.html').as_uri())
    return int(errors > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan','run'])
    parser.add_argument('--objects', choices=CASES, nargs='+', default=list(CASES))
    parser.add_argument('--fingers', type=int, choices=HANDS, nargs='+', default=list(HANDS))
    parser.add_argument('--no-video', action='store_true', help='Skip MP4 rendering, retain force plots and replays.')
    parser.add_argument('--output', type=Path, help='New output directory for run only.')
    args = parser.parse_args()
    if len(set(args.objects)) != len(args.objects) or len(set(args.fingers)) != len(args.fingers):
        parser.error('Select each object and hand only once')
    if args.action == 'plan':
        if args.output:
            parser.error('plan uses temporary files')
        with tempfile.TemporaryDirectory() as tmp:
            return batch(Path(tmp), args)
    if args.output:
        root = args.output.resolve()
        root.mkdir(parents=True, exist_ok=False)
    else:
        (ROOT/'runs').mkdir(exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix='compare_', dir=ROOT/'runs'))
    print('Output:', root, flush=True)
    return batch(root, args)


if __name__ == '__main__':
    raise SystemExit(main())
