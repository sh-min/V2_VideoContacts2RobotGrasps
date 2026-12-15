"""Evaluate fixed hand-specific and shared controllers on the full HRDexDB manifest."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
import traceback
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from ..files import digest
from ..stage04_approach.open_closure import register_on_support
from ..stage06_robot_hand.measurements import _pose
from .dots import prepare_pair
from .fit import make_scene
from .inputs import Demo, HANDS, load_hand
from .prepare import CASES, ROOT, write_json
from .study import PILOT, calibrate, diagnose, policies, publish, split_for, write_csv
from .torque import MODES, get_hand, run_pair


BATCH = ROOT.parent/'VideoContacts2RobotGrasps/runs/hrdex_at_contact_hold_rga4772g'
SWEEP = ROOT/'runs/posture_k6lss4oh'


def read(path):
    return json.loads(path.read_text())


def checkpoint(path, data):
    tmp = path.with_suffix('.json.tmp')
    write_json(tmp, data)
    tmp.replace(path)


def pilot_weights(path):
    config = read(path.parent/'config.json')
    if config['substeps'] != [8] or config['leap_cap'] != .52:
        raise ValueError('Pilot must use 8 substeps and the same LEAP torque limit')
    for name, episode_id in PILOT.items():
        for n in HANDS:
            pair = read(Path(config['source'])/name/f'{n}f/result.json')
            if pair['object'] != name or int(pair['episode']) != episode_id or pair['fingers'] != n:
                raise ValueError(f'Unexpected pilot input for {name}/{n}f')
    return calibrate(read(path))


def manifest(batch):
    """Expand the video list across the four current hands, ignoring old hand outcomes."""
    keys = dict.fromkeys(item[0] for item in read(batch/'batch.json')['tasks'])
    if not keys:
        raise ValueError('Empty HRDexDB task list')
    for key in keys:
        name, episode = key.split('/')
        if not name or name in ('.', '..') or not episode.isdecimal():
            raise ValueError(f'Unexpected recording name {key}')
        split = split_for(name, int(episode))
        if split == 'calibration':
            relative = CASES[name]
        else:
            options = []
            for attempt in (batch/key).glob('*/attempt_*'):
                source = attempt/attempt.parent.name
                pose = attempt/'05_dot_lift/settled_pose.npy'
                if ((source/'geometry.npz').is_file() and (source/'haco_reference.npz').is_file()
                        and (pose.is_file() or (source/'initial_object_pose_world.npy').is_file())):
                    options.append((not pose.is_file(), attempt.relative_to(batch).as_posix()))
            relative = min(options)[1] if options else None
        yield dict(case=key, object=name, episode=int(episode), split=split, source=relative)


def settle(source, root, episode_dir):
    """Reconstruct missing tabletop poses once per recording with the hand parked away."""
    pose = _pose(np.load(source/'initial_object_pose_world.npy')).copy()
    with np.load(source/'geometry.npz') as g:
        mesh = SimpleNamespace(vertices=g['object_vertices'], faces=g['object_faces'])
    pose[2, 3] = -(mesh.vertices @ pose[2, :3]).min()
    binding = get_hand(3, root)
    wrist = np.eye(4)
    wrist[2, 3] = .5
    with TemporaryDirectory(dir=episode_dir) as tmp:
        _, model = make_scene(mesh, binding, Path(tmp))
        support = model.geom('object_collision').id, model.geom('support_surface').id
        rested, _, report = register_on_support(
            model, binding.hand, pose, wrist, np.zeros(9), duration=8.,
            support_geoms=support, settled_for_s=.60)
    checkpoint(episode_dir/'support.json', report)
    path = episode_dir/'settled_pose.npy'
    tmp_pose = episode_dir/'settled_pose.tmp.npy'
    np.save(tmp_pose, rested, allow_pickle=False)
    tmp_pose.replace(path)
    return path


def recording(batch, root, item):
    folder = root/item['case']
    if item['split'] == 'calibration':
        demo = Demo(item['object'])
    else:
        if item['source'] is None:
            raise FileNotFoundError(f"No paired recording for {item['case']}")
        attempt = batch/item['source']
        source = attempt/attempt.parent.name
        pose = attempt/'05_dot_lift/settled_pose.npy'
        if not pose.is_file():
            pose = folder/'settled_pose.npy'
            if not pose.is_file():
                pose = settle(source, root, folder)
        demo = Demo.from_recording(source, pose, item['episode'])
    info = dict(item, recording=str(demo.folder), pose=str(demo.pose_path), files=demo.hashes)
    source_file = folder/'source.json'
    if source_file.exists() and read(source_file) != info:
        raise ValueError('Recording changed after the previous checkpoint')
    checkpoint(source_file, info)
    return demo


def compare(root, demo, pair, chosen, folder, *, shared_only=False):
    prepare_pair(folder, demo, get_hand(pair['fingers'], root), pair)
    replay_hand(root, demo, pair, chosen, shared_only=shared_only)


def replay_hand(root, demo, pair, chosen, *, shared_only):
    n, case = pair['fingers'], pair['case']
    if not pair['dot_success']:
        return
    pair['stage'] = 'native'
    weights = ([chosen['shared']] if shared_only else
               sorted({a for a in policies(chosen, n).values() if a is not None}))
    replays = run_pair((root, root, case, n, 8, .52, MODES), alphas=weights,
                       demo=demo, include_position=not shared_only)
    for r in replays:
        if not r['dot'] or r['reference'] != 'dot_success':
            raise ValueError('Unmeasured DOT reference')
        r['status'] = diagnose(root, r)
        if r['mode'] == 'position':
            r['saturation_frames'] = None  # The effort motor is disabled in this baseline.
    pair.update(replays=replays, stage='complete')


def episode(batch, root, item, chosen, *, load_demo=None, run_hand=compare, hands=HANDS):
    folder = root/item['case']
    folder.mkdir(parents=True, exist_ok=True)
    done = {n: folder/f'{n}f/result.json' for n in hands}
    pending = [n for n in done if not done[n].exists()]
    if pending and load_demo is not None:
        # Paired experiments already have a verified baseline. A changed input
        # must stop the comparison without checkpointing new grasp failures.
        demo = load_demo(batch, root, item)
    elif pending:
        try:
            demo = recording(batch, root, item)
        except Exception as exc:
            demo = None
            error = f'{type(exc).__name__}: {exc}'
            (folder/'input_error.log').write_text(traceback.format_exc())
    for n in pending:
        dest = done[n].parent
        if dest.exists():
            # Preserve any partial files from an interrupted replay.
            dest.rename(Path(mkdtemp(prefix='incomplete_', dir=folder))/dest.name)
        dest.mkdir()
        pair = dict(item, fingers=n, hand=HANDS[n], stage='input')
        if demo is None:
            pair['error'] = error
        else:
            try:
                run_hand(root, demo, pair, chosen, dest)
            except Exception as exc:
                pair['error'] = f'{type(exc).__name__}: {exc}'
                (dest/'error.log').write_text(traceback.format_exc())
        checkpoint(done[n], pair)
    return [read(path) for path in done.values()]


def evaluate(args, config, scores):
    root = args.output
    config_path = root/'config.json'
    if args.resume:
        if read(config_path) != config:
            raise ValueError('Source, selection or experiment settings changed. Use a new --output.')
    else:
        checkpoint(config_path, config)
        write_csv(root/'calibration.csv', scores)
    chosen = config['alpha']
    if not (root/'native_linkage_table.npz').exists():
        with TemporaryDirectory(dir=root) as tmp:
            load_hand(2).hand.prepare_linkage(tmp)
            (Path(tmp)/'native_linkage_table.npz').replace(root/'native_linkage_table.npz')
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(episode, args.batch, root, item, chosen) for item in config['recordings']]
        for i, future in enumerate(as_completed(jobs), 1):
            group = future.result()
            results.extend(group)
            flags = []
            for row in group:
                stage = row['stage']
                if 'error' in row:
                    stage += '_error'
                elif stage == 'dot':
                    stage = 'dot_failed'
                elif stage == 'complete':
                    a = chosen[str(row['fingers'])]
                    stage = next(r['status'] for r in row['replays'] if r.get('alpha') == a)
                flags.append(f"{row['fingers']}f={stage}")
            print(f"[{i}/{len(jobs)}] {group[0]['case']}", *flags, flush=True)
            if i == 1 or i % 20 == 0 or i == len(jobs):
                totals = publish(root, results, chosen)
    for row in totals:
        if row['split'] == 'unseen' and row['fingers'] == 'all':
            print(f"{row['method']}  physical={row['success']}/{row['dot_success']} DOT successes"
                  f"  all={row['success']}/{row['planned']}  strict={row['strict']}  errors={row['errors']}")
            if row['method'] == 'shared':
                print(f"Robot-specific vs shared: +{row['robot_wins']} / -{row['robot_losses']}"
                      f"  ties={row['ties']}")
    print('Summary', root/'by_hand.csv', flush=True)
    print('Robot-specific failures and incomplete contacts', root/'issues.csv', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch', type=Path, default=BATCH)
    p.add_argument('--sweep', type=Path, default=SWEEP)
    p.add_argument('--output', type=Path, default=ROOT/'runs/full_alpha')
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--plan', action='store_true', help='List coverage and selected weights without simulation')
    p.add_argument('--resume', action='store_true', help='Continue interrupted hands in the same output')
    args = p.parse_args()
    if args.workers < 1:
        p.error('Use a positive number of workers')
    args.output, args.batch = args.output.resolve(), args.batch.resolve()
    pilot = args.sweep.resolve()/'summary.json'
    chosen, scores = pilot_weights(pilot)
    records = list(manifest(args.batch))
    config = dict(batch=str(args.batch), recordings=records, pilot=str(pilot), pilot_sha256=digest(pilot),
                  alpha=chosen, mujoco=mj.__version__, substeps=8, control_ms=2., leap_cap=.52)
    print('Episodes', dict(Counter(r['split'] for r in records)), 'hand pairs', len(records)*len(HANDS))
    print('Fixed alpha', chosen, flush=True)
    if args.plan:
        return
    if not args.resume:
        if args.output.exists():
            p.error('Output exists. Continue with --resume or choose a new --output.')
        args.output.mkdir(parents=True)
    elif not (args.output/'config.json').is_file():
        p.error('No full-study checkpoint in the specified output')
    print('Output', args.output, flush=True)
    with (args.output/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(args, config, scores)


if __name__ == '__main__':
    main()
