"""Retarget grasp videos and refit native hands from calibrated geometry and HaCO."""
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import numpy as np
from grasp_retargeting import cli as upstream
from grasp_retargeting.native_hands import source_entries

from video_grasps.files import digest
from .wrist import FIT_VERSION, HACO_FIT_VERSION, PALM_GUIDE


DEXEE = 'shadow_dexee'
NATIVE_HACO_WORKER = 'video_grasps.stage01_retarget.native_haco'
WORKER = 'video_grasps.stage01_retarget.dexee_retarget'
GEOMETRY = ('geometry.npz', 'geometry_report.json')
POSE = 'initial_object_pose_world.npy'
HACO_REFERENCE = 'haco_reference.npz'


def wrist_options(parser):
    parser.add_argument('--wrist-guide', choices=(PALM_GUIDE,),
                        help='DexEE anatomical wrist and finger-base guidance (default: human-palm)')
    parser.add_argument('--world-up-file', type=Path,
                        help='Optional height audit calibration: dataset-world up vector (3,) or '
                             'object-to-upright-world pose (4,4) for the first selected source frame.')


def parser():
    cli = upstream.parser()
    commands = next(action for action in cli._actions if action.dest == 'command')
    for name in ('plan', 'run'):
        wrist_options(commands.choices[name])
    refit = commands.add_parser('refit', help='Reuse measured geometry to refit a native hand in a fresh directory')
    refit.add_argument('--hand', choices=(DEXEE, 'robotiq_2f85', 'leap_hand', 'shadow_hand'), default=DEXEE)
    refit.add_argument('--source', type=Path, required=True, help='Directory containing geometry.npz and geometry_report.json')
    refit.add_argument('--output', type=Path, required=True)
    refit.add_argument('--sigma', type=float, default=2.5)
    refit.add_argument('--max-iterations', type=int, default=60)
    refit.add_argument('--render', action='store_true', help='Render the refitted trajectory at the original frame rate')
    refit.add_argument('--processed', type=Path, help='Relocated prepared clip (default: geometry report)')
    refit.add_argument('--camera-calibration', type=Path, help='Relocated copy of the source camera calibration')
    refit.add_argument('--baseline', type=Path, help='Optional comparison video aligned to source frame zero')
    refit.add_argument('--haco-reference', type=Path, help='Right-MANO HaCO probabilities aligned to the measured source clip')
    refit.add_argument('--plan', action='store_true', help='Show inputs and commands without writing')
    wrist_options(refit)
    return cli


def wrist_config(args):
    calibration = args.world_up_file.expanduser().resolve() if args.world_up_file else None
    version = HACO_FIT_VERSION if getattr(args, 'haco_reference', None) else FIT_VERSION
    return {'version': version, 'mode': PALM_GUIDE, 'world_up_file': str(calibration) if calibration else None,
            'world_up_sha256': digest(calibration) if calibration else None}


def solver_args(config):
    args = ['--wrist-guide', config['mode']]
    if config['world_up_file']:
        args.extend(['--world-up-file', config['world_up_file']])
    return args


def execute(stage, command):
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    if stage in ('geometry', 'render') and env.get('CGR_IMAGE_PYTHONPATH'):
        env['PYTHONPATH'] = env['CGR_IMAGE_PYTHONPATH']
    subprocess.run(command, env=env, check=True)


def show(output, steps):
    print(f'Output: {output}', flush=True)
    for stage, command in steps:
        print(f'[{stage}] {shlex.join(command)}', flush=True)


def write_record(path, manifest):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(manifest, indent=2) + '\n')
    temporary.replace(path)


def geometry_hashes(output):
    return {name: digest(output / name) for name in GEOMETRY}


def full_run(args, guide):
    output, manifest, steps = upstream.build_plan(args)
    manifest['dexee_wrist'] = guide
    for stage, command in steps:
        if stage == 'retarget':
            command[command.index('-m') + 1] = WORKER
            command.extend(solver_args(guide))
    show(output, steps)
    if args.command == 'plan':
        return
    if args.from_stage != 'geometry' and not args.resume:
        raise ValueError('--from-stage retarget/render requires --resume')
    manifest['mano_sha256'] = digest(manifest['mano_model'])
    with upstream.exclusive_output(output):
        record = output / 'native_run.json'
        if args.resume:
            previous = json.loads(record.read_text()) if record.is_file() else {}
            hashes = previous.pop('geometry_sha256', None)
            trajectory_hash = previous.pop('trajectory_sha256', None)
            if previous != manifest:
                raise ValueError('Resume requires the same source, solver, wrist guide and calibration. '
                                 'Use refit with a fresh output for legacy trajectories.')
            if args.from_stage != 'geometry':
                if hashes != geometry_hashes(output):
                    raise ValueError('Geometry differs from the completed geometry stage')
                manifest['geometry_sha256'] = hashes
            if args.from_stage == 'render':
                if not trajectory_hash or trajectory_hash != digest(output / 'trajectory.npz'):
                    raise ValueError('Render requires the trajectory from a completed retarget stage')
                manifest['trajectory_sha256'] = trajectory_hash
        elif any(output.iterdir()):
            raise FileExistsError(f'Choose an empty output directory: {output}')
        write_record(record, manifest)
        for stage, command in steps:
            execute(stage, command)
            if stage == 'geometry':
                manifest['geometry_sha256'] = geometry_hashes(output)
                write_record(record, manifest)
            elif stage == 'retarget':
                manifest['trajectory_sha256'] = digest(output / 'trajectory.npz')
                write_record(record, manifest)


def refit(args, guide):
    source, output = (path.expanduser().resolve() for path in (args.source, args.output))
    if output == source or output in source.parents or source in output.parents:
        raise ValueError('Choose separate source and output directories')
    if not math.isfinite(args.sigma) or not 0 < args.sigma <= 30 or args.max_iterations < 1:
        raise ValueError('Expected 0 < sigma <= 30 and at least one solver iteration')
    if args.baseline and not args.render:
        raise ValueError('--baseline requires --render')
    report = json.loads((source / 'geometry_report.json').read_text())
    old_clip = Path(report['source_processed'])
    clip = (args.processed or old_clip).expanduser().resolve()
    old_calib = Path(report['camera_calibration'])
    calib = (args.camera_calibration or old_calib).expanduser().resolve()
    for old_path, new_path in ((old_clip / 'camera.json', clip / 'camera.json'), (old_calib, calib)):
        if not new_path.is_file():
            raise FileNotFoundError(new_path)
        if old_path.is_file() and old_path.resolve() != new_path and digest(old_path) != digest(new_path):
            raise ValueError(f'Relocated input differs from the source: {new_path}')
    camera = json.loads((clip / 'camera.json').read_text())
    with np.load(source / 'geometry.npz', allow_pickle=False) as geometry:
        ids = geometry['source_frame_ids']
        if ids.ndim != 1 or ids.size == 0 or not np.array_equal(ids, report['source_frames']):
            raise ValueError('Cached geometry and report have different source frames')
        if ids[0] < 0 or ids[-1] >= camera['frames'] or not np.all(np.diff(ids) == 1):
            raise ValueError('Cached geometry falls outside the clip timeline')
        if not np.allclose(camera['K'], geometry['K']) or list(geometry['image_size']) != [camera['width'], camera['height']]:
            raise ValueError('Clip intrinsics differ from the cached geometry')
    baseline = args.baseline.expanduser().resolve() if args.baseline else None
    haco_path = args.haco_reference.expanduser().resolve() if args.haco_reference else None
    haco_hash = None
    if haco_path is not None:
        print(f'HaCO source: {haco_path}', flush=True)
        if haco_path.is_file() or not args.plan:
            from .haco_audit import load_haco_reference

            haco_hash = digest(haco_path)
            load_haco_reference(haco_path, source / 'geometry.npz', ids)
    if args.render:
        for path in (clip / 'video_L.mp4', clip / 'inpaint_processor/background.mkv', clip / 'interaction_objects/object_mask.npy', baseline):
            if path is not None and not path.is_file():
                raise FileNotFoundError(path)
    worker = WORKER if args.hand == DEXEE else NATIVE_HACO_WORKER
    guide_args = solver_args(guide) if guide is not None else []
    steps = [('retarget', [os.environ.get('CGR_NATIVE_PYTHON', sys.executable), '-u', '-m', worker,
                           '--hand', args.hand, '--output', str(output), '--sigma', str(args.sigma),
                           '--max-iterations', str(args.max_iterations), *guide_args])]
    if haco_path is not None:
        steps[0][1].extend(['--haco-reference', str(output / HACO_REFERENCE)])
    if args.render:
        cmd = [os.environ.get('CGR_IMAGE_PYTHON', sys.executable), '-u', '-m', 'grasp_retargeting.mesh_preview',
               '--processed', str(clip), '--output', str(output), '--native-hand', args.hand]
        if baseline:
            cmd.extend(['--baseline', str(baseline)])
        steps.append(('render', cmd))
    print(f'Cached geometry: {source} (source frames {ids[0]}–{ids[-1]})', flush=True)
    show(output, steps)
    if args.plan:
        return
    with upstream.exclusive_output(output):
        if any(output.iterdir()):
            raise FileExistsError(f'Refit needs a fresh output directory: {output}')
        manifest = {'hand': args.hand, 'model_source': source_entries()[args.hand]['source'],
                    'geometry_source': str(source), 'source_geometry_sha256': geometry_hashes(source),
                    'processed': str(clip), 'camera_sha256': digest(clip / 'camera.json'),
                    'camera_calibration': str(calib), 'camera_calibration_sha256': digest(calib),
                    'start_frame': int(ids[0]), 'frames': int(ids.size), 'sigma': args.sigma,
                    'max_iterations': args.max_iterations, 'baseline': str(baseline) if baseline else None}
        if guide is not None:
            manifest['dexee_wrist'] = guide
        if haco_path is not None:
            shutil.copyfile(haco_path, output / HACO_REFERENCE)
            if digest(output / HACO_REFERENCE) != haco_hash:
                raise ValueError('HaCO reference changed while preparing the refit')
            manifest['haco_reference'] = {'source': str(haco_path), 'sha256': haco_hash, 'file': HACO_REFERENCE}
        shutil.copyfile(source / 'geometry.npz', output / 'geometry.npz')
        if digest(output / 'geometry.npz') != manifest['source_geometry_sha256']['geometry.npz']:
            raise ValueError('Source geometry changed while preparing the refit')
        report.update(source_processed=str(clip), camera_calibration=str(calib))
        write_record(output / 'geometry_report.json', report)
        if (source / POSE).is_file():
            shutil.copyfile(source / POSE, output / POSE)
        manifest['geometry_sha256'] = geometry_hashes(output)
        write_record(output / 'native_run.json', manifest)
        for stage, command in steps:
            execute(stage, command)


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if args.command == 'prepare-models':
        return upstream.main(argv)
    if args.hand != DEXEE:
        if args.wrist_guide is not None or args.world_up_file is not None:
            cli.error('Wrist guidance is only available for shadow_dexee')
        if args.command == 'refit':
            if args.haco_reference is None:
                cli.error('Native HaCO refit requires --haco-reference')
            return refit(args, None)
        return upstream.main(argv)
    guide = wrist_config(args)
    if args.command == 'refit':
        return refit(args, guide)
    return full_run(args, guide)


if __name__ == '__main__':
    main()
