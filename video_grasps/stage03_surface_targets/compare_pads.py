"""Compare simultaneous Stage 3 pad witnesses on two fits of the same demonstration."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..files import save_npz
from ..stage02_fingertips.pads import fingertip_trajectory
from .scan import scan_surface_targets
from .targets import MissingSurfaceWitness, surface_targets


def _all_witness_frames(run, pad, dots_file, options, inspect_frame):
    save_npz(dots_file, pad)
    # The ordinary Stage 3 scan rules out frames by center distance and examines
    # the others up to the first complete set of witnesses.
    scan, _ = scan_surface_targets(run, dots_file, 0 if inspect_frame is None else inspect_frame, **options)
    tested = set(scan['tested_frames'])
    selected = scan['selected_frame']
    qualified = [] if selected is None else [selected]
    for frame in scan['coarse_candidate_frames']:
        if frame in tested:
            continue
        try:
            surface_targets(run, dots_file, frame, **options)
        except MissingSurfaceWitness:
            continue
        qualified.append(frame)
    valid = pad['source_frame_ids'][pad['valid']].tolist()
    inspected = None
    if inspect_frame is not None:
        gaps = scan['preferred_pad_center_gap_mm']
        inspected = dict(source_frame=inspect_frame, pad_center_distance_to_mesh_mm=gaps,
                         all_pads_have_witness=(inspect_frame in qualified) if gaps is not None else None)
    return dict(run=str(run), trajectory_sha256=scan['trajectory_sha256'], inspected_frame=inspected,
                valid_frames=valid, valid_frame_count=len(valid),
                exact_candidate_count=len(scan['coarse_candidate_frames']),
                simultaneous_witness_frames=sorted(qualified), simultaneous_witness_count=len(qualified))


def compare_pads(baseline, candidate, *, pad_neighborhood_m, max_gap_m=.002, penetration_m=.001,
                 inspect_frame=None):
    """Count every eligible source frame; a valid run with no witnesses has count zero."""
    baseline, candidate = Path(baseline).resolve(), Path(candidate).resolve()
    pads = [fingertip_trajectory(run) for run in (baseline, candidate)]
    old, new = pads
    if (old['geometry_sha256'] != new['geometry_sha256'] or old['hand'] != new['hand']
            or old['model_sha256'] != new['model_sha256'] or tuple(old['finger_names']) != tuple(new['finger_names'])
            or not np.array_equal(old['source_frame_ids'], new['source_frame_ids'])):
        raise ValueError("Expected the same measured clip, native hand and finger assignments")
    options = dict(pad_neighborhood_m=pad_neighborhood_m, max_gap_m=max_gap_m, penetration_m=penetration_m)
    with TemporaryDirectory() as tmp:
        before = _all_witness_frames(baseline, old, Path(tmp) / 'baseline.npz', options, inspect_frame)
        after = _all_witness_frames(candidate, new, Path(tmp) / 'candidate.npz', options, inspect_frame)
    shared = set(before['valid_frames']) & set(after['valid_frames'])
    eligible_before = set(before['simultaneous_witness_frames']) & shared
    eligible_after = set(after['simultaneous_witness_frames']) & shared
    paired = dict(valid_frame_count=len(shared), baseline_witness_count=len(eligible_before),
                  candidate_witness_count=len(eligible_after), gained_frames=sorted(eligible_after - eligible_before),
                  lost_frames=sorted(eligible_before - eligible_after))
    return dict(hand=old['hand'], finger_names=list(old['finger_names']), model_sha256=old['model_sha256'],
                geometry_sha256=old['geometry_sha256'], source_frame_count=len(old['source_frame_ids']),
                pad_neighborhood_mm=1000 * pad_neighborhood_m, max_gap_mm=1000 * max_gap_m,
                max_penetration_mm=1000 * penetration_m, baseline=before, candidate=after, common_valid_frames=paired)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--pad-neighborhood-mm', type=float, required=True)
    parser.add_argument('--max-gap-mm', type=float, default=2.)
    parser.add_argument('--max-penetration-mm', type=float, default=1.)
    parser.add_argument('--inspect-frame', type=int, help='Also report pad-center distances for this source frame')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.suffix != '.json':
        raise ValueError("Choose a new .json report path")
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(f"Choose a fresh output path: {args.output}")
    report = compare_pads(args.baseline, args.candidate, pad_neighborhood_m=args.pad_neighborhood_mm / 1000.,
                          max_gap_m=args.max_gap_mm / 1000., penetration_m=args.max_penetration_mm / 1000.,
                          inspect_frame=args.inspect_frame)
    content = json.dumps(report, indent=2, allow_nan=False) + '\n'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        try:
            stream.write(content)
            stream.flush()
        except BaseException:
            args.output.unlink(missing_ok=True)
            raise
    matched = report['common_valid_frames']
    print(f"Stage 3 simultaneous pad witnesses on {matched['valid_frame_count']} shared valid frames: "
          f"baseline {matched['baseline_witness_count']}, candidate {matched['candidate_witness_count']}")
    if args.inspect_frame is not None:
        for label in ('baseline', 'candidate'):
            gaps = report[label]['inspected_frame']['pad_center_distance_to_mesh_mm']
            distances = 'no valid frame' if gaps is None else ', '.join(f'{f} {d:.1f} mm' for f, d in gaps.items())
            print(f'Frame {args.inspect_frame} {label} pad-center distances: {distances}')
    print(args.output.resolve())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
