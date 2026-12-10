"""Compare filmed and native 3-D finger bends on two fits of the same demonstration."""
import argparse
import json
from pathlib import Path

import numpy as np
from grasp_retargeting.native_hands import NativeHand

from ..files import digest
from .approach_shape import ApproachShape, chain_bends
from .audit import _rigid


FINGERS = ('F0', 'F1', 'F2')
SITES = ('j1_site', 'j2_site', 'j3_site', 'fingertip_site')


def _saved_chains(run, shape, ids, inspect_frame):
    hand = shape.hand
    model = json.loads((run / 'native_model.json').read_text())
    if (model['id'] != hand.name or model['source']['model_sha256'] != hand.entry['source']['model_sha256']
            or model['source']['assets_sha256'] != hand.entry['source']['assets_sha256']
            or model['human_fingers'] != [0, 1, 2] or [g['id'] for g in model['finger_groups']] != list(FINGERS)):
        raise ValueError('Expected the pinned DexEE hand, assets and ordered thumb/index/middle mapping')
    trajectory = run / 'trajectory.npz'
    with np.load(trajectory, allow_pickle=False) as fit:
        if (str(fit['embodiment']) != hand.name or str(fit['source_revision']) != hand.entry['source']['revision']
                or list(fit['joint_names']) != hand.joint_names or not np.array_equal(ids, fit['source_frame_ids'])):
            raise ValueError('Trajectory joint order, source frames or model revision disagree')
        qpos, roots, valid = fit['qpos'], fit['root_pose_cv'], fit['valid']
        version = int(fit['fit_version'])
    if (qpos.shape != (len(ids), hand.model.nq) or roots.shape != (len(ids), 4, 4) or valid.shape != ids.shape
            or valid.dtype.kind != 'b' or not np.isfinite(qpos[valid]).all()):
        raise ValueError('Invalid saved joint commands, camera wrist poses or validity mask')
    _rigid(roots[valid], 'root_pose_cv')
    camera_chains = np.full((len(ids), len(FINGERS), len(SITES), 3), np.nan)
    inspected_signed = None
    for row in np.flatnonzero(valid):
        hand.set_qpos(qpos[row])
        camera_chains[row] = hand.data.site_xpos[shape.sites] @ roots[row, :3, :3].T + roots[row, :3, 3]
        if ids[row] == inspect_frame:
            inspected_signed = np.rad2deg(shape.robot_bends())
    provenance = dict(run=str(run), trajectory_sha256=digest(trajectory), fit_version=version,
                      valid_frame_count=int(valid.sum()))
    return camera_chains, valid, provenance, inspected_signed


def _paired_digit(ids, source_contact, shared_valid, human_chain, baseline_chain, candidate_chain, inspected):
    turns = {name: np.rad2deg(chain_bends(chain)) for name, chain in
             [('human', human_chain), ('baseline', baseline_chain), ('candidate', candidate_chain)]}
    tip_error = {name: 1000 * np.linalg.norm(chain[:, -1] - human_chain[:, -1], axis=1)
                 for name, chain in [('baseline', baseline_chain), ('candidate', candidate_chain)]}
    onset = np.flatnonzero(source_contact)
    before = ids < ids[onset[0]] if len(onset) else np.ones(len(ids), bool)
    shape_rows = shared_valid & before & np.all(np.isfinite(turns['human']), axis=1)
    tip_rows = shared_valid & before & np.isfinite(human_chain[:, -1]).all(axis=1)
    count = int(shape_rows.sum())
    summary = dict(first_source_contact_frame=int(ids[onset[0]]) if len(onset) else None,
                   shared_precontact_frames=int(np.sum(shared_valid & before)), shape_frame_count=count,
                   tip_frame_count=int(tip_rows.sum()), human_bend_min_deg=None, human_bend_max_deg=None)
    if count:
        summary.update(human_bend_min_deg=turns['human'][shape_rows].min(axis=0).tolist(),
                       human_bend_max_deg=turns['human'][shape_rows].max(axis=0).tolist())
    inspected_row = {}
    for name in ('human', 'baseline', 'candidate'):
        pair = turns[name][inspected] if inspected is not None else []
        inspected_row[name] = dict(bend_deg=[float(x) if np.isfinite(x) else None for x in pair] if len(pair) else None)
        if name == 'human':
            continue
        error = abs(turns[name][shape_rows] - turns['human'][shape_rows])
        summary[name] = dict(mean_absolute_bend_error_deg=error.mean(axis=0).tolist() if count else None,
                             mean_tip_error_mm=float(np.mean(tip_error[name][tip_rows])) if tip_rows.any() else None)
        distance = tip_error[name][inspected] if inspected is not None else np.nan
        inspected_row[name]['tip_error_mm'] = float(distance) if np.isfinite(distance) else None
    return summary, inspected_row


def compare_shape(baseline, candidate, *, inspect_frame=43):
    baseline, candidate = Path(baseline).resolve(), Path(candidate).resolve()
    geometry = baseline / 'geometry.npz'
    geometry_sha = digest(geometry)
    if digest(candidate / 'geometry.npz') != geometry_sha:
        raise ValueError('Compare two fits from the same measured geometry')
    with np.load(geometry, allow_pickle=False) as g:
        ids, joints, labels, contact = (g[k] for k in ('source_frame_ids', 'joints_cv', 'finger_labels', 'contact_mask'))
    if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in 'iu' or (ids < 0).any() or (ids[1:] <= ids[:-1]).any()
            or joints.shape != (len(ids), 21, 3) or labels.ndim != 1 or labels.dtype.kind not in 'iu'
            or contact.shape != (len(ids), len(labels)) or contact.dtype.kind != 'b'):
        raise ValueError('Invalid human landmarks, contact annotations or source frames')
    hand = NativeHand('shadow_dexee')
    shape = ApproachShape(hand)
    old, old_valid, old_meta, old_signed = _saved_chains(baseline, shape, ids, inspect_frame)
    new, new_valid, new_meta, new_signed = _saved_chains(candidate, shape, ids, inspect_frame)
    shared = old_valid & new_valid
    matches = np.flatnonzero(ids == inspect_frame)
    row = int(matches[0]) if len(matches) else None
    per_digit, example = {}, {}
    for f, name in enumerate(FINGERS):
        human_chain = joints[:, 1+4*f:5+4*f]
        per_digit[name], example[name] = _paired_digit(ids, contact[:, labels == f].any(axis=1), shared, human_chain,
                                                       old[:, f], new[:, f], row)
        for label, turns in (('baseline', old_signed), ('candidate', new_signed)):
            example[name][label]['signed_flexion_deg'] = turns[f].tolist() if turns is not None else None
    return dict(hand=hand.name, model_sha256=hand.entry['source']['model_sha256'], geometry_sha256=geometry_sha,
                source_frame_count=len(ids), shared_valid_frame_count=int(shared.sum()), baseline=old_meta,
                candidate=new_meta, precontact=per_digit,
                inspect_frame=dict(source_frame=inspect_frame, available=row is not None, fingers=example),
                joint_order=['proximal_to_middle', 'middle_to_distal'],
                angle_definition='Unsigned 3-D angle between consecutive forward link vectors, zero when straight. '
                                 'Uses the four MANO landmarks per digit and native j1/j2/j3/fingertip sites.',
                precontact_definition='All shared valid source frames strictly before the first human contact '
                                      'annotation of that digit, or all shared valid frames if never annotated.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--inspect-frame', type=int, default=43)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.suffix != '.json' or args.inspect_frame < 0:
        parser.error('Expected a .json output and a nonnegative source frame ID')
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    report = compare_shape(args.baseline, args.candidate, inspect_frame=args.inspect_frame)
    content = json.dumps(report, indent=2, allow_nan=False) + '\n'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        try:
            stream.write(content)
            stream.flush()
        except BaseException:
            args.output.unlink(missing_ok=True)
            raise
    def display(values):
        if values is None:
            return 'n/a'
        return ' / '.join('n/a' if value is None else f'{value:.1f}' for value in values)
    f2 = report['inspect_frame']['fingers']['F2']
    for name in ('human', 'baseline', 'candidate'):
        print(f"Frame {args.inspect_frame} F2 {name} middle/distal turn (deg) {display(f2[name]['bend_deg'])}")
    for finger, row in report['precontact'].items():
        for name in ('baseline', 'candidate'):
            result = row[name]
            print(f"{finger} {name} precontact bend MAE (deg) {display(result['mean_absolute_bend_error_deg'])}, "
                  f"mean tip error (mm) {display([result['mean_tip_error_mm']])}")
    print(args.output.resolve())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
