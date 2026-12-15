"""Wrench reranking of V2 candidates (B) and fixed archived DOTs (C)."""
import csv
import json
from pathlib import Path

import numpy as np

from ..files import digest
from ..stage03_surface_targets.dot_sets import choose, screen, separate
from .inputs import HANDS, MissingSite, NoSeparatedSet

ARCHIVE_HANDS = {**HANDS, 3: 'shadow_dexee'}


def archive_index(root, cases, fingers):
    """Only HRDexDB rows actually studied in Stage 3 belong to the C cohort."""
    entries = {}
    with (root/'comparison.csv').open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['dataset'] != 'hrdex':
                continue
            n = int(row['fingers'])
            case = f"{row['object']}/{int(row['episode'])}"
            key = case, n
            if case not in cases or n not in fingers:
                continue
            directory = row['directory']
            folder = root/directory
            if (key in entries or row['hand'] != ARCHIVE_HANDS[n] or not directory.startswith('case_')
                    or not directory[5:].isdecimal() or folder.resolve().parent != root.resolve()
                    or row['status'] not in ('placed', 'missing_site', 'overlap')):
                raise ValueError(f'Invalid or duplicate Stage 3 record for {key}')
            placed = row['status'] == 'placed'
            path = folder/'targets.npz'
            report = json.loads((folder/'report.json').read_text())
            if (report['status'] != row['status'] or report['input_folder'] != row['folder']
                    or Path(row['folder']).parts[-4:-1] != (row['object'], row['episode'], row['hand'])
                    or placed != path.is_file() or len(report['human_roles']) != n):
                raise ValueError(f'Inconsistent Stage 3 report for {key}')
            entries[key] = dict(case=case, fingers=n, archive_hand=row['hand'], archive_dir=str(folder),
                                archive_status=row['status'], archive_prior=row['baseline'] != 'no_prior',
                                archive_balanced=report['support']['balanced'] if placed else None,
                                archive_roles=report['human_roles'], archive_digits=report['fingers'],
                                archive_sha256=digest(path) if placed else None)
    return entries


def fixed_set(samples, placement):
    """Assess one fixed combination without changing or replacing its contacts."""
    if (samples['reason'] != 'ok').any():
        return dict(status='invalid_site', reasons=samples['reason'].tolist())
    if not separate(samples['point'], samples['center'], placement.radius_m):
        return dict(status='overlap')
    return dict(status='placed', support=placement.support.solve(samples['point'], samples['normal']))


def v2_pool(demo, binding, placement, *, weights=None):
    """Reconstruct the original score winner before the additional feasibility tests."""
    try:
        choices, costs, frames = demo.target_candidates(binding, weights=weights)
    except MissingSite as exc:
        return None, None, dict(status='missing_site', reason=str(exc))
    indices = np.concatenate(choices)
    slots = np.repeat(np.arange(len(choices)), list(map(len, choices)))
    tri, bary = demo.hull_witnesses(indices)
    # V2 has a distance cost, not a learned confidence. A one-diameter increase
    # over the best cost halves this digit's relative observation weight.
    relative = np.concatenate([c[ix] - c[ix].min() for c, ix in zip(costs, choices)])
    samples = dict(slot=slots, hull=indices, point=demo.vertices[demo.hull_ids[indices]],
                   normal=demo.normals[indices], tri=tri, bary=bary,
                   frame=np.stack(frames)[slots, indices],
                   quality=1. / (1. + relative/(2*placement.radius_m)))
    pool = screen(samples, demo.vertices, demo.faces, placement)
    try:
        selected = demo.target_indices(binding, choices, costs)
    except NoSeparatedSet:
        return pool, None, dict(status='no_separated_set')
    mask = indices == selected[slots]
    prior = {key: value[mask] for key, value in pool.items()}
    return pool, prior['point'], fixed_set(prior, placement)


def select_b(demo, binding, placement, pool, anchors, *, options, budget):
    if pool is None:
        return None, dict(status='missing_site')
    ix, report = choose(pool, len(binding.finger_names), placement.radius_m, placement.support,
                        anchors=anchors, options=options, budget=budget)
    if ix is None:
        return None, report
    targets = demo.hull_targets(binding, pool['hull'][ix], pool['frame'][ix])
    targets.update(aligned_centers_object_m=pool['center'][ix], alignment_m=pool['offset'][ix],
                   source_quality=pool['quality'][ix])
    if anchors is not None:
        report['displacement_mm'] = (1000*np.linalg.norm(anchors-pool['point'][ix], axis=1)).tolist()
    return targets, report


def select_c(demo, binding, placement, entry):
    """Transfer object-frame sites by human digit, never by robot joint or slot index."""
    if entry['archive_status'] != 'placed':
        return None, dict(status='archive_' + entry['archive_status'])
    path = Path(entry['archive_dir'])/'targets.npz'
    if digest(path) != entry['archive_sha256']:
        raise ValueError('Archived contact set changed')
    with np.load(path, allow_pickle=False) as data:
        old = dict(data)
    hand = binding.hand
    roles = hand.entry['human_fingers']
    previous = old['assigned_human_digits'].tolist()
    n = len(roles)
    if (str(old['hand']) != entry['archive_hand'] or entry['fingers'] != n
            or entry['case'].split('/')[-1] != str(demo.episode)
            or str(old['geometry_sha256']) != demo.hashes['geometry.npz']
            or old['finger_names'].tolist() != entry['archive_digits']
            or previous != entry['archive_roles'] or sorted(previous) != sorted(roles)
            or old['source_frame_ids_per_finger'].shape != (n,)
            or not np.isin(old['source_frame_ids_per_finger'], demo.frame_ids).all()
            or old['triangle_id'].shape != (n,)):
        raise ValueError('Archive hand, mesh, episode, frames or digit assignment differs')
    order = np.array([previous.index(role) for role in roles])
    sites = dict(point=old['point_object'][order], normal=old['normal_object'][order],
                 tri=old['triangle_id'][order], bary=old['barycentric'][order])
    checked = screen(sites, demo.vertices, demo.faces, placement)
    report = fixed_set(checked, placement)
    report.update(archive_indices=order.tolist(), origins=old['source_kind'][order].tolist())
    if report['status'] != 'placed':
        return None, report
    targets = dict(hand=hand.name, finger_names=np.array(binding.finger_names), human_fingers=roles,
                   model_sha256=hand.entry['source']['model_sha256'], geometry_sha256=demo.hashes['geometry.npz'],
                   point_object=sites['point'], normal_object=sites['normal'], triangle_id=sites['tri'],
                   barycentric=sites['bary'], source_frame_ids_per_finger=old['source_frame_ids_per_finger'][order],
                   source_kind=old['source_kind'][order], archive_hand=entry['archive_hand'],
                   archive_sha256=entry['archive_sha256'], aligned_centers_object_m=checked['center'],
                   alignment_m=checked['offset'])
    return targets, report
