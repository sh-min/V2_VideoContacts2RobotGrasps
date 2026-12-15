"""Choose and refine a single contact set in the measured object orientation."""

from collections import Counter
from pathlib import Path

import numpy as np

from ..compare import recovery, refine_sites, surface_sites
from ..compare.dot_selection import v2_pool
from ..compare.fit import make_scene
from ..compare.full import checkpoint, read
from ..compare.inputs import Demo, load_hand
from ..compare.physics import evaluate_sites
from ..compare.placement import DotPlacement
from ..compare.support_pose import at_table
from ..files import digest
from ..initialization.settling import fingerprint
from ..stage03_surface_targets.dot_sets import separate, shortlist
from ..stage06_robot_hand.measurements import _pose


def save_pose(path, pose):
    tmp = path.with_suffix('.tmp.npy')
    np.save(tmp, pose, allow_pickle=False)
    tmp.replace(path)


def verify_inputs(folder):
    """A fully cached recording bypasses prepare(), so check its inputs here too."""
    source = read(folder / 'source.json')
    raw = Path(source['recording'])
    if digest(raw / 'initial_object_pose_world.npy') != source['initial_sha256']:
        raise ValueError('Changed initial object pose')
    for name, expected in source['files'].items():
        parent = folder if name == 'reference_pose.npy' else raw
        if digest(parent / name) != expected:
            raise ValueError(f'Changed Stage 1 input: {name}')


def prepare(batch, root, item):
    """Use the original orientation, fixing only the origin of table height."""
    attempt = Path(batch) / item['source']
    recording = attempt / attempt.parent.name
    folder = root / item['case']
    initial = recording / 'initial_object_pose_world.npy'
    pose = _pose(np.load(initial, allow_pickle=False))
    with np.load(recording / 'geometry.npz', allow_pickle=False) as g:
        reference = at_table(g['object_vertices'], pose)
    path = folder / 'reference_pose.npy'
    if path.exists():
        if not np.array_equal(np.load(path, allow_pickle=False), reference):
            raise ValueError('Changed reference pose')
    else:
        save_pose(path, reference)
    demo = Demo.from_recording(recording, path, item['episode'])
    demo.variant_weights, demo.variant_info = recovery.observations(demo, 'D')
    demo.surfaces = {}
    source = dict(
        item,
        recording=str(recording),
        files=demo.hashes,
        initial_sha256=digest(initial),
        height_shift_m=float(reference[2, 3] - pose[2, 3]),
        pose_kind='recorded_orientation',
        evidence=demo.variant_info,
    )
    source_file = folder / 'source.json'
    if source_file.exists() and read(source_file) != source:
        raise ValueError('Recording or pose changed during resume')
    checkpoint(source_file, source)
    demo.source_sha256 = digest(source_file)
    return demo


def select(demo, binding, placement, sites, config, pair):
    """Use one KP shortlist for both face and vertex samples, then optimize all fingers."""
    roles = binding.hand.entry['human_fingers']
    report = {
        'screening': dict(Counter(sites['reason'].tolist())),
        'tested': 0,
        'pose_kind': 'recorded_orientation',
        'selector': 'KP',
        'evidence': demo.variant_info,
    }
    if pair['missing_roles']:
        return None, dict(report, status='missing_evidence', missing_roles=pair['missing_roles'])
    if not np.any(sites['reason'] == 'ok'):
        return None, dict(report, status='missing_site')

    weights = demo.variant_weights
    _, anchors, _ = v2_pool(demo, binding, placement, weights=weights)
    pool = surface_sites.digit_pool(demo, sites, roles, weights, placement.radius_m)
    ix, costs, stats = shortlist(
        pool,
        len(roles),
        placement.radius_m,
        placement.support,
        anchors=anchors,
        options=config['options'],
        budget=config['budget'],
    )
    report.update(stats)
    if ix is None:
        return None, report
    ranking = recovery.rank(
        config, binding, pair, pool['point'][ix], pool['normal'][ix], costs, placement.support
    )
    pick = ix[ranking['winner']]
    original = {
        k: pool[k][pick] for k in ('point', 'normal', 'tri', 'bary', 'frame', 'center', 'offset', 'reason')
    }
    targets, details = refine_sites.optimize(
        demo, binding, original, placement, config['radius_m'], config['passes']
    )
    points, normals = targets['point_object'], targets['normal_object']
    checked = placement.check(points, normals)
    if (
        points.shape != (len(roles), 3)
        or not checked['valid'].all()
        or not separate(points, checked['centers_object_m'], placement.radius_m)
        or not np.allclose(checked['centers_object_m'], targets['aligned_centers_object_m'], atol=1e-9, rtol=0)
    ):
        raise ValueError('Inconsistent optimized contact set')
    report.update(details, ranking=ranking, shortlist_size=len(ix), initial_points=original['point'].tolist())
    return targets, report


def generate(root, demo, pair, chosen, folder, *, config):
    binding = load_hand(pair['fingers'])
    missing = [int(i) for i in binding.hand.entry['human_fingers'] if not len(demo.clouds[i][0])]
    pair.update(
        stage='selection', source_sha256=demo.source_sha256, missing_roles=missing, candidates=not missing
    )
    xml, model = make_scene(demo, binding, folder)
    placement = DotPlacement(xml, demo)
    key = fingerprint(model)
    if key not in demo.surfaces:
        demo.surfaces[key] = surface_sites.checked_sites(demo, placement, config['samples'])
    targets, report = select(demo, binding, placement, demo.surfaces[key], config, pair)
    report.update(physical_object_sha256=key, source_sha256=demo.source_sha256)
    pair['max_move_mm'] = max(report['displacement_mm']) if targets is not None else None
    evaluate_sites(
        root,
        demo,
        pair,
        chosen,
        folder,
        binding,
        model,
        placement,
        report.get('initial_support'),
        targets,
        report,
        'targets',
    )
    pair['selection_sha256'] = digest(folder / 'selection.json')
    if targets is not None:
        pair['targets_sha256'] = digest(folder / 'targets.npz')
