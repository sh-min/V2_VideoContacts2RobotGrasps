"""Physical evaluation of frozen Stage 1 contacts. Never regenerate contacts here."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..compare.fit import make_scene
from ..compare.full import checkpoint, read
from ..compare.inputs import Demo
from ..compare.physics import evaluate_sites
from ..compare.placement import DotPlacement
from ..compare.torque import get_hand
from ..files import digest
from ..initialization import settling
from ..stage03_surface_targets.dot_sets import screen, separate
from .generate import save_pose


def verify(folder, pair):
    if digest(folder.parent / 'source.json') != pair['source_sha256']:
        raise ValueError('Changed Stage 1 source')
    if digest(folder / 'selection.json') != pair['selection_sha256']:
        raise ValueError('Changed Stage 1 selection')
    if pair['selection']['placed'] and digest(folder / 'targets.npz') != pair['targets_sha256']:
        raise ValueError('Changed Stage 1 targets')


def prepare(source, root, item, *, config):
    src = Path(source) / item['case']
    record = read(src / 'source.json')
    folder = root / item['case']
    demo = Demo.from_recording(Path(record['recording']), src / 'reference_pose.npy', item['episode'])
    if demo.hashes != record['files'] or record['case'] != item['case']:
        raise ValueError('Changed Stage 1 recording')
    report_file = folder / 'support.json'
    pose_file = folder / 'settled_pose.npy'
    if not report_file.exists():
        with TemporaryDirectory(dir=folder) as tmp:
            xml, model = make_scene(demo, get_hand(3, root), Path(tmp))
            pose, report = settling.register(
                settling.object_scene(xml, model), demo.pose, demo.vertices, config['settling']
            )
        if pose is not None:
            save_pose(pose_file, pose)
            report['pose_sha256'] = digest(pose_file)
        report['source_sha256'] = digest(src / 'source.json')
        checkpoint(report_file, report)
    support = read(report_file)
    if support['source_sha256'] != digest(src / 'source.json'):
        raise ValueError('Stage 1 input changed after registration')
    if support['initialized']:
        if digest(pose_file) != support['pose_sha256']:
            raise ValueError('Changed resting pose')
        demo = Demo.from_recording(demo.folder, pose_file, item['episode'])
    demo.support = support
    demo.support_sha256 = digest(report_file)
    return demo


def lift(root, demo, pair, chosen, folder, *, config):
    src = Path(config['lift_from']) / 'dots' / pair['case'] / folder.name
    old = read(src / 'result.json')
    verify(src, old)
    pair.update(
        stage='targets',
        candidates=old['candidates'],
        missing_roles=old['missing_roles'],
        stage1=old['selection'],
        initialized=demo.support['initialized'],
        support_sha256=demo.support_sha256,
        stage1_sha256=digest(src / 'result.json'),
    )
    if not old['selection']['placed'] or not pair['initialized']:
        pair['status'] = 'no_stage1_targets' if not old['selection']['placed'] else 'unsettled'
        return
    binding = get_hand(pair['fingers'], root)
    xml, model = make_scene(demo, binding, folder)
    original = read(src / 'selection.json')
    if (
        not settling.fingerprint(model)
        == original['physical_object_sha256']
        == demo.support['physical_object_sha256']
    ):
        raise ValueError('Changed physical object')
    placement = DotPlacement(xml, demo)
    with np.load(src / 'targets.npz', allow_pickle=False) as z:
        t = dict(z)
    if (
        str(t['selection_sha256']) != old['selection_sha256']
        or str(t['geometry_sha256']) != demo.hashes['geometry.npz']
        or str(t['model_sha256']) != binding.hand.entry['source']['model_sha256']
        or not np.array_equal(t['finger_names'], binding.finger_names)
        or not np.array_equal(t['human_fingers'], binding.hand.entry['human_fingers'])
    ):
        raise ValueError('Mismatched hand or targets')
    points, normals = t['point_object'], t['normal_object']
    samples = {'point': points, 'normal': normals, 'tri': t['triangle_id'], 'bary': t['barycentric']}
    checked = screen(samples, demo.vertices, demo.faces, placement)
    if not (checked['reason'] == 'ok').all() or not separate(points, checked['center'], placement.radius_m):
        pair.update(status='resting_collision', reasons=checked['reason'].tolist())
        return
    # The surface sites remain identical. Only probe reset offsets and gravity may change.
    t.update(alignment_m=checked['offset'], aligned_centers_object_m=checked['center'])
    report = {
        'status': 'placed',
        'tested': 1,
        'stage1_sha256': old['targets_sha256'],
        'support': placement.support.solve(points, normals),
    }
    evaluate_sites(
        root, demo, pair, chosen, folder, binding, model, placement, old['selection'], t, report, 'full'
    )
