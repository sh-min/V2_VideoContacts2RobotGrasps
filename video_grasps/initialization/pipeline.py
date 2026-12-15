"""One registration and one set of contact observations per recording and collider."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..compare import decomposition, experiments, surface_sites
from ..compare.fit import make_scene
from ..compare.full import checkpoint, episode, read
from ..compare.physics import evaluate_sites
from ..compare.placement import DotPlacement
from ..compare.torque import get_hand
from ..files import digest
from ..stage03_surface_targets.dot_sets import screen
from ..stage06_robot_hand.measurements import _pose
from . import settling
from .candidates import MaterialDemo


def scene(demo, binding, folder):
    xml, model = make_scene(demo, binding, folder)
    if demo.parts is not None:
        model = decomposition.compound_scene(xml, model, demo.parts)
    return xml, model


def store_candidates(path, demo):
    arrays = demo.archive()
    if path.is_file():
        with np.load(path, allow_pickle=False) as earlier:
            if set(earlier.files) != set(arrays) or any(
                not np.array_equal(earlier[k], v) for k, v in arrays.items()
            ):
                raise ValueError('Contact candidates changed during resume')
    else:
        tmp = path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)
    return digest(path)


def prepare(baseline, root, item, *, config):
    case = item['case']
    source = config['sources'][case]
    folder = root / case
    collider = config['methods'][root.name]['collider']
    demo = MaterialDemo(source, config['samples'], collider)
    candidate_hash = store_candidates(folder / 'candidates.npz', demo)
    # Save stage A before geometry decomposition, support tests, or position fitting.
    info = dict(
        item,
        **demo.variant_info,
        recording=str(demo.folder),
        files=dict(demo.hashes),
        role_available=demo.available.tolist(),
        candidates_sha256=candidate_hash,
        surface_samples=len(demo.samples['point']),
        collider=collider,
    )
    checkpoint(folder / 'candidates.json', info)
    initial_file = Path(source['initial'])
    if digest(initial_file) != source['initial_sha256']:
        raise ValueError('Initial object pose changed')
    initial = _pose(np.load(initial_file, allow_pickle=False))
    demo.parts = None
    if collider == 'coacd':
        demo.parts, archive = decomposition.decompose(
            demo.vertices, demo.faces, root / 'parts', config['coacd_options']
        )
        info.update(parts_sha256=digest(archive), parts=len(demo.parts))
    support = folder / 'support.json'
    path = folder / 'settled_pose.npy'
    inputs = {
        'initial_sha256': source['initial_sha256'],
        'candidates_sha256': candidate_hash,
        'parts_sha256': info.get('parts_sha256'),
        'case': case,
        'collider': collider,
    }
    if support.exists():
        report = read(support)
        if report['inputs'] != inputs:
            raise ValueError('Inconsistent support checkpoint')
    else:
        # Use a common object model and remove the hand from the settling scene.
        with TemporaryDirectory(dir=folder) as tmp:
            xml, model = scene(demo, get_hand(3, root), Path(tmp))
            isolated = settling.object_scene(xml, model)
            pose, report = settling.register(isolated, initial, demo.vertices, config['settling'])
        report.update(inputs=inputs, pose_sha256=None)
        if pose is not None:
            tmp = path.with_suffix('.tmp.npy')
            np.save(tmp, pose, allow_pickle=False)
            tmp.replace(path)
            report['pose_sha256'] = digest(path)
        checkpoint(support, report)
    demo.support = report
    demo.support_hash = digest(support)
    demo.checked = None
    if report['initialized']:
        if digest(path) != report['pose_sha256']:
            raise ValueError('Settled pose does not match registration')
        demo.register(_pose(np.load(path, allow_pickle=False)), path)
        info.update(pose=str(path.resolve()), files=dict(demo.hashes))
    checkpoint(folder / 'source.json', dict(info, support_sha256=demo.support_hash))
    return demo


def select(demo, binding, placement, config, pair):
    if demo.checked is None:
        raw = demo.samples.copy()
        if demo.parts is not None:
            raw['normal'] = decomposition.part_normals(demo.parts, raw['point'])
        demo.checked = screen(raw, demo.vertices, demo.faces, placement)
    prior = None
    anchor = 'hull'
    if demo.parts is not None:
        # Keep the original CoACD prior where D_surface had sites. Previously
        # blocked recordings have no stored selection, so use the video alone.
        case = pair['case']
        n = pair['fingers']
        name = f'{n}f'
        expected = config['sources'][case]['anchors'].get(name)
        if expected:
            path = Path(config['baseline']) / case / name / 'selection.json'
            if digest(path) != expected:
                raise ValueError('D_surface contact prior changed')
            sites = read(path)['sites']
            if sites['finger_names'] != list(binding.finger_names) or sites['human_fingers'] != list(
                binding.hand.entry['human_fingers']
            ):
                raise ValueError('Unmatched D_surface prior')
            prior = np.asarray(sites['point_object'])
            anchor = 'D_surface'
        else:
            prior = demo.prior(binding.hand.entry['human_fingers'])
            anchor = 'video'
    before, targets, report = surface_sites.select(
        demo, binding, placement, demo.checked, config, pair, material_prior=prior
    )
    report.update(
        anchor=anchor,
        support_sha256=demo.support_hash,
        candidates_sha256=demo.support['inputs']['candidates_sha256'],
    )
    return before, targets, report


def run_hand(root, demo, pair, chosen, folder, *, config):
    binding = get_hand(pair['fingers'], root)
    roles = binding.hand.entry['human_fingers']
    missing = [int(role) for role in roles if not demo.available[role]]
    support = demo.support
    winner = support['selected']
    initialized = support['initialized']
    trial = support['attempts'][winner] if initialized else {}
    pair.update(
        stage='targets',
        evidence=demo.variant_info,
        generated=not missing,
        missing_roles=missing,
        initialized=initialized,
        height_only_ok=support['height_only_ok'],
        pose_kind=trial.get('kind', 'unsettled'),
        support_sha256=demo.support_hash,
        pose_change_deg=trial.get('rotation_deg'),
        bottom_m=trial.get('bottom_m'),
        material_bottom_m=trial.get('material_bottom_m'),
        attempts=len(support['attempts']),
    )
    if missing or not initialized:
        reason = 'missing_evidence' if missing else 'unsettled'
        pair.update(status=reason, selection={'placement': reason, 'placed': False, 'tested': 0})
        return
    xml, model = scene(demo, binding, folder)
    if settling.fingerprint(model) != support['physical_object_sha256']:
        raise ValueError('Hand scene does not use the registered object')
    placement = DotPlacement(xml, demo, check_surface_gap=demo.parts is not None)
    before, targets, report = select(demo, binding, placement, config, pair)
    evaluate_sites(
        root, demo, pair, chosen, folder, binding, model, placement, before, targets, report, config['mode']
    )


def run_group(root, config, label, item, hands):
    dest = root / label
    for n in hands:
        file = dest / item['case'] / f'{n}f/result.json'
        if file.is_file() and experiments.needs_retry(read(file)):
            file.rename(file.with_name('failed_result.json'))
    pairs = episode(
        Path(config['baseline']),
        dest,
        item,
        {'shared': config['shared_alpha']},
        hands=hands,
        load_demo=partial(prepare, config=config),
        run_hand=partial(run_hand, config=config),
    )
    support = dest / item['case'] / 'support.json'
    if any(experiments.needs_retry(p) for p in pairs):
        problem = next(p for p in pairs if experiments.needs_retry(p))
        raise RuntimeError(f'{label} {item["case"]} {problem["fingers"]}f: {problem["error"]}')
    checksum = digest(support)
    if any(p['support_sha256'] != checksum for p in pairs):
        raise ValueError('Mixed registration checkpoints')
    report = read(support)
    if digest(support.with_name('candidates.npz')) != report['inputs']['candidates_sha256'] or (
        report['initialized'] and digest(support.with_name('settled_pose.npy')) != report['pose_sha256']
    ):
        raise ValueError('Registration artifacts changed')
    return pairs
