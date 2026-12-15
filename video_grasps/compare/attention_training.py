"""Rebuild the B shortlist, train the native FK scorer and cross-fit a wrench predictor."""
import numpy as np
from scipy.stats import qmc

from ..files import digest, save_npz
from ..stage03_surface_targets.dot_sets import shortlist
from ..stage03_surface_targets.fingerprint_attention import SCHEMA, contact_tokens
from ..stage03_surface_targets.learned_dots import (fit_wrench, physics_tokens, predict_kinematics,
                                                    score_sets, train_kinematics)
from ..stage04_approach.surface_fit import pad_frames
from .ablation import load_paired
from .dot_selection import v2_pool
from .fit import SEED
from .full import checkpoint, read
from .inputs import HANDS
from .placement import DotPlacement
from .study import write_csv
from .torque import get_hand


def folds(objects, count, seed):
    names = sorted(set(objects))
    if not 2 <= count <= len(names):
        raise ValueError('Need at least one distinct object per fold')
    order = np.random.default_rng(seed).permutation(len(names))
    return {names[k]: int(i % count) for i, k in enumerate(order)}


def fingerprint_data(binding, seed, sizes=(192, 512, 64)):
    """Sample independent atlas, training and validation postures without HRDexDB input."""
    hand = binding.hand
    n = len(binding.finger_names)
    lo, hi = hand.control_bounds.T
    sampler = qmc.Halton(len(lo), scramble=True, seed=seed)
    samples, points, normals = [], [], []
    for i, u in enumerate(lo + (hi-lo)*sampler.random(40*sum(sizes))):
        if n > 2 and i % 3:
            center = np.zeros_like(lo) if i % 3 == 1 else np.asarray(SEED[n])
            u = .55*u + .45*np.clip(center, lo, hi)
        try:
            p, axes = pad_frames(binding, np.eye(4), u)
        except ValueError as exc:
            if 'cannot be allocated within native joint bounds' in str(exc):
                continue
            raise
        if (any(c.dist < -1.e-5 for c in hand.data.contact)
                or np.linalg.norm(p[1]-p[0]) < 1.e-6):
            continue
        samples.append(u)
        points.append(p)
        normals.append(-axes)
        if len(samples) == sum(sizes):
            break
    if len(samples) != sum(sizes):
        raise ValueError(f'Only {len(samples)} valid FK samples for {hand.name}')
    tokens = contact_tokens(np.asarray(points), np.asarray(normals))
    atlas, train, val = np.split(tokens, np.cumsum(sizes)[:2])
    return dict(schema=SCHEMA, hand=hand.name, model_sha256=hand.entry['source']['model_sha256'],
                finger_names=binding.finger_names, human_fingers=hand.entry['human_fingers'], finger_count=n,
                atlas_tokens=atlas, train_tokens=train, validation_tokens=val, atlas_controls=samples[:sizes[0]])


def atomic_npz(path, data):
    tmp = path.with_suffix('.tmp.npz')
    tmp.unlink(missing_ok=True)
    save_npz(tmp, data)
    tmp.replace(path)


def bank_path(root, case, n):
    return root/'bank'/case/f'{n}f.npz'


def make_bank(root, reference, baseline, item, hands, options, budget):
    """Save contacts and LP targets separately from any measured dynamic outcome."""
    folder = root/'bank'/item['case']
    folder.mkdir(parents=True, exist_ok=True)
    todo = [n for n in hands if not bank_path(root, item['case'], n).exists()]
    if not todo:
        return
    demo = load_paired(baseline, root/'bank', item, contact_source='haco')
    for n in todo:
        binding = get_hand(n, root)
        previous = reference/'B'/item['case']/f'{n}f'
        placement = DotPlacement(previous/'scene.xml', demo)
        cloud, anchors, prior = v2_pool(demo, binding, placement)
        ix, costs, _ = shortlist(cloud, n, placement.radius_m, placement.support,
                                 anchors=anchors, options=options, budget=budget)
        if ix is None:
            raise ValueError(f'Missing shortlist for previously placed B case {folder}/{n}f')
        points, normals = cloud['point'][ix], cloud['normal'][ix]
        original = read(previous/'selection.json')
        same = ((points == original['sites']['point_object']).all(axis=(1,2))
                & (normals == original['sites']['normal_object']).all(axis=(1,2)))
        if (not same.any()
                or original['tested'] != len(ix) or original['baseline']['status'] != prior['status']
                or (anchors is not None and not np.array_equal(anchors, points[0]))):
            raise ValueError(f'Candidate pool changed for {folder}/{n}f')
        saved = baseline/item['case']/f'{n}f/targets.npz'
        if saved.is_file():
            with np.load(saved, allow_pickle=False) as a:
                if (anchors is None or not np.array_equal(a['point_object'], points[0])
                        or not np.array_equal(a['normal_object'], normals[0])):
                    raise ValueError(f'V2 winner changed for {folder}/{n}f')
        # Reconstruct LP labels for every option. The ranker sees no label at inference.
        residual = [placement.support.solve(p, a)['residual'] for p, a in zip(points, normals)]
        atomic_npz(bank_path(root, item['case'], n), dict(
            points=points, normals=normals, frame=cloud['frame'][ix], hull=cloud['hull'][ix],
            prior=costs, residual=residual, physical=physics_tokens(points, normals, placement.support),
            model_sha256=binding.hand.entry['source']['model_sha256'], finger_names=binding.finger_names,
            geometry_sha256=demo.hashes['geometry.npz'], pose_sha256=demo.hashes[demo.pose_path.name]))


def save_weights(torch, path, payload):
    tmp = path.with_suffix('.tmp.pt')
    torch.save(payload, tmp)
    tmp.replace(path)


def train_and_rank(root, config, keys):
    import torch

    torch.set_num_threads(1)
    seed, weight = config['seed'], config['weight']
    models = root/'models'
    models.mkdir(exist_ok=True)
    finished = models/'ranked.json'
    if finished.exists():
        manifest = read(finished)
        if (manifest['config'] != digest(root/'config.json')
                or any(digest(root/name) != sha for name, sha in manifest['files'].items())):
            raise ValueError('Cached predictions or their inputs changed')
        return
    fingerprints = {}
    identities = {}
    for n in HANDS:
        path = models/f'fingerprints_{n}.npz'
        binding = get_hand(n, root)
        if not path.exists():
            atomic_npz(path, fingerprint_data(binding, seed+n))
        with np.load(path, allow_pickle=False) as fp:
            data = fingerprints[n] = dict(fp)
        identities[n] = binding.hand.entry['source']['model_sha256']
        if str(data['model_sha256']) != identities[n] or not np.array_equal(data['finger_names'], binding.finger_names):
            raise ValueError('Stale native fingerprint data')
    records = []
    files = {}
    for case, n in keys:
        path = bank_path(root, case, n)
        files[str(path.relative_to(root))] = digest(path)
        with np.load(path, allow_pickle=False) as a:
            if (str(a['model_sha256']) != identities[n] or
                    not np.array_equal(a['finger_names'], fingerprints[n]['finger_names'])):
                raise ValueError('FK model and candidates differ')
            records.append(dict(case=case, n=n, fold=config['object_folds'][case.split('/')[0]],
                                **{key: a[key] for key in ('points','normals','physical','residual','prior')}))
    print('Training shared native FK attention', flush=True)
    net, quality = train_kinematics(torch, fingerprints, config['fk_epochs'], seed)
    save_weights(torch, models/'kinematic.pt', dict(schema=SCHEMA, models=identities, weights=net.state_dict()))
    checkpoint(models/'kinematic.json', quality)
    predict_kinematics(torch, records, fingerprints, net)
    metrics = []
    for fold in sorted(set(config['object_folds'].values())):
        train = [r for r in records if r['fold'] != fold]
        test = [r for r in records if r['fold'] == fold]
        if not test:
            continue
        objects = sorted({r['case'].split('/')[0] for r in train})
        held = sorted({r['case'].split('/')[0] for r in test})
        if set(held).intersection(objects):
            raise ValueError('An evaluation object entered training')
        model = fit_wrench(torch, train, config['physics_epochs'], seed+fold+1)
        save_weights(torch, models/f'wrench_{fold}.pt', dict(weights=model.state_dict(),
                     schema='wrench_log1p_v1', train_objects=objects, held_out_objects=held))
        errors = []
        for r in test:
            with torch.inference_mode():
                estimate = model(torch.from_numpy(r['physical'])).numpy()
            scores = score_sets(r['kinematic'], estimate, r['prior'], weight)
            path = root/'scores'/r['case']/f"{r['n']}f.npz"
            atomic_npz(path, dict(kinematic=r['kinematic'], atlas_index=r['atlas_index'],
                                  predicted_log1p=estimate, fold=fold, **scores))
            files[str(path.relative_to(root))] = digest(path)
            errors.extend(abs(estimate-np.log1p(r['residual'])))
        metrics.append(dict(fold=fold, train_objects=len(objects), test_objects=len(held),
                            train_sets=sum(len(r['prior']) for r in train), test_sets=len(errors),
                            log1p_mae=float(np.mean(errors))))
        print('Wrench validation', metrics[-1], flush=True)
    write_csv(root/'validation.csv', metrics)
    for path in [*models.glob('*.pt'), *models.glob('*.npz')]:
        files[str(path.relative_to(root))] = digest(path)
    checkpoint(finished, dict(config=digest(root/'config.json'), files=files))
