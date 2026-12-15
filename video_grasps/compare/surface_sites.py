"""HACO D with material sites on the original mesh and normals from the collision hull."""
from collections import Counter

import numpy as np

from ..stage03_surface_targets.dot_sets import screen, shortlist
from . import recovery
from .dot_selection import v2_pool
from .inputs import MissingSite


def face_samples(vertices, faces, planes, count):
    """Stratify by triangle area. An interior hull facet over a void is not a mesh site."""
    triangles = vertices[faces]
    a, b, c = triangles.transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b-a, c-a), axis=1)
    usable = np.flatnonzero(area > 0.)
    if not len(usable) or count < 1:
        raise ValueError('Expected a nonempty mesh surface and a positive sample count')
    cumulative = np.cumsum(area[usable], dtype=float)
    indices = (np.arange(count) + .5) * (cumulative[-1]/count)
    tri = usable[np.searchsorted(cumulative, indices)]
    # A fixed sequence ensures identical samples across hands, workers and resumes.
    u, v = np.random.default_rng(0).random((2, count))
    s = np.sqrt(u)
    bary = np.column_stack((1.-s, s*(1.-v), s*v))
    points = np.einsum('ij,ijk->ik', bary, triangles[tri])
    return dict(point=points, normal=plane_normals(points, planes), tri=tri, bary=bary)


def plane_normals(points, planes):
    # For a point inside a convex polytope the closest supporting plane has
    # the largest signed distance. This also handles reversed mesh windings.
    normals = np.empty_like(points)
    chunk = max(1, 1_000_000 // len(planes))
    for start in range(0, len(points), chunk):
        sl = slice(start, start+chunk)
        signed = points[sl] @ planes[:, :3].T + planes[:, 3]
        normals[sl] = planes[signed.argmax(axis=1), :3]
    return normals


def checked_sites(demo, placement, count, *, normals_for=None):
    """Keep hull vertices as well. Actual sphere clearance replaces the 15 mm cutoff."""
    faces = face_samples(demo.vertices, demo.faces, demo.hull_planes, count)
    tri, bary = demo.hull_witnesses(np.arange(len(demo.hull_ids)))
    vertices = dict(point=demo.vertices[demo.hull_ids], normal=demo.normals, tri=tri, bary=bary)
    samples = {k: np.concatenate((v, faces[k])) for k, v in vertices.items()}
    if normals_for is not None:
        samples['normal'] = normals_for(samples['point'])
    samples['is_face'] = np.arange(len(samples['point'])) >= len(tri)
    return screen(samples, demo.vertices, demo.faces, placement)


def digit_pool(demo, sites, roles, weights, radius):
    valid = np.flatnonzero(sites['reason'] == 'ok')
    if not len(valid):
        raise MissingSite('No sphere clears the object and table')
    quality, frames = [], []
    for role in roles:
        cost, frame = demo.site_costs(role, sites['point'][valid], sites['normal'][valid], weights)
        quality.append(1. / (1. + (cost-cost.min())/(2*radius)))
        frames.append(frame)
    indices = np.tile(valid, len(roles))
    pool = {k: v[indices] for k, v in sites.items()}
    pool.update(slot=np.repeat(np.arange(len(roles)), len(valid)),
                quality=np.concatenate(quality), frame=np.concatenate(frames))
    return pool


def select(demo, binding, placement, sites, config, pair, *, material_prior=None):
    """Rank a single surface shortlist using the frozen D model, before any lift."""
    weights = demo.variant_weights
    if material_prior is None:
        _, anchors, prior = v2_pool(demo, binding, placement, weights=weights)
    else:
        anchors, prior = material_prior, dict(status='material_prior')
    face = sites['is_face']
    stats = dict(face_samples=int(face.sum()), hull_vertices=int((~face).sum()),
                 valid_faces=int(np.sum(face & (sites['reason'] == 'ok'))),
                 screening=dict(Counter(sites['reason'].tolist())))
    roles = binding.hand.entry['human_fingers']
    try:
        pool = digit_pool(demo, sites, roles, weights, placement.radius_m)
    except MissingSite as exc:
        return prior, None, dict(stats, status='missing_site', reason=str(exc), tested=0)
    ix, costs, report = shortlist(pool, len(roles), placement.radius_m, placement.support,
                                  anchors=anchors, options=config['options'], budget=config['budget'])
    if ix is None:
        if material_prior is not None:
            # The legacy fallback assumes one convex body and would restore its normals.
            return prior, None, dict(report, **stats)
        # A different shortlist can crowd out a valid vertex set. Fall back only
        # on geometric failure, without consulting any balance or lift outcomes.
        _, targets, original = recovery.select(demo, binding, placement, weights, config, pair)
        if targets is not None:
            return prior, targets, dict(original, **stats, vertex_fallback=report['status'], face_dots=0)
        return prior, None, dict(report, **stats)
    points, normals = pool['point'][ix], pool['normal'][ix]
    report.update(recovery.rank(config, binding, pair, points, normals, costs, placement.support))
    pick = ix[report['winner']]
    targets = demo.mesh_targets(binding, pool['point'][pick], pool['normal'][pick],
                                pool['tri'][pick], pool['bary'][pick], pool['frame'][pick])
    targets.update(aligned_centers_object_m=pool['center'][pick], alignment_m=pool['offset'][pick],
                   source_quality=pool['quality'][pick], contact_source=pair['evidence']['contact_source'],
                   face_sample=pool['is_face'][pick])
    report.update(**stats, status='placed', tested=len(ix), face_dots=int(targets['face_sample'].sum()),
                  support=placement.support.solve(targets['point_object'], targets['normal_object']))
    return prior, targets, report
