"""Local, pre-lift optimization of the measured D_surface material sites."""
import numpy as np

from ..stage03_surface_targets.dot_sets import screen, separate
from .decomposition import closest
from .surface_sites import plane_normals


def frozen_sites(demo, binding, selection, placement):
    """Read even pre-IK failures, which have selection.json but no targets.npz."""
    sites = selection['sites']
    frames = np.asarray(sites['source_frame_ids_per_finger'])
    if (sites['finger_names'] != list(binding.finger_names)
            or sites['human_fingers'] != list(binding.hand.entry['human_fingers'])
            or not np.isin(frames, demo.frame_ids).all()
            or selection['method'] != 'D_surface' or selection['status'] != 'placed'):
        raise ValueError('Unmatched D_surface hand or recording')
    samples = dict(point=np.asarray(sites['point_object']), normal=np.asarray(sites['normal_object']),
                   tri=np.asarray(sites['triangle_id']), bary=np.asarray(sites['barycentric']), frame=frames)
    checked = screen(samples, demo.vertices, demo.faces, placement)
    if (not np.all(checked['reason'] == 'ok')
            or not separate(samples['point'], checked['center'], placement.radius_m)
            or not np.allclose(checked['offset'], sites['alignment_m'], atol=1.e-8, rtol=0.)):
        raise ValueError('Frozen contact set no longer clears the original scene')
    return checked


def targets(demo, binding, sites):
    out = demo.mesh_targets(binding, sites['point'], sites['normal'], sites['tri'], sites['bary'], sites['frame'])
    out.update(aligned_centers_object_m=sites['center'], alignment_m=sites['offset'], contact_source='soft_fusion')
    return out


def neighborhood(demo, original, placement, radius):
    """Two tangent rings per site, projected onto the actual triangle mesh."""
    p, n = original['point'], original['normal']
    u = np.cross(n, np.eye(3)[np.argmin(abs(n), axis=1)])
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(n, u)
    theta = np.arange(8)[None,:,None] * np.pi/4.
    unit = u[:,None]*np.cos(theta) + v[:,None]*np.sin(theta)
    query = p[:,None] + radius*np.concatenate((.5*unit, unit), axis=1)
    points, tri, bary, _ = closest(query.reshape(-1, 3), demo.vertices, demo.faces)
    normals = plane_normals(points, demo.hull_planes)
    samples = screen(dict(point=points, normal=normals, tri=tri, bary=bary),
                     demo.vertices, demo.faces, placement)
    slots = np.repeat(np.arange(len(p)), query.shape[1])
    dist = np.linalg.norm(points-p[slots], axis=1)
    valid = ((samples['reason'] == 'ok') & (dist > 1.e-6) & (dist <= radius+1.e-9)
             & ((normals*n[slots]).sum(1) > .25))
    # Keep the original candidate reachable on subsequent coordinate passes.
    pool = {k: np.concatenate([original[k], samples[k][valid]]) for k in samples}
    return pool, np.r_[np.arange(len(p)), slots[valid]]


def optimize(demo, binding, original, placement, radius, passes):
    """Minimize equilibrium error, then peak load, while penalizing displacement."""
    pool, slots = neighborhood(demo, original, placement, radius)
    support = placement.support
    choice = np.arange(len(original['point']))
    cache = {}

    def objective(ids):
        key = tuple(ids)
        if key not in cache:
            p = pool['point'][ids]
            result = support.solve(p, pool['normal'][ids])
            movement = np.linalg.norm(p-original['point'], axis=1).mean()/radius
            # Prefer a balanced solution, including when the initial pose already balances.
            cost = (result['peak_normal_n']/support.limit_n if result['balanced'] else result['residual'])
            cache[key] = ((not result['balanced'], float(cost + .01*movement)), result)
        return cache[key]

    initial, before = objective(choice)
    best = initial
    for _ in range(passes):
        last = choice.copy()
        for role in range(len(choice)):
            for idx in np.flatnonzero(slots == role):
                proposal = choice.copy()
                proposal[role] = idx
                if not separate(pool['point'][proposal], pool['center'][proposal], placement.radius_m):
                    continue
                cost, _ = objective(proposal)
                if cost < best:
                    best, choice = cost, proposal
        if np.array_equal(last, choice):
            break
    sites = {k: v[choice] for k, v in pool.items()}
    frames = original['frame'].copy()
    for i, role in enumerate(binding.hand.entry['human_fingers']):
        if choice[i] != i:
            _, ids = demo.site_costs(role, sites['point'][i:i+1], sites['normal'][i:i+1], demo.variant_weights)
            frames[i] = ids[0]
    sites['frame'] = frames
    delta = np.linalg.norm(sites['point']-original['point'], axis=1)*1000.
    report = dict(status='placed', support=objective(choice)[1], tested=len(cache),
                  displacement_mm=delta.tolist(), initial_support=before, radius_m_search=radius,
                  initial_cost=initial[1], optimized_cost=best[1])
    return targets(demo, binding, sites), report
