"""Rank ordered, observed DOT sets without IK or stepping a physics simulator."""
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class Support:
    """Static contact in object coordinates, with optional soft-finger friction."""
    com: np.ndarray
    weight_up: np.ndarray
    length_m: float
    mu: float
    min_normal_n: float
    limit_n: float
    torsion_m: float = 0.

    def solve(self, points, normals, *, fixed_normal_n=None):
        """Minimize force and moment imbalance under an inscribed friction pyramid.

        Torque is divided by a fixed object radius. A small peak-load penalty
        breaks ties between balanced solutions. Results describe this model only.
        """
        count = len(points)
        inward = -normals
        basis = np.eye(3)[np.argmin(np.abs(inward), axis=1)]
        u = np.cross(inward, basis)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        v = np.cross(inward, u)
        angles = np.arange(8)[:, None] * (np.pi / 4.)
        rays = inward[:, None] + self.mu * (np.cos(angles)*u[:, None] + np.sin(angles)*v[:, None])
        if not np.isfinite(self.torsion_m) or self.torsion_m < 0.:
            raise ValueError('Invalid torsional friction coefficient')
        if self.torsion_m:
            # Inscribed directions of the coupled tangential/torsional friction ellipsoid.
            # Pure twist and equal mixed loads share the same normal-force budget.
            mid = inward[:, None] + (rays-inward[:, None])/np.sqrt(2.)
            rays = np.concatenate((rays, mid, mid, inward[:, None], inward[:, None]), axis=1)
            twist = self.torsion_m*np.repeat([0., 2**-.5, -2**-.5, 1., -1.], [8,8,8,1,1])
        else:
            twist = np.zeros(len(angles))
        moments = (np.cross((points-self.com)[:, None], rays)
                   + twist[None,:,None]*inward[:,None]) / self.length_m
        w = np.concatenate([rays, moments], axis=2).reshape(-1, 6).T
        weight = np.linalg.norm(self.weight_up)
        # Nonnegative ray coefficients sum to each DOT's normal load.
        loads = np.repeat(np.eye(count), len(twist), axis=1)
        cap = self.limit_n / np.sqrt(1. + self.mu**2)
        floor = self.min_normal_n
        if fixed_normal_n is not None:
            if not floor <= fixed_normal_n <= cap:
                raise ValueError('Fixed load outside the static force budget')
            floor = cap = fixed_normal_n
        # Last 13 variables are +/- residuals on six axes and the peak load.
        equality = np.column_stack([w, np.eye(6), -np.eye(6), np.zeros(6)])
        constraints = np.zeros((2*count, equality.shape[1]))
        constraints[:count, :w.shape[1]] = loads
        constraints[:count, -1] = -1.
        constraints[count:, :w.shape[1]] = -loads
        objective = np.r_[np.zeros(w.shape[1]), np.ones(12)/weight, 1.e-6/cap]
        res = linprog(objective, A_eq=equality, b_eq=np.r_[self.weight_up, np.zeros(3)],
                      A_ub=constraints, b_ub=np.r_[np.zeros(count), -np.full(count, floor)],
                      bounds=[(0., None)]*(len(objective)-1)+[(0., cap)], method='highs')
        if not res.success:
            raise RuntimeError(res.message)
        coefficients = res.x[:-13].reshape(count, -1)
        forces = (rays*coefficients[:,:,None]).sum(axis=1)
        torques = (coefficients @ twist)[:,None] * inward
        df = forces.sum(axis=0)-self.weight_up
        dt = (np.cross(points-self.com, forces) + torques).sum(axis=0)
        error = (np.linalg.norm(df, 1)+np.linalg.norm(dt, 1)/self.length_m)/weight
        return dict(balanced=bool(error <= 1.e-6), residual=float(error),
                    peak_normal_n=float(np.max((forces*inward).sum(axis=1))),
                    force_error_n=float(np.linalg.norm(df)), torque_error_nm=float(np.linalg.norm(dt)),
                    forces_object_n=forces.tolist(),
                    **(dict(torsion_m=self.torsion_m, moments_object_nm=torques.tolist()) if self.torsion_m else {}))


def screen(samples, vertices, faces, placement):
    """Check measured mesh witnesses, then the aligned sphere against hull and table."""
    points, normals = samples['point'], samples['normal']
    ids, bary = samples['tri'], samples['bary']
    if (points.shape != (len(ids), 3) or normals.shape != points.shape or bary.shape != points.shape
            or ids.dtype.kind not in 'iu' or np.any(ids < 0) or np.any(ids >= len(faces))
            or not np.isfinite(points).all() or not np.isfinite(bary).all()
            or not np.allclose(bary.sum(1), 1., rtol=0., atol=1.e-6) or np.any(bary < -1.e-6)
            or not np.allclose(np.einsum('ij,ijk->ik', bary, vertices[faces[ids]]),
                               points, atol=1.e-7, rtol=0.)):
        raise ValueError('DOT source and archived mesh triangle differ')
    usable = np.isclose(np.linalg.norm(normals, axis=1), 1., atol=1.e-5, rtol=0)
    centers = np.full(points.shape, np.nan)
    offsets = np.full(len(points), np.nan)
    reason = np.full(len(points), 'normal', dtype='U10')
    if usable.any():
        checked = placement.check(points[usable], normals[usable])
        centers[usable] = checked['centers_object_m']
        offsets[usable] = checked['offset_m']
        reason[usable] = np.where(checked['valid'], 'ok',
                                  np.where(np.isfinite(checked['table_gap_m']), 'table', 'hull'))
    return dict(samples, center=centers, offset=offsets, reason=reason)


def separate(points, centers, radius):
    """Batched clearance for distinct sites AND their aligned spherical probes."""
    i, j = np.triu_indices(points.shape[-2], 1)
    return ((np.linalg.norm(centers[..., i, :]-centers[..., j, :], axis=-1) >= 2*radius)
            & (np.linalg.norm(points[..., i, :]-points[..., j, :], axis=-1) >= 1.e-6)).all(axis=-1)


def _options(cloud, slot, radius, anchor, count):
    ix = np.flatnonzero((cloud['slot'] == slot) & (cloud['reason'] == 'ok'))
    if not len(ix):
        return ix, np.empty(0)
    p, n, q = (cloud[k][ix] for k in ('point', 'normal', 'quality'))
    frames = cloud['frame'][ix]
    if not np.isfinite(q).all() or np.any(q <= 0):
        raise ValueError('Expected positive finite sample confidence')
    # Normalize by frame, so a dense patch in one image cannot dominate the clip.
    _, inverse, freq = np.unique(frames, return_inverse=True, return_counts=True)
    w = q / freq[inverse]
    w /= w.sum()
    reference = anchor if anchor is not None else w @ p
    dist = np.linalg.norm(p-reference, axis=1)
    scale = max(2*radius, float(w @ dist))
    cost = np.log1p(dist/scale) - np.log(q/q.max()) + .25*(1.-n @ (w @ n))
    # Include the reference site whenever it survived the single-sphere checks.
    exact = [] if anchor is None else np.flatnonzero(dist < 1.e-9)
    chosen = [int(exact[0]) if len(exact) else int(np.argmin(cost))]
    nearest = np.full(len(p), np.inf)
    while len(chosen) < min(count, len(ix)):
        j = chosen[-1]
        separation = np.linalg.norm(p-p[j], axis=1)/scale + .25*(1.-n @ n[j])
        nearest = np.minimum(nearest, separation)
        nearest[chosen] = 0.
        new = int(np.argmax(nearest*np.exp(cost.min()-cost)))
        if nearest[new] < 1.e-6:
            break
        chosen.append(new)
    return ix[chosen], cost[chosen]


def shortlist(cloud, count, radius, support, *, anchors=None, options=6, budget=24):
    """Build one ordered shortlist before solving any LP or scoring with a model."""
    if not 2 <= count <= 5 or not 1 <= options <= 8 or budget < 1:
        raise ValueError('Expected 2–5 digits, 1–8 alternatives and a positive support budget')
    candidates = [_options(cloud, i, radius, None if anchors is None else anchors[i], options)
                  for i in range(count)]
    report = dict(options=[len(ix) for ix, _ in candidates], separated=0, tested=0)
    if min(report['options']) == 0:
        return None, None, dict(report, status='missing_site')
    sets = np.asarray(list(product(*(ix for ix, _ in candidates))))
    costs = np.asarray(list(product(*(cost for _, cost in candidates)))).mean(axis=1)
    points, normals = cloud['point'][sets], cloud['normal'][sets]
    keep = separate(points, cloud['center'][sets], radius)
    report['separated'] = int(keep.sum())
    if not keep.any():
        return None, None, dict(report, status='overlap')
    # Shortlist from two orders, one preserving the video prior and one favouring
    # cancellation of equal inward forces and their moments around the COM.
    moment = np.cross(points-support.com, normals)/support.length_m
    balance = np.linalg.norm(normals.mean(1), axis=1) + np.linalg.norm(moment.mean(1), axis=1)
    kept = np.flatnonzero(keep)
    prior = kept[np.argsort(costs[kept], kind='stable')]
    geometric = kept[np.argsort(balance[kept], kind='stable')]
    order = list(dict.fromkeys([*kept[:1], *np.column_stack((prior, geometric)).ravel()]))[:budget]
    return sets[order], costs[order], report


def choose(cloud, count, radius, support, *, anchors=None, options=6, budget=24):
    """Keep finger identities fixed. No points are interpolated, swapped or invented."""
    sets, costs, report = shortlist(cloud, count, radius, support, anchors=anchors,
                                    options=options, budget=budget)
    if sets is None:
        return None, report
    best = None
    for j, indices in enumerate(sets):
        result = support.solve(cloud['point'][indices], cloud['normal'][indices])
        key = (not result['balanced'], 0. if result['balanced'] else result['residual'],
               float(costs[j]), result['peak_normal_n'])
        if best is None or key < best[0]:
            best = key, j, result
    _, j, result = best
    report.update(tested=len(sets), status='placed', support=result, prior_cost=float(costs[j]))
    return sets[j], report
