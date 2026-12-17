"""Match material surface sites to wrist-local, direction-aware FK samples."""

from itertools import product

import numpy as np
from scipy.spatial import cKDTree

from experiments.dot_reachability.solver import TARGET
from experiments.reachable_dots.prior import CHORD

OPTIONS = 8
DIVERSITY = 0.15
TOL = 1e-12


def _hits(bank, digit, index, surface, local_axes, video):
    """Enumerate *all* position hits, since the closest sample can face away."""
    pairs = surface.sparse_distance_matrix(index, TARGET + TOL, output_type="ndarray")
    site, row = pairs["i"], pairs["j"]
    delta = local_axes[site] - bank.axes[row, digit]
    squared = np.einsum("ij,ij->i", delta, delta)
    valid = squared <= CHORD**2 + TOL
    site, row = site[valid], row[valid]
    error = (pairs["v"][valid] / TARGET) ** 2 + squared[valid] / CHORD**2
    return site, row, video[site] + 0.5 * np.sqrt(0.5 * error)


def _best(key, val, score, size):
    """Best value per integer key, preferring the smaller ID on ties."""
    best = np.full(size, np.inf)
    np.minimum.at(best, key, score)
    match = score == best[key]
    chosen = np.full(size, np.iinfo(int).max, dtype=int)
    np.minimum.at(chosen, key[match], val[match])
    return chosen, best


def _choices(hits, nsites, nrows):
    if len(hits) == 1:
        site, row, score = hits[0]
        # An independent digit can use its best qualifying FK row at each site.
        rows, costs = _best(site, row, score, nsites)
        ids = np.flatnonzero(np.isfinite(costs))
        return ids[:, None], rows[ids], costs[ids]

    # For coupled jaws keep two sites per digit per row before crossing them.
    # Independent per-site minima here would discard compatible shared commands.
    grouped = []
    for site, row, score in hits:
        first, cost = _best(row, site, score, nrows)
        other = first[row] != site
        second = _best(row[other], site[other], score[other], nrows)
        grouped.append(((first, cost), second))
    candidates = []
    for choices in product(*grouped):
        sites, costs = zip(*choices)
        average = np.mean(costs, axis=0)
        valid = np.isfinite(average)
        for i, a in enumerate(sites):
            for b in sites[:i]:
                valid &= a != b
        rows = np.flatnonzero(valid)
        candidates.append((np.column_stack(sites)[rows], rows, average[rows]))
    return tuple(np.concatenate(items) for items in zip(*candidates))


def _diverse(points, ids, rows, costs):
    """Keep separated alternatives while reporting unpenalized group costs."""
    chosen = []
    penalty = np.zeros(len(costs))
    coords = points[ids]
    for _ in range(min(len(costs), OPTIONS)):
        i = np.argmin(costs + penalty)
        if not np.isfinite(costs[i]):
            break
        chosen.append((float(costs[i]), tuple(map(int, ids[i])), int(rows[i])))
        # Suppress duplicate site tuples, including those of other FK rows.
        delta = coords - coords[i]
        spread = np.sqrt(np.einsum("ijk,ijk->ij", delta, delta).max(axis=1))
        penalty = np.maximum(penalty, DIVERSITY * (1.0 - spread / TARGET))
        costs[spread < 1e-9] = np.inf
    return sorted(chosen)


def match(workspace, rotations, translations, points, normals, costs):
    """Yield (wrist index, group options) for wrists supporting every motor group.

    Each option is (mean cost, ordered site IDs, one FK row). Surface coordinates
    and wrist poses are in the same object frame. Every matched pad simultaneously
    satisfies TARGET and CHORD. Full set overlap, hand collision and IK are checked
    separately by the caller.
    """
    bank = workspace.bank
    indices = [cKDTree(bank.points[:, digit]) for digit in range(workspace.n)]
    for w, (rotation, shift) in enumerate(zip(rotations, translations, strict=True)):
        local = (points - shift) @ rotation
        desired = -normals @ rotation
        surface = cKDTree(local)
        options = []
        for group in bank.groups:
            hits = [_hits(bank, d, indices[d], surface, desired, costs[d]) for d in group]
            if any(not len(hit[0]) for hit in hits):
                break
            choices = _diverse(points, *_choices(hits, len(points), len(bank.points)))
            if not choices:
                break
            options.append(choices)
        else:
            yield w, options
