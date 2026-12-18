"""Score the same contact candidates under several object-frame mass centers."""

import numpy as np

from experiments.approach_dots.physics import batch_lift_scores

# Cap the expanded QP matrices independently of candidate and scenario counts.
_BATCH_QPS = 8192


def scenarios(support, vertices, fraction):
    """Nominal COM, then distinct shifts toward the two extremes of each mesh axis.

    The fraction is a sensitivity parameter along each center-to-extreme vector.
    The mesh and the simulation inertia stay fixed. Coordinates are in metres.
    """
    com = np.asarray(support.com, dtype=np.float64)
    mesh = np.asarray(vertices, dtype=np.float64)
    if com.shape != (3,) or not np.isfinite(com).all() or not 0 <= fraction <= 1:
        raise ValueError("Expected a finite center and a fraction in [0, 1]")
    if mesh.ndim != 2 or mesh.shape[1] != 3 or not len(mesh) or not np.isfinite(mesh).all():
        raise ValueError("Expected finite object vertices of shape (V, 3)")
    centers = [com]
    if fraction:
        for axis in mesh.T:
            lo, hi = axis.min(), axis.max()
            if lo == hi:
                continue
            for bound in (lo, hi):
                # Repeated faces or reordered vertices should give the same targets.
                extreme = np.unique(mesh[axis == bound], axis=0).mean(axis=0)
                candidate = com + fraction * (extreme - com)
                if not any(np.linalg.norm(candidate - c) <= 1e-12 for c in centers):
                    centers.append(candidate)
    return np.stack(centers)


def scores(support, points, normals, centers, *, rotation, gravity, device):
    """Return (sets, scenarios) lift costs with independently optimized forces.

    This measures contact capacity. No hypothetical forces or centers are sent
    to the controller. All scores use the same normalization by object radius.
    """
    p, n, c = (np.asarray(x, dtype=np.float64) for x in (points, normals, centers))
    if p.ndim != 3 or p.shape != n.shape or p.shape[2] != 3 or not 2 <= p.shape[1] <= 5:
        raise ValueError("Expected (sets, 2..5 fingers, 3) points and normals")
    if c.ndim != 2 or c.shape[1] != 3 or not len(c) or not np.isfinite(c).all():
        raise ValueError("Expected at least one finite center of shape (3,)")
    shifts = np.asarray(support.com, dtype=np.float64) - c
    result = np.empty(len(p) * len(c), dtype=np.float64)
    for start in range(0, len(result), _BATCH_QPS):
        end = min(start + _BATCH_QPS, len(result))
        row, scenario = np.divmod(np.arange(start, end), len(c))
        # The batched solver subtracts the nominal COM. This yields exactly
        # the lever arms p - c for each scenario before world-frame rotation.
        result[start:end] = batch_lift_scores(
            support,
            p[row] + shifts[scenario, None, :],
            n[row],
            rotation=rotation,
            gravity=gravity,
            device=device,
        )
    return result.reshape(len(p), len(c))
