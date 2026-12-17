"""Build a single closed-hand seed by fitting ordered digit workspaces to the DOTs."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree

from experiments.dot_reachability.models import CALIBRATION
from experiments.dot_reachability.solver import TARGET, collision_depths
from experiments.reachable_dots.prior import CHORD, _basis
from video_grasps.compare.torque import get_hand

from .bank import build_bank

# These hypotheses use only cached FK and rigid transforms. Only one seed
# per DOT set is sent to the primary IK start, at both evaluation budgets.
NEAR_WRISTS = 64
SPREAD_WRISTS = 64
REFINEMENTS = 8
SCREEN_COUNT = 64


def _features(points, axes):
    """Equal unit error at the position tolerance and the normal-angle tolerance."""
    return np.concatenate((points / TARGET, axes / CHORD), axis=-1)


def _align(local, axes, target, desired):
    """Fit one proper wrist transform to all assigned pads, without scaling."""
    center = local.mean(axis=1)
    offset = target.mean(axis=0)
    points = (local - center[:, None]) / TARGET
    goals = (target - offset) / TARGET
    covariance = points.swapaxes(1, 2) @ goals + axes.swapaxes(1, 2) @ desired / CHORD**2
    u, _, vt = np.linalg.svd(covariance)
    u[:, :, -1] *= np.sign(np.linalg.det(u @ vt))[:, None]
    # Row-vector convention here. The saved wrist uses column vectors.
    right = u @ vt
    shift = offset - np.einsum("ni,nij->nj", center, right)
    error = _features(local @ right + shift[:, None] - target, axes @ right - desired)
    return right, shift, np.square(error).sum(axis=2)


@dataclass
class Seeds:
    rows: np.ndarray
    controls: np.ndarray
    rotations: np.ndarray
    translations: np.ndarray
    costs: np.ndarray


class Workspace:
    """One position-and-direction index per set of mechanically coupled fingers."""

    def __init__(self, bank):
        self.bank = bank
        self.n = bank.points.shape[1]
        self.group_ids = np.empty(self.n, dtype=int)
        self.trees = []
        for group, digits in enumerate(bank.groups):
            self.group_ids[list(digits)] = group
            features = _features(bank.points[:, digits], bank.axes[:, digits])
            self.trees.append(cKDTree(features.reshape(len(features), -1)))

    def _local(self, rows):
        """Recombine motor groups, keeping every linked digit on the same row."""
        index = rows[:, self.group_ids], np.arange(self.n)
        return self.bank.points[index], self.bank.axes[index]

    def _match(self, target, desired, right, shift):
        # Invert one world transform per hypothesis for the entire hand.
        inverse = right.swapaxes(1, 2)
        features = _features((target - shift[:, None]) @ inverse, desired @ inverse)
        indices = []
        for digits, tree in zip(self.bank.groups, self.trees, strict=True):
            query = features[:, digits].reshape(len(shift), -1)
            indices.append(tree.query(query)[1])
        return np.unique(np.column_stack(indices), axis=0)

    def candidates(self, target, outward):
        """Alternate nearest digit queries and shared rigid alignment in world space."""
        target, desired = np.asarray(target, float), -np.asarray(outward, float)
        if (
            target.shape != (self.n, 3)
            or desired.shape != target.shape
            or not np.isfinite(target).all()
            or not np.allclose(np.linalg.norm(desired, axis=1), 1, atol=1e-6, rtol=0)
        ):
            raise ValueError("Expected one finite DOT and unit surface normal per finger")
        bank = self.bank
        right, shift, costs = _align(bank.points, bank.axes, target, desired)
        order = np.argsort(costs.sum(axis=1), kind="stable")
        # Include diverse starting frames so the joint rows used to initialize
        # the search do not restrict the combinations that can be recovered.
        spread = order[:: max(1, len(order) // SPREAD_WRISTS)][:SPREAD_WRISTS]
        ids = np.unique(np.r_[order[:NEAR_WRISTS], spread])
        rows = np.repeat(ids[:, None], len(bank.groups), axis=1)
        seen = [rows]
        right, shift = right[ids], shift[ids]
        if len(bank.groups) > 1:
            # All whole-row fits can be fixed points of nearest-neighbour
            # assignment. Add a wrist hypothesis independent of how rows
            # happen to pair the digits. Its average frame is only a query,
            # never a motor command or an admissible final pose.
            mean_right, mean_shift, _ = _align(
                bank.points.mean(0, keepdims=True), bank.axes.mean(0, keepdims=True), target, desired
            )
            right, shift = np.vstack([right, mean_right]), np.vstack([shift, mean_shift])
            for _ in range(REFINEMENTS):
                matched = self._match(target, desired, right, shift)
                if np.array_equal(matched, rows):
                    break
                rows = matched
                seen.append(rows)
                right, shift, _ = _align(*self._local(rows), target, desired)

        rows = np.unique(np.concatenate(seen), axis=0)
        local, axes = self._local(rows)
        right, shift, costs = _align(local, axes, target, desired)
        # With opposing jaws the roll around the contact line can be
        # unobservable. Include the palm-above-object roll for these same rows.
        if self.n == 2:
            axis = target[1] - target[0]
            if np.linalg.norm(axis) < 1e-9:
                raise ValueError("Coincident jaw targets")
            frame = _basis(axis / np.linalg.norm(axis), np.array([0.0, 0.0, -1.0]))
            axes_local = local[:, 1] - local[:, 0]
            axes_local /= np.linalg.norm(axes_local, axis=1, keepdims=True)
            down = np.stack([_basis(a, np.array([0.0, 0.0, 1.0])) @ frame.T for a in axes_local])
            other = target.mean(0) - (local @ down).mean(1)
            error = _features(local @ down + other[:, None] - target, axes @ down - desired)
            rows = np.vstack([rows, rows])
            right, shift = np.vstack([right, down]), np.vstack([shift, other])
            costs = np.vstack([costs, np.square(error).sum(axis=2)])
        # Favor a good fit for every finger. A large outlier cannot be
        # compensated by a perfect match on one of the other pads.
        scores = np.sqrt(costs.mean(axis=1)) + np.sqrt(costs.max(axis=1))
        if self.n == 2:
            half = len(rows) // 2
            pick = np.r_[
                np.argsort(scores[:half], kind="stable")[: SCREEN_COUNT // 2],
                half + np.argsort(scores[half:], kind="stable")[: SCREEN_COUNT // 2],
            ]
        else:
            # Near-identical centre matches can all put the palm through
            # the table. Reserve half of the screen for different wrist poses.
            order = np.argsort(scores, kind="stable")
            first = order[: SCREEN_COUNT // 2]
            other = order[len(first) :]
            take = np.linspace(0, len(other) - 1, min(len(other), SCREEN_COUNT - len(first)), dtype=int)
            pick = np.r_[first, other[take]]
        controls = np.empty((len(pick), bank.controls.shape[1]))
        for group, columns in enumerate(bank.columns):
            controls[:, columns] = bank.controls[rows[pick, group]][:, columns]
        return Seeds(rows[pick], controls, right[pick].swapaxes(1, 2), shift[pick], scores[pick])

    def seed(self, geo, target, outward):
        """Screen recombined postures on the actual object before constrained IK."""
        seeds = self.candidates(target, outward)
        best = None
        for i, controls in enumerate(seeds.controls):
            wrist = np.eye(4)
            wrist[:3, :3], wrist[:3, 3] = seeds.rotations[i], seeds.translations[i]
            geo.place(wrist, (controls - geo.lo) / geo.span, np.zeros(3))
            depth = collision_depths(geo)
            # The full scene contact list is already available from place().
            # Use it for coarse ranking and measure exact distances at the
            # selected seed and throughout the unchanged constrained solver.
            penetration = max(
                (
                    -c.dist
                    for c in geo.d.contact
                    if (c.geom1 in geo.pads and c.geom2 in geo.part_set)
                    or (c.geom2 in geo.pads and c.geom1 in geo.part_set)
                ),
                default=0.0,
            )
            # Soft only at initialization. The final physical gate remains
            # exactly the one in C, including all joint and collision checks.
            score = seeds.costs[i] + (sum(depth.values()) + max(0.0, penetration)) / TARGET
            if best is None or score < best[0]:
                best = score, i, wrist, depth
        score, i, wrist, depth = best
        rows = seeds.rows[i]
        local, axes = self._local(rows[None])
        predicted = local[0] @ wrist[:3, :3].T + wrist[:3, 3]
        directions = axes[0] @ wrist[:3, :3].T
        controls = seeds.controls[i]
        # Catch an incorrect independence assumption before passing a seed
        # to IK. The native chain must reproduce every predicted pad frame.
        geo.place(wrist, (controls - geo.lo) / geo.span, np.zeros(3))
        p, a, _, _ = geo.tips()
        gap = geo.distances()[0]
        if not (
            np.allclose(p, predicted, rtol=0, atol=1e-7) and np.allclose(a, directions, rtol=0, atol=1e-7)
        ):
            raise ValueError("Combined native hand disagrees with its digit workspaces")
        diagnostic = {
            "rows": rows.tolist(),
            "screened": len(seeds.rows),
            "wrist": wrist.tolist(),
            "controls": controls.tolist(),
            "score": float(score),
            "pad_center_error_mm": (1000 * np.linalg.norm(p - target, axis=1)).tolist(),
            "angle_deg": np.degrees(np.arccos(np.clip((-a * outward).sum(1), -1, 1))).tolist(),
            "gap_mm": (1000 * gap).tolist(),
            "interference_mm": {k: 1000 * v for k, v in depth.items()},
        }
        return (wrist, controls), diagnostic


@lru_cache(maxsize=4)
def workspace_for(n, model_sha, samples):
    """Reuse immutable digit indices in a worker, never another case's fitted hand."""
    binding = get_hand(n, CALIBRATION)
    if binding.hand.entry["source"]["model_sha256"] != model_sha:
        raise ValueError("Workspace model differs from the measured scene")
    return Workspace(build_bank(binding, samples))
