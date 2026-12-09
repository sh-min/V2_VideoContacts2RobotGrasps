"""Digit-normalized approach guidance and assigned pad rewards for two to five native fingers."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ApproachRewardSettings:
    maximum_reward: float = .25
    deadband_radius: float = .20
    distance_scale_radius: float = .50
    fade_fraction: float = .75

    def __post_init__(self):
        values = (self.maximum_reward, self.deadband_radius, self.distance_scale_radius, self.fade_fraction)
        if (not np.isfinite(values).all() or self.maximum_reward < 0 or self.deadband_radius < 0
                or self.distance_scale_radius <= 0 or not 0 < self.fade_fraction <= 1):
            raise ValueError('Invalid pregrasp guidance reward or training schedule')

    def weight(self, completed_steps, total_steps):
        if total_steps <= 0 or completed_steps < 0:
            raise ValueError('Invalid PPO training progress')
        return self.maximum_reward * max(0., 1. - completed_steps / (total_steps * self.fade_fraction))


class ApproachProgressReward:
    """Pay once for new coverage of each approach target, up to one unit per episode."""

    def __init__(self, object_radius_m, settings=ApproachRewardSettings()):
        if not np.isfinite(object_radius_m) or object_radius_m <= 0:
            raise ValueError("Approach guidance requires a positive object radius")
        self.deadband = object_radius_m * settings.deadband_radius
        self.scale = object_radius_m * settings.distance_scale_radius
        self.best = None

    def _score(self, pads, targets):
        distance = np.linalg.norm(pads - targets, axis=1)
        excess = np.maximum(distance - self.deadband, 0.) / self.scale
        return 1. / (1. + np.square(excess))

    def advance(self, before, after, reference):
        # Compare both physical samples against the same nominal target, independent of
        # the learned offset. Moving the target past a stationary hand earns nothing.
        before, after, reference = (np.asarray(p, dtype=float) for p in (before, after, reference))
        if (before.ndim != 2 or before.shape[1] != 3 or not 2 <= len(before) <= 5
                or any(p.shape != before.shape or not np.isfinite(p).all() for p in (before, after, reference))
                or self.best is not None and self.best.shape != (len(before),)):
            raise ValueError("Expected one ordered position per active digit throughout the episode")
        baseline = self._score(before, reference)
        if self.best is not None:
            baseline = np.maximum(baseline, self.best)
        self.best = np.maximum(baseline, self._score(after, reference))
        # Bound each finger's lifetime progress and give all enabled digits the same weight.
        return float((self.best - baseline).mean())


@dataclass(frozen=True)
class AssignedPadSettings:
    tolerance_m: float = .008
    distance_scale_m: float = .020
    min_force_n: float = .05
    force_cap_n: float = 5.
    required_hold_s: float = .4
    distance_weight: float = 1.
    contact_weight: float = 1.
    hold_weight: float = 1.
    overload_weight: float = 1.

    def __post_init__(self):
        scales = (self.tolerance_m, self.distance_scale_m, self.min_force_n,
                  self.force_cap_n, self.required_hold_s)
        weights = (self.distance_weight, self.contact_weight, self.hold_weight, self.overload_weight)
        if not np.isfinite(scales).all() or min(scales) <= 0 or self.min_force_n >= self.force_cap_n:
            raise ValueError('Expected positive scales and a force cap above the contact threshold')
        if not np.isfinite(weights).all() or min(weights) < 0:
            raise ValueError('Assigned pad reward weights must be finite and nonnegative')


class AssignedPadReward:
    """One instance per reset, with one row per enabled finger in its declared assignment order."""

    def __init__(self, targets_object, settings=AssignedPadSettings()):
        targets = np.array(targets_object, dtype=float, copy=True)
        if targets.ndim != 2 or targets.shape[1] != 3 or not 2 <= len(targets) <= 5 or not np.isfinite(targets).all():
            raise ValueError('Expected two to five finite assigned object-frame points')
        targets.setflags(write=False)
        self.targets_object = targets
        self.settings = settings
        self._time_s = None
        self._best_scores = None
        # Streaks are measured for all assigned pads, then additionally airborne, then at goal.
        self._streak_start = np.full(3, np.nan)
        self._hold_s = np.zeros(3)
        self._max_hold_s = np.zeros(3)
        self._peak_matched = 0

    def observe(self, time_s, pads_object, matched_force_n, total_force_n, *, airborne, at_goal=False):
        """Return additive shaping since the preceding physics sample.

        Both force arrays contain positive compressive loads on the native finger pads.
        The caller sums *only* contact witnesses inside the assigned finger's patch
        into matched_force_n. All witnesses, including off-target loads, enter total_force_n.
        Sample the initial state at reset before issuing the first command.
        """
        s = self.settings
        pads = np.asarray(pads_object, dtype=float)
        matched = np.asarray(matched_force_n, dtype=float)
        total = np.asarray(total_force_n, dtype=float)
        if (pads.shape != self.targets_object.shape or not np.isfinite(pads).all() or
                matched.shape != (len(pads),) or total.shape != matched.shape or
                not np.isfinite(matched).all() or not np.isfinite(total).all() or
                np.any(matched < 0.) or np.any(total < 0.) or np.any(matched > total + 1e-8)):
            raise ValueError('Expected one finite pad position and consistent nonnegative measured loads per target')
        if not np.isfinite(time_s) or time_s < 0. or (self._time_s is not None and time_s <= self._time_s):
            raise ValueError('Observe physics states in strictly increasing time order')
        dt = 0. if self._time_s is None else time_s - self._time_s
        self._time_s = float(time_s)
        self._distances = np.linalg.norm(pads - self.targets_object, axis=1)
        # Inside the tolerance tube there is no positional incentive to press further.
        excess = np.maximum(self._distances - s.tolerance_m, 0.) / s.distance_scale_m
        proximity = 1. / (1. + np.square(excess))
        self._distance_score = .5 * (proximity.mean() + proximity.min())
        self._matched_forces = matched.copy()
        self._total_forces = total.copy()
        within_cap = total <= s.force_cap_n
        fractions = np.minimum(matched / s.min_force_n, 1.) * within_cap * proximity
        self._contact_score = .5 * (fractions.mean() + fractions.min())
        # A wide pad can touch the intended patch with its edge while its designated center is far away.
        self._matched_count = int(np.count_nonzero(
            (matched >= s.min_force_n) & within_cap & (self._distances <= s.tolerance_m)))
        self._peak_matched = max(self._peak_matched, self._matched_count)

        all_matched = self._matched_count == len(pads)
        qualified = np.array([all_matched, all_matched and airborne, all_matched and airborne and at_goal])
        # At the first qualifying endpoint the measured duration is zero. A single
        # dropped pad at any physics endpoint breaks the entire continuous interval.
        self._streak_start[~qualified] = np.nan
        self._streak_start[qualified & np.isnan(self._streak_start)] = time_s
        self._hold_s = np.where(qualified, time_s - self._streak_start, 0.)
        self._max_hold_s = np.maximum(self._max_hold_s, self._hold_s)

        scores = np.array([self._distance_score, self._contact_score,
                           min(self._hold_s[2] / s.required_hold_s, 1.)])
        if self._best_scores is None:
            self._best_scores = scores
            return 0.
        gain = np.maximum(scores - self._best_scores, 0.)
        self._best_scores = np.maximum(scores, self._best_scores)
        # Progress can be collected once per episode. Overload costs accrue per second.
        overload = np.clip(total.max() / s.force_cap_n - 1., 0., 1.)
        return float(gain @ [s.distance_weight, s.contact_weight, s.hold_weight] - dt * s.overload_weight * overload)

    def metrics(self):
        """Return measured per-pad distances/loads and current/longest uninterrupted holds in seconds."""
        if self._time_s is None:
            raise RuntimeError('Observe a physics state before reading pad metrics')
        return dict(
            assigned_pad_distance_m=self._distances.tolist(),
            assigned_pad_worst_distance_m=float(self._distances.max()),
            assigned_pad_matched_force_n=self._matched_forces.tolist(),
            assigned_pad_total_force_n=self._total_forces.tolist(),
            assigned_pad_distance_score=float(self._distance_score),
            assigned_pad_contact_score=float(self._contact_score),
            assigned_pad_matched_count=self._matched_count,
            assigned_pad_peak_matched_count=self._peak_matched,
            assigned_pad_all_matched_hold_s=float(self._hold_s[0]),
            assigned_pad_max_all_matched_hold_s=float(self._max_hold_s[0]),
            assigned_pad_airborne_hold_s=float(self._hold_s[1]),
            assigned_pad_max_airborne_hold_s=float(self._max_hold_s[1]),
            assigned_pad_goal_hold_s=float(self._hold_s[2]),
            assigned_pad_max_goal_hold_s=float(self._max_hold_s[2]),
        )
