"""Evaluate the final contiguous airborne hold using measured forces and object height."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LiftCriteria:
    success_height_m: float = .08
    success_hold_s: float = .4
    contact_threshold_n: float = .05
    support_threshold_n: float = .1
    min_upward_weight_fraction: float = .5
    contact_tolerance_m: float = .008

    def __post_init__(self):
        if not all(np.isfinite(value) and value > 0 for value in vars(self).values()):
            raise ValueError("Lift thresholds must be positive and finite")


class LiftEvidence:
    """Create one observer per physical episode and sample every physics endpoint."""
    def __init__(self, finger_names, weight_n, timestep_s, *, start_mode, criteria=LiftCriteria()):
        self.names = tuple(finger_names)
        if not 2 <= len(self.names) <= 5 or len(set(self.names)) != len(self.names):
            raise ValueError("Expected distinct native finger names")
        if min(weight_n, timestep_s) <= 0 or not np.isfinite([weight_n, timestep_s]).all():
            raise ValueError("Expected positive object weight and simulation timestep")
        if start_mode not in ("at_targets", "from_approach"):
            raise ValueError("Select at_targets or from_approach")
        self.weight, self.dt, self.start_mode, self.criteria = weight_n, timestep_s, start_mode, criteria
        self.last_t = self.hold_since = None
        self.started_on_support = self.seated = self.saw_approach = False
        self.final_hold_s = self.best_hold_s = self.peak_matched_rise_m = 0.

    def support_source(self, table_force_n, matched_upward_n):
        """Detect table support or a transfer of the object's weight to the assigned tips."""
        s = self.criteria
        if table_force_n >= s.support_threshold_n:
            return "table"
        min_tip_support = max(self.weight - s.support_threshold_n, self.weight * s.min_upward_weight_fraction)
        if self.start_mode == "at_targets" and self.started_on_support and matched_upward_n >= min_tip_support:
            return "fingertips"
        return None

    def observe(self, *, time_s, phase, table_force_n, matched_loads_n, matched_upward_n,
                rise_m, bottom_clearance_m, clean_contacts):
        s = self.criteria
        loads = np.asarray(matched_loads_n, dtype=float)
        if (loads.shape != (len(self.names),) or not np.isfinite(loads).all() or (loads < 0).any()
                or not np.isfinite([time_s, table_force_n, matched_upward_n, rise_m, bottom_clearance_m]).all()
                or time_s < 0 or table_force_n < 0):
            raise ValueError("Invalid physics measurement")
        if self.last_t is None and abs(time_s) > 1e-9:
            raise ValueError("Start measuring at the physical reset")
        if self.last_t is not None and (time_s <= self.last_t or time_s - self.last_t > self.dt + 1e-8):
            raise ValueError("Need a continuous physics trace through approach and lift")
        self.last_t = time_s
        supported = table_force_n >= s.support_threshold_n
        ready = clean_contacts and bool(np.all(loads >= s.contact_threshold_n))
        self.saw_approach |= phase == "approach"
        if phase in ("settle", "approach", "squeeze"):
            self.started_on_support |= supported
            if (ready and (self.start_mode == "at_targets" or self.saw_approach)
                    and self.support_source(table_force_n, matched_upward_n)):
                self.seated = True
        airborne = (self.seated and ready and not supported
                    and matched_upward_n >= self.weight * s.min_upward_weight_fraction)
        if airborne:
            self.peak_matched_rise_m = max(self.peak_matched_rise_m, rise_m)
        if airborne and phase == "hold" and min(rise_m, bottom_clearance_m) + 1e-9 >= s.success_height_m:
            if self.hold_since is None:
                self.hold_since = time_s
            self.final_hold_s = time_s - self.hold_since
            self.best_hold_s = max(self.best_hold_s, self.final_hold_s)
        else:
            self.hold_since, self.final_hold_s = None, 0.

    def report(self):
        return dict(start_mode=self.start_mode, finger_names=list(self.names), started_on_support=self.started_on_support,
                    seated=self.seated, peak_matched_rise_m=self.peak_matched_rise_m, best_hold_s=self.best_hold_s,
                    final_hold_s=self.final_hold_s, success=self.final_hold_s + 1e-9 >= self.criteria.success_hold_s)
