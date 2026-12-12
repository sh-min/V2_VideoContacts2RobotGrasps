"""Search mesh-normal dot commands using a deterministic lift oracle."""
import numpy as np
from scipy.stats import qmc


def search_normal_loads(count, succeeds):
    """Return the lowest-sum successful vector tested, or None. No optimality guarantee."""
    if count < 2 or count > 5:
        raise ValueError("Expected 2–5 assigned fingertips")
    low, high = .075, 2.5
    best = None
    seen = set()

    def try_loads(values):
        nonlocal best
        candidate = np.round(np.maximum(values, low), 6)
        if tuple(candidate) in seen or (best is not None and candidate.sum() >= best.sum()):
            return False
        seen.add(tuple(candidate))
        if not succeeds(candidate.copy()):
            return False
        best = candidate
        return True

    for value in np.r_[np.arange(low, high, .25), high]:
        try_loads(np.full(count, value))
    for sample in qmc.Halton(count, scramble=False).random(17)[1:]:
        try_loads(low + (high - low) * sample)
    if best is None:
        return None
    for step in (.25, .1, .05):
        improved = True
        while improved:
            improved = False
            for delta in step * np.eye(count):
                if try_loads(best - delta):
                    improved = True
    return best
