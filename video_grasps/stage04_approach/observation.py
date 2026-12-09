"""Measured and reference geometry used by the shared finger-opening head."""
import numpy as np

FEATURES_PER_DIGIT = 10


def digit_features(pads_object, goals_object, reference_object, commanded_object, closure_fraction, object_radius_m):
    """Pack the final ten observation values per active native digit in object coordinates."""
    pads, goals, reference, commanded = (np.asarray(a, dtype=float) for a in
                                         (pads_object, goals_object, reference_object, commanded_object))
    if (pads.ndim != 2 or pads.shape[1] != 3 or not 2 <= len(pads) <= 5
            or any(a.shape != pads.shape or not np.isfinite(a).all() for a in (pads, goals, reference, commanded))
            or not np.isfinite(object_radius_m) or object_radius_m <= 0):
        raise ValueError("Expected two to five aligned native digit slots and a positive object radius")
    closure = np.broadcast_to(np.asarray(closure_fraction, dtype=float), (len(pads),))
    if not np.isfinite(closure).all() or np.any((closure < 0) | (closure > 1)):
        raise ValueError("Closure fractions must lie between zero and one")
    offsets = np.concatenate((goals - pads, reference - goals, commanded - pads), axis=1) / object_radius_m
    return np.column_stack((offsets, closure)).astype(np.float32)
