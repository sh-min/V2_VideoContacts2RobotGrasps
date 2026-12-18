"""Re-screen the failed pilot D cases with a fixed-budget physical shortlist."""

from experiments.approach_dots import ROOT, RUNS

__all__ = ["ARMS", "METHOD", "ROOT", "RUNS"]

METHOD = "physical_shortlist_Q15_v1"
# Values are fractions of the distance from the nominal center toward a hull extreme.
ARMS = {"E": 0.0, "F": 0.10}
