"""Roll out the Q controller and two bounded rotation-feedback variants."""

from dataclasses import dataclass

from experiments.settle_first import MU as MU

ARMS = ("Q", "R", "S")


@dataclass(frozen=True)
class Gains:
    # One configuration across all digits and objects. Frequency is in rad/s.
    frequency: float = 16.0
    damping_ratio: float = 0.9
    max_moment_ratio: float = 0.5
    steps_per_plan: int = 5
    normal_rate_n_s: float = 10.0
    tangent_gain: float = 0.25
    tangent_limit_n: float = 0.30
    tangent_rate_n_s: float = 10.0
    smoothing: float = 0.025
    iterations: int = 24
