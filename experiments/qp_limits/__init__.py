"""Fixed E contacts. Vary only the two QP parameters in a paired 2 x 2 study."""

from dataclasses import replace

from experiments.approach_dots import RUNS
from experiments.approach_dots.lift import Q15
from experiments.settle_first import MU
from video_grasps.gpu_lift.force_qp import ForceSettings

METHOD = "E_under8_Q15_qp_limits_v1"
SOURCE = RUNS / "physical_shortlist_under8_EF"
OUTPUT = RUNS / "qp_limits_E_under8"
BASE = ForceSettings()
PLANS = {
    "base": BASE,
    "cap": replace(BASE, max_normal_n=Q15.force_limit_n),
    "mu": replace(BASE, friction=MU),
    "both": replace(BASE, max_normal_n=Q15.force_limit_n, friction=MU),
}
