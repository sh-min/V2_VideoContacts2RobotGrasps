"""Reuse the frozen Q launches and pin the new allocator including CUDA code."""

from pathlib import Path

from experiments.online_force.study import ROOT
from experiments.rotation_control.cohort import plan as baseline_plan
from video_grasps.files import digest

from . import ARMS, MAX_PIVOTS, SIDES

METHOD = "G_Q_vertical_priority_1cm_v1"


def plan(args):
    spec = baseline_plan(args)
    spec.update(
        method=METHOD,
        arms=list(ARMS),
        hierarchy={
            "order": ["Fz", "Fxy", "moment", "force_change"],
            "friction_polygon_sides": SIDES,
            "max_active_set_iterations": MAX_PIVOTS,
            "tangent_feedback": list(ARMS[2:]),
        },
    )
    for path in sorted(Path(__file__).resolve().parent.iterdir()):
        if path.suffix in {".py", ".cu"}:
            spec["code"][str(path.relative_to(ROOT))] = digest(path)
    return spec
