"""Compare Q with a longer vertical command, holding the archived loads fixed."""

from dataclasses import replace

import numpy as np

from video_grasps.stage05_lift.normal_lift import Settings

METHOD = "G_Q_distance_v1"
ARMS = ("Q10", "Q15", "Q20")
ARCHIVE = "archived10"
SETTINGS = (
    Settings(),
    replace(Settings(), commanded_lift_m=0.15, lift_s=1.5),
    replace(Settings(), commanded_lift_m=0.20, lift_s=2.0),
)


def schedules(dt):
    """Pad only the compute buffer. The three evaluation clocks end 250 steps apart."""
    from video_grasps.gpu_lift.dot import schedule

    if not np.isclose(dt, 0.002):
        raise ValueError("Q requires 2 ms samples")
    series = [schedule(settings, dt) for settings in SETTINGS]
    gate = series[0][2]
    if gate != 375 or [len(t) for t, _, _ in series] != [1301, 1551, 1801]:
        raise ValueError("Unexpected Q timing")
    length = len(series[-1][0])
    controls, phases = [], []
    for trajectory, labels, start in series:
        if start != gate or not np.array_equal(trajectory[: gate + 1], series[0][0][: gate + 1]):
            raise ValueError("The pre-lift command changed")
        pad = length - len(trajectory)
        controls.append(np.pad(trajectory, ((0, pad), (0, 0)), mode="edge"))
        phases.append(labels + ["padding"] * pad)
    return np.stack(controls), np.array(phases), gate
