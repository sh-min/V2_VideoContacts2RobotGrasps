"""Move the existing DOT servo's reference centers using the last measured object pose."""

import warp as wp


@wp.kernel
def track_centers(
    index: wp.array(dtype=int),
    schedule: wp.array(dtype=wp.vec3),
    lift: wp.array(dtype=int),
    pre_end: int,
    launch_frame: wp.array(dtype=int),
    continuous: int,
    local: wp.array2d(dtype=wp.vec3),
    positions: wp.array2d(dtype=wp.vec3),
    rotations: wp.array2d(dtype=wp.mat33),
    centers: wp.array2d(dtype=wp.vec3),
    goals: wp.array3d(dtype=wp.vec3),
):
    w, i = wp.tid()
    t = index[0]
    if t == 1:
        goals[w, 0, i] = centers[w, i]
    # Action t sees observation t-1. A failed gate stays in squeeze with no rise.
    last = t - 1
    frame = last
    trigger = launch_frame[w]
    if lift[w] != 0 and continuous == 0:
        frame = trigger
    origin = positions[w, frame]
    if lift[w] != 0:
        # C follows horizontal motion and rotation, but must not follow a fall.
        origin = wp.vec3(origin[0], origin[1], positions[w, trigger][2])
    center = origin + rotations[w, frame] * local[w, i]
    centers[w, i] = center
    # The unchanged servo adds the same rise to this reference.
    rise = schedule[wp.min(t + pre_end - trigger, schedule.shape[0] - 1)][1]
    goals[w, t, i] = center + wp.vec3(0.0, 0.0, float(lift[w])) * rise
