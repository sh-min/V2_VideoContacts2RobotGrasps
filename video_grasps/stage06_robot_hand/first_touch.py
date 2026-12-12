"""Transfer a successful aligned dot approach to a native LEAP hand."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
from grasp_retargeting.native_hands import NativeHand

from ..files import digest, save_npz
from ..stage02_fingertips import bind_pads
from ..stage05_lift.episode import object_fingerprint
from .dot_recording import DotForceRecording, limit_wrist_damping
from .first_touch_control import FirstTouchController
from .replay import run_native_hand_replay


def prepare(scene_dir, dot_dir, geometry):
    scene = scene_dir / "scene.xml"
    summary = json.loads((dot_dir / "summary.json").read_text())
    if (not summary["success"] or not summary.get("approach", {}).get("endpoint_aligned")
            or digest(scene) != summary["scene_sha256"]):
        raise ValueError("Need a successful aligned dot approach on the same scene")
    model = mujoco.MjModel.from_xml_path(str(scene))
    hand = NativeHand("leap_hand")
    with np.load(dot_dir / "episode.npz", allow_pickle=False) as trace:
        binding = bind_pads(hand, trace["finger_names"])
        points = trace["point_object"]
        pose = trace["initial_object_pose_world"]
        physics = str(trace["physical_object_sha256"])
        if (str(trace["hand"]) != hand.name or not trace["dot_success"]
                or str(trace["start_mode"]) != "from_approach"
                or str(trace["model_sha256"]) != hand.entry["source"]["model_sha256"]
                or digest(geometry) != str(trace["geometry_sha256"])
                or points.shape != (4, 3) or not np.isfinite(points).all()):
            raise ValueError("Inconsistent dot episode, geometry or hand")
    with np.load(geometry, allow_pickle=False) as mesh:
        vertices = mesh["object_vertices"]
    with np.load(scene_dir / "commands.npz", allow_pickle=False) as commands:
        opened = commands["reset_actuator_controls"]
        closed = commands["controls"][-1]
        wrist = commands["wrist_world"][0]
        if commands["phase"][-1] != "squeeze" or not np.allclose(commands["wrist_world"], wrist):
            raise ValueError("Expected the fixed-wrist closing plan")
    recording = DotForceRecording.load(dot_dir, model.opt.timestep, 4)
    path = recording.hand_path(hand, SimpleNamespace(wrist=wrist, controls=closed), opened)
    guard = FirstTouchController(model, binding, recording, points, closed, opened,
                                 margin_m=.0001, force_limit_n=2.5)
    if object_fingerprint(model, guard.object_geom, guard.table) != physics:
        raise ValueError("Object or support differs from the dot episode")
    config = dict(prepared=str(scene_dir), embodiment=hand.name,
                  **limit_wrist_damping(model, binding, wrist, closed))
    return guard, dict(config=config, initial_object_pose=pose, path=path, support_vertices=vertices,
                       points_object=points, binding=binding, physical_object_sha256=physics,
                       reset_actuator_controls=opened, compensate_wrist_gravity=True)


def run(guard, inputs, output):
    output.mkdir(parents=True, exist_ok=False)
    c = guard.criteria
    seated = False
    since = None
    gaps, positions, upward = [], [], []

    def record(model, data, frame):
        nonlocal seated, since
        guard.measure(model, data)
        gaps.append(guard.observe(model, data)["minimum_gap_m"])
        positions.append(data.qpos.copy())
        upward.append(guard.upward)
        obj = guard.object_id
        bottom = ((inputs["support_vertices"] @ data.xmat[obj].reshape(3, 3)[2]).min()
                  + data.xpos[obj, 2] - data.geom_xpos[guard.table, 2])
        weight = -model.body_subtreemass[obj] * model.opt.gravity[2]
        supported = frame["table_force_n"] >= c.support_threshold_n
        seated |= bool(supported)
        valid = (seated and not supported and frame["phase"] == "hold"
                 and guard.hand_table < c.contact_threshold_n
                 and guard.upward >= c.min_upward_weight_fraction * weight
                 and min(bottom, frame["rise_m"]) + 1e-9 >= c.success_height_m)
        if not valid:
            since = None
        elif since is None:
            since = frame["time_s"]

    native = run_native_hand_replay(**inputs, on_frame=record, control_filter=guard.filter)
    duration = 0. if since is None else float(guard.recording.time[-1] - since)
    physical = duration + 1e-9 >= c.success_hold_s
    strict = physical and native["first_invalid_time_s"] is None and min(gaps) >= 0.
    save_npz(output / "replay.npz", dict(qpos=positions, time_s=guard.recording.time,
                                         phase=guard.recording.phases, mesh_signed_gap_m=gaps,
                                         all_hand_upward_n=upward))
    result = dict(physical_success=bool(physical), strict_success=bool(strict), final_hold_s=duration,
                  minimum_gap_mm=float(1000 * min(gaps)), native=native, tracking=guard.save_tracking(output))
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run"))
    for name in ("scene-dir", "dot-dir", "geometry"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "run" and not args.output:
        parser.error("run requires a fresh --output")
    guard, inputs = prepare(args.scene_dir, args.dot_dir, args.geometry)
    print(guard.binding.finger_names, len(guard.recording.time), "samples")
    if args.action == "run":
        result = run(guard, inputs, args.output)
        print("Physical", result["physical_success"], "Strict", result["strict_success"])
        print(args.output / "summary.json")


if __name__ == "__main__":
    main()
