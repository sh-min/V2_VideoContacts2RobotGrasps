"""Calibrate a successful set of dot commands, then record an aligned approach."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from grasp_retargeting.native_hands import NativeHand

from ..files import digest
from ..stage02_fingertips import bind_pads
from ..stage04_approach.surface_fit import fingertip_approach, MESH_REGISTRATION_M
from ..stage06_robot_hand.measurements import native_contact_layout
from .episode import object_fingerprint
from .normal_lift import run_prepared
from .normal_search import search_normal_loads


def calibrate(case, source, output, *, plan=False):
    scene = case / "scene.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    hand = NativeHand("leap_hand")
    with np.load(case / "targets.npz", allow_pickle=False) as archive:
        targets = dict(archive)
    if (str(targets["hand"]) != hand.name or str(targets["model_sha256"]) != hand.entry["source"]["model_sha256"]
            or str(targets["geometry_sha256"]) != digest(source / "geometry.npz")
            or str(targets["trajectory_sha256"]) != digest(source / "trajectory.npz")):
        raise ValueError("Mismatched hand, surface or trajectory")
    binding = bind_pads(hand, targets["finger_names"])
    _, _, collision, table, _, _ = native_contact_layout(model, binding)
    fingerprint = object_fingerprint(model, collision, table)
    with np.load(source / "geometry.npz", allow_pickle=False) as mesh:
        vertices = mesh["object_vertices"]
    approach = fingertip_approach(case / "commands.npz", binding)
    trials = []

    def probe(loads, dst, path=None):
        run_prepared(case, source, case / "settled_pose.npy", output, plan,
                     (scene, targets, vertices, fingerprint), dst,
                     probe_alignment_m=MESH_REGISTRATION_M, normal_force_targets_n=loads,
                     approach_pad_path=path, align_approach_endpoint=path is not None)
        if not plan:
            return json.loads((dst / "summary.json").read_text())

    if plan:
        probe(None, None)
        probe(None, None, approach)
        return
    output.mkdir(parents=True, exist_ok=False)

    def test(loads):
        dst = output / "search" / f"dot_{len(trials)+1:03d}"
        report = probe(loads, dst)
        trials.append(dict(force_targets_n=loads.tolist(), success=report["success"],
                           peak=report["peak_matched_rise_m"], folder=str(dst)))
        (output / "force_search.json").write_text(json.dumps(trials, indent=2, allow_nan=False) + "\n")
        return report["success"]

    loads = search_normal_loads(4, test)
    if loads is None:
        return dict(status="no_successful_dot_load", best_trial=max(trials, key=lambda t: t["peak"])["folder"])
    report = probe(loads, output / "aligned_approach", approach)
    return dict(status="dots_ready" if report["success"] else "dot_approach_failed",
                loads_n=loads.tolist(), dot_success=report["success"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run"))
    for name in ("case", "source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = calibrate(args.case, args.source, args.output, plan=args.action == "plan")
    if result is not None:
        (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(result, args.output)
        if result["status"] != "dots_ready":
            raise SystemExit(1)
