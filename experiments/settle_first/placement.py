"""Transport G's saved sites and closed wrist as one rigid assembly."""

from dataclasses import replace

import mujoco as mj
import numpy as np

from experiments.dot_reachability.models import CALIBRATION, check_wonik
from experiments.reachable_dots.fit import Fitter
from video_grasps.compare.torque import get_hand
from video_grasps.files import digest
from video_grasps.gpu_lift.force_qp import plan_forces
from video_grasps.gpu_lift.mesh_study import PRELOAD_N
from video_grasps.initialization import settling
from video_grasps.stage05_lift.normal_lift import Settings


def moved_case(case, pose):
    # Never modify the frozen recording or its fitted pose.
    return replace(case, demo=replace(case.demo, pose=pose), targets={**case.targets, "reference_pose": pose})


def local_centers(case):
    radius = Settings().radius_m
    centers = case.targets["point_object"] + (radius + case.offsets[:, None]) * case.targets["normal_object"]
    if not np.allclose(centers, case.targets["aligned_centers_object_m"], atol=1e-9, rtol=0):
        raise ValueError("Inconsistent frozen DOT center or signed alignment")
    return centers


def hand_check(original, case, model):
    if case.n == 2 and digest(CALIBRATION / "native_linkage_table.npz") != case.report["linkage_sha256"]:
        raise ValueError("Changed 2F linkage calibration")
    if case.n == 3:
        check_wonik()
    binding = get_hand(case.n, CALIBRATION)
    targets = case.targets
    with np.load(original.folder / "pose.npz", allow_pickle=False) as source:
        if (
            str(source["targets_sha256"]) != case.report["stage1_sha256"]
            or not np.array_equal(source["reference_pose"], original.pose)
            or str(targets["model_sha256"]) != binding.hand.entry["source"]["model_sha256"]
            or str(targets["hand"]) != binding.hand.name
            or not np.array_equal(targets["finger_names"], binding.finger_names)
            or not np.array_equal(source["joint_names"], binding.hand.joint_names)
        ):
            raise ValueError("G hand or saved closed pose mismatch")
        wrist = case.pose @ np.linalg.solve(original.pose, source["wrist"])
        check = Fitter(model, case.demo, binding).check(
            targets["point_object"], targets["normal_object"], wrist, source["controls"]
        )
        if not np.allclose(check["joint_positions"], source["joint_positions"], atol=1e-9, rtol=0):
            raise ValueError("G joint position changed during rigid transfer")
    return check


def command(case, model):
    body = model.body("object")
    p = case.demo.world(case.targets["point_object"])
    n = case.targets["normal_object"] @ case.demo.rotation.T
    return plan_forces(
        p,
        n,
        case.demo.world(body.ipos),
        case.report["object_mass_kg"],
        float(-model.opt.gravity[2]),
        preload_n=PRELOAD_N,
    )


def run(original, cache):
    from . import gpu, isolated

    model = mj.MjModel.from_xml_path(str(original.xml))
    if settling.fingerprint(model) != original.fingerprint or not np.isclose(
        model.body("object").mass[0], original.report["object_mass_kg"], atol=1e-12, rtol=1e-8
    ):
        raise ValueError("Physical input changed")
    # Hands sharing an episode and physical fingerprint use precisely the same free trajectory.
    key = (original.name, original.fingerprint, original.pose.tobytes())
    if key not in cache:
        cache[key] = isolated.run(original, model)
    history, warm = cache[key]
    pose = isolated.poses(history[-1:])[0]
    moved = moved_case(original, pose)
    centers = local_centers(original)
    table_z = float(model.geom("support_surface").pos[2])
    table_gap = moved.demo.world(centers)[:, 2] - Settings().radius_m - table_z
    # Match dot.prepare's 10 micrometre tolerance. Rigid motion preserves sphere-object and inter-DOT gaps.
    clear = bool(np.min(table_gap) >= -1e-5)
    hand = hand_check(original, moved, model)
    info = {
        "hand": hand,
        "table_clear": clear,
        "min_table_gap_mm": float(table_gap.min() * 1000),
        "residual_linear_mm_s": float(np.linalg.norm(history[-1, 7:10]) * 1000),
        "residual_angular_rad_s": float(np.linalg.norm(history[-1, 10:13])),
        "rotation_deg": settling.angle(pose, original.pose),
        "max_shift_mm": float(
            1000 * np.linalg.norm(moved.demo.world(centers) - original.demo.world(centers), axis=1).max()
        ),
    }
    a = gpu.rollout(original, original.loads)
    if not np.isclose(float(a["weight_n"]), original.report["weight_n"], rtol=1e-8, atol=0):
        raise ValueError("GPU weight differs from G input")
    batch = a
    if clear:
        revised, info["qp"] = command(moved, model)
        pq = gpu.rollout(moved, np.vstack([original.loads[0], revised]), (history, warm))
        batch = gpu.merge(a, pq)
    batch.update(
        free_state=history,
        free_warmstart=warm,
        original_pose=original.pose,
        settled_pose=pose,
        point_object=original.targets["point_object"],
        normal_object=original.targets["normal_object"],
        center_object=centers,
        table_gap_m=table_gap,
        transferred_wrist=np.asarray(hand["wrist"]),
        transferred_controls=np.asarray(hand["controls"]),
    )
    return batch, info
