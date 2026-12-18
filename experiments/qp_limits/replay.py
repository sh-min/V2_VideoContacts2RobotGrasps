"""Run the archived planner four times, then use one four-world CUDA replay."""

import mujoco as mj
import numpy as np

from experiments.lift_distance import report as height
from video_grasps.gpu_lift.force_qp import plan_forces
from video_grasps.gpu_lift.heights import LEVELS
from video_grasps.gpu_lift.mesh_study import PRELOAD_N

from . import PLANS, Q15


def allocate(case, mass, reference):
    """Retain the E solver, preload, moment scaling, acceleration and bounds other than mu and cap."""
    m = mj.MjModel.from_xml_path(str(case.xml))
    obj = m.body("object")
    gravity = float(-m.opt.gravity[2])
    if (
        not np.isclose(obj.mass[0], mass, atol=1e-12, rtol=1e-8)
        or not np.allclose(obj.ipos, reference["com_body"], atol=1e-10, rtol=0)
        or not np.isclose(mass * gravity, reference["weight_n"], rtol=1e-8, atol=0)
    ):
        raise ValueError("Changed mass, center or gravity")
    rotation = case.pose[:3, :3]
    origin = case.pose[:3, 3]
    p = case.targets["point_object"] @ rotation.T + origin
    n = case.targets["normal_object"] @ rotation.T
    com = obj.ipos @ rotation.T + origin
    force_plans = {}
    loads = []
    for tag, settings in PLANS.items():
        command, qp = plan_forces(p, n, com, mass, gravity, settings, preload_n=PRELOAD_N)
        f = np.asarray(qp["predicted_forces_world_n"])
        qp.update(
            normal_commands_n=command.tolist(),
            friction=settings.friction,
            cap_n=settings.max_normal_n,
            planned_up_n=float(f[:, 2].sum()),
            max_planned_resultant_n=float(np.linalg.norm(f, axis=1).max()),
        )
        force_plans[tag] = qp
        loads.append(command)
    if not np.allclose(loads[0], reference["initial_loads_n"][0], rtol=0, atol=1e-7):
        raise ValueError("Control QP did not reproduce the archived E loads")
    return np.stack(loads), force_plans


def _forces(batch, w, qp, started):
    weight = float(batch["weight_n"])
    cmd = np.asarray(qp["normal_commands_n"])
    delta = np.max(np.abs(cmd - batch["initial_loads_n"][0]))
    metrics = {
        "plan_mu": qp["friction"],
        "cap_n": qp["cap_n"],
        "weight_n": weight,
        "required_up_n": qp["required_up_n"],
        "planned_up_n": qp["planned_up_n"],
        "planned_up_ratio": qp["planned_up_n"] / weight,
        "planned_normal_n": qp["normal_total_n"],
        "cap_contacts": qp["normal_at_cap"],
        "max_command_change_n": float(delta),
        "max_planned_resultant_n": qp["max_planned_resultant_n"],
        "actual_up_n": None,
        "actual_up_ratio": None,
        "actual_normal_n": None,
        "table_n": None,
        "motor_saturated": None,
        "saturation_fraction": None,
    }
    if not started:
        return metrics
    gate = int(np.flatnonzero(batch["phases"][w] == "lift")[0]) - 1
    t = batch["time_s"] - batch["time_s"][gate]
    window = (t >= 0.100 - 1e-9) & (t <= 0.200 + 1e-9)
    if gate != 375 or window.sum() != 51:
        raise ValueError("Wrong Q15 measurement interval")
    # All DOT-object forces. Table force is separate and excluded from this sum.
    actual = float(batch["forces"][w, window, :, 2].astype(float).sum(axis=1).mean())
    motor = np.linalg.norm(batch["motor_world_n"][w, window].astype(float), axis=-1)
    clipped = (motor >= Q15.force_limit_n - 1e-5).any(axis=1)
    metrics.update(
        actual_up_n=actual,
        actual_up_ratio=actual / weight,
        actual_normal_n=float(batch["normal"][w, window].sum(axis=1).mean()),
        table_n=float(batch["conditions"][w, window, 0].mean()),
        motor_saturated=bool(clipped.any()),
        saturation_fraction=float(clipped.mean()),
    )
    return metrics


def evaluate(batch, vertices, plans):
    from experiments.lift_distance.gpu import top_heights

    if tuple(batch["arms"]) != tuple(PLANS) or list(plans) != list(PLANS):
        raise ValueError("Unexpected world order")
    ix = height.samples(batch, 0, Q15)
    rot = batch["rotation"][:, ix]
    z = batch["position"][:, ix, 2]
    top = top_heights(vertices, rot, z)
    com = z + rot[:, :, 2] @ batch["com_body"]
    batch.update(eval_indices=np.tile(ix, (len(plans), 1)), eval_top_z_m=top)
    rows = {}
    for w, (tag, qp) in enumerate(plans.items()):
        if not np.array_equal(batch["initial_loads_n"][w], qp["normal_commands_n"]) or not np.array_equal(
            height.samples(batch, w, Q15), ix
        ):
            raise ValueError("Wrong load or time window")
        row = height.score(batch, w, ix, top[w], com[w])
        if not row["started"]:
            for cm in LEVELS:
                for metric in ("reach", "hold", "strict"):
                    row[f"{metric}_{cm}"] = False
            row.update(peak_cm=None, final_min_cm=None)
        row.update(_forces(batch, w, qp, row["started"]))
        rows[tag] = row
    return rows


def run(case, job, reference):
    from .gpu import rollout

    commands, plans = allocate(case, job["mass_kg"], reference)
    batch = rollout(case, commands, (reference["free_state"], reference["free_warmstart"]))
    for k in (
        "weight_n",
        "com_body",
        "dot_object_mu",
        "dot_object_pair_friction",
        "goal_at_insertion",
        "insert_qvel",
    ):
        if not np.allclose(batch[k], reference[k], rtol=1e-8, atol=1e-9):
            raise ValueError(f"Q15 replay changed {k}")
    for k in (
        "free_state",
        "free_warmstart",
        "original_pose",
        "settled_pose",
        "point_object",
        "normal_object",
        "center_object",
    ):
        batch[k] = reference[k]
    rows = evaluate(batch, case.vertices, plans)
    if not np.isclose(rows["base"]["planned_up_ratio"], job["archived_up_ratio"], atol=1e-7, rtol=0):
        raise ValueError("Control QP disagrees with archived E up ratio")
    return batch, plans, rows
