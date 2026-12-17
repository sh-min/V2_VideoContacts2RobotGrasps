"""One L trial uses only J's fixed scene, fit, clock and measured DOT recording."""

from functools import partial
from xml.etree import ElementTree

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from experiments.contact_ik.plan import key, read
from experiments.contact_tracking.replay import _save, input_paths
from video_grasps.compare.fit import Fit
from video_grasps.compare.torque import get_hand, prepare_motors
from video_grasps.compare.transfer import reference
from video_grasps.files import digest
from video_grasps.initialization.settling import fingerprint
from video_grasps.stage05_lift.normal_lift import smooth
from video_grasps.stage06_robot_hand.dot_recording import limit_wrist_damping
from video_grasps.stage06_robot_hand.replay import run_native_hand_replay

from .controller import SupportController


def load_reference(paths, row):
    """Validate J successes and failures identically, independent of any K outcome."""
    summary, metrics = read(paths["summary"]), read(paths["metrics"])
    if (
        key(metrics) != key(row)
        or metrics["physical_success"] != row["J"]["success"]
        or (metrics["mode"], metrics["alpha"], metrics["substeps"]) != ("impedance", 0.25, 8)
        or metrics["reference"] != "dot_success"
        or metrics["dot_sha256"] != digest(paths["episode"])
        or summary["reference"] != "dot_success"
        or not summary["success"]
        or not summary["lift_command_started"]
        or summary["object_mass_kg"] != row["object_mass_kg"]
        or summary["timestep_s"] != 0.002
        or summary["controller"]["normal_damping"] != "lift"
        or summary["controller"]["mesh_normal_force_targets_n"] != summary["command_n"]
        or (summary["force_qp"]["arm"], summary["force_qp"]["preload_n"]) != ("I", 1.0)
    ):
        raise ValueError(f"Inconsistent J recording for {key(row)}")
    with np.load(paths["targets"]) as z:
        targets = dict(z)
    with np.load(paths["episode"]) as dot:
        if (
            not dot["dot_success"].item()
            or str(dot["physical_object_sha256"]) != summary["physical_object_sha256"]
            or not np.array_equal(dot["initial_object_pose_world"], targets["reference_pose"])
            or not np.array_equal(dot["point_object"], targets["point_object"])
        ):
            raise ValueError("J DOT recording and fitted targets differ")
    # reference() checks the original scene, fit and target hashes.
    mode, rec, index, moment = reference(
        paths["fit"].parent, targets, summary, np.array(summary["command_n"])
    )
    with np.load(paths["native"]) as z:
        rot = Rotation.from_quat(z["qpos"][:, [-3, -2, -1, -4]]).as_matrix()
        if (
            mode != "dot_success"
            or str(z["reference"]) != mode
            or not np.array_equal(z["finger_names"], targets["finger_names"])
            or not np.array_equal(z["time_s"], rec.time)
            or not np.array_equal(z["phase"], rec.phases)
            or not np.array_equal(z["dot_sample"], index)
            or not np.allclose(
                z["target_world_n"], rec.force_object @ rot.transpose(0, 2, 1), rtol=0, atol=1e-8
            )
            or not np.allclose(
                z["target_moment_world_nm"], np.einsum("tij,tj->ti", rot, moment), rtol=0, atol=1e-8
            )
        ):
            raise ValueError("DOT clock or wrench differs from J")
    return summary, targets, rec, index, moment


def replay(source, row, work):
    if work.resolve().is_relative_to(source.resolve()) or any(work.iterdir()):
        raise ValueError("Use an empty L directory outside the J archive")
    paths = input_paths(source, row)
    summary, targets, rec, index, moment = load_reference(paths, row)
    with np.load(paths["fit"]) as z:
        fit = Fit(**dict(z))
    scene = paths["scene"]
    mesh = ElementTree.parse(scene).find("./asset/mesh[@name='object_surface']")
    vertices = np.fromstring(mesh.attrib["vertex"], sep=" ").reshape(-1, 3)
    model = mujoco.MjModel.from_xml_path(str(scene))
    if (
        fingerprint(model) != summary["physical_object_sha256"]
        or model.opt.timestep != 0.002
        or model.joint("object_free").qposadr[0] != model.nq - 7
        or not np.isclose(model.body("object").mass[0], row["object_mass_kg"], rtol=1e-8, atol=0)
        or not np.isclose(-model.opt.gravity[2] * row["object_mass_kg"], summary["weight_n"])
    ):
        raise ValueError("Changed physical object or clock")
    folder = paths["fit"].parent
    binding = get_hand(row["fingers"], folder.parents[2])
    try:
        hand = binding.hand
        if (
            str(targets["model_sha256"]) != hand.entry["source"]["model_sha256"]
            or not np.array_equal(targets["finger_names"], binding.finger_names)
            or str(targets["hand"]) != hand.name
        ):
            raise ValueError("Changed J hand")
        path = rec.hand_path(hand, fit, fit.opened)
        mix = smooth(rec.time - rec.time[rec.phases == "settle"][-1], 0.6)[0]
        path.wrist_world[:, :3, 3] += (1 - mix[:, None]) * (fit.start_wrist[:3, 3] - fit.wrist[:3, 3])
        config = dict(
            prepared=str(folder),
            embodiment=hand.name,
            **limit_wrist_damping(model, binding, fit.start_wrist, fit.opened),
        )
        ctrl = SupportController(model, binding, rec, moment, vertices, targets=targets, fit=fit)
        ctrl.log_force_limit = True
        run_native_hand_replay(
            config,
            targets["reference_pose"],
            path=path,
            support_vertices=vertices,
            points_object=targets["point_object"],
            binding=binding,
            physical_object_sha256=summary["physical_object_sha256"],
            on_frame=ctrl.observe,
            control_filter=ctrl.control,
            wrist_filter=ctrl.wrist_filter,
            compensate_wrist_gravity=True,
            substeps=8,
            configure_actuation=partial(prepare_motors, leap_cap=0.52),
        )
        ctrl.finalize()
        return _save(work, paths["fit"], summary["weight_n"], ctrl, rec, index)
    finally:
        get_hand.cache_clear()
