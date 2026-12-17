"""Condition N uses M's wrist motion law and allocates forces on actual pad contacts."""

from functools import partial
from pathlib import Path
from xml.etree import ElementTree

import mujoco
import numpy as np

from experiments.contact_tracking.replay import _save, input_paths
from experiments.lift_support.replay import load_reference
from video_grasps.compare.fit import Fit
from video_grasps.compare.torque import get_hand, prepare_motors
from video_grasps.initialization.settling import fingerprint
from video_grasps.stage05_lift.normal_lift import smooth
from video_grasps.stage06_robot_hand.dot_recording import limit_wrist_damping
from video_grasps.stage06_robot_hand.replay import run_native_hand_replay

from .controller import AllocationController


def replay(source, row, work):
    """Simulate one native hand with J's stored approach, mass, geometry and DOT forces."""
    source, work = Path(source).resolve(), Path(work).resolve()
    if work.is_relative_to(source) or any(work.iterdir()):
        raise ValueError("Use an empty N directory outside the J archive")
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
        ctrl = AllocationController(model, binding, rec, moment, vertices, targets=targets, fit=fit)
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
