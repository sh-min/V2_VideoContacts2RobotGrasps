"""Transfer a successful DOT trace to the exact closed hand pose saved by G."""

from dataclasses import replace
from pathlib import Path
from shutil import copyfile

import mujoco
import numpy as np

from experiments.contact_ik import metrics
from experiments.contact_ik.solver import (
    LENGTH,
    MAX_START_HEIGHT,
    OPEN_GAP,
    PATH,
    _minimize,
)
from experiments.dot_reachability.solver import GAP, INTERFERENCE, limits
from experiments.reachable_dots.fit import Fitter
from video_grasps.compare.fit import Fit
from video_grasps.compare.full import checkpoint, read
from video_grasps.compare.torque import get_hand
from video_grasps.files import digest, save_npz
from video_grasps.gpu_lift.frozen_hand import _gpu_reference, _linkage
from video_grasps.gpu_lift.pilot import PilotCase, _output, run_hand
from video_grasps.initialization.settling import fingerprint
from video_grasps.stage06_robot_hand.measurements import HINGE_TOLERANCE_RAD


def _inputs(case, source, gpu):
    """Require the very same surface targets, motor pose and successful one-world lift."""
    result = read(source / "result.json")
    job = result["job"]
    if (
        (job["case"], job["fingers"], job["arm"]) != (case.name, case.n, "G")
        or result["row"]["placed"] is not True
        or digest(source / "result.json") != case.report["position_result_sha256"]
    ):
        raise ValueError("Expected a verified G placement for this hand")
    for name, prepared, key in (
        ("pose.npz", "pose.npz", "pose_result_sha256"),
        ("after.npz", "targets.npz", "stage1_sha256"),
    ):
        expected = result["files"][name]
        if (
            case.report[key] != expected
            or digest(source / name) != expected
            or digest(case.folder / prepared) != expected
        ):
            raise ValueError(f"Changed G replay input {name}")
    with np.load(source / "pose.npz", allow_pickle=False) as data:
        pose = dict(data)
    if (
        str(pose["targets_sha256"]) != case.report["stage1_sha256"]
        or not np.array_equal(pose["reference_pose"], case.pose)
        or not np.array_equal(pose["finger_names"], case.targets["finger_names"])
    ):
        raise ValueError("G pose and DOTs disagree")

    summary = read(gpu / "summary.json")
    if (
        case.loads.shape != (1, case.n)
        or len(summary["trials"]) != 1
        or summary["trials"][0]["success"] is not True
        or summary["trials"][0]["lift_command_started"] is not True
        or summary["normal_damping"] != "lift"
        or summary["timestep_s"] != 0.002
        or summary["object_mass_kg"] != case.report["object_mass_kg"]
        or not np.isclose(summary["weight_n"], case.report["weight_n"], rtol=1e-7, atol=0)
    ):
        raise ValueError("Hand replay requires one successful measured G DOT lift")
    trial, episode = _gpu_reference(case, gpu, 0)
    return pose, trial, episode


def _clear(fitter, initial):
    """Check a sampled approach pose, allowing pad contact only after the open start."""
    geo = fitter.geo
    joint, coupled = limits(geo, fitter.joints)
    if joint > HINGE_TOLERANCE_RAD or not coupled:
        return False
    for c in geo.d.contact:
        a, b = c.geom
        if a not in geo.robot and b not in geo.robot:
            continue
        pad = (a in geo.pads and b in geo.part_set) or (b in geo.pads and a in geo.part_set)
        if c.dist < -(GAP if pad else INTERFERENCE):
            return False
    return not initial or geo.distances()[0].min() > 0.00015


def _approach(fitter, wrist, controls):
    """Optimize only opening and starting height with J's gap objective and bounds."""
    geo = fitter.geo
    closed = (controls - geo.lo) / geo.span
    cols = [2, *range(6, 6 + len(closed))]

    def place(u, fraction):
        pose = wrist.copy()
        pose[2, 3] += (1.0 - fraction) * LENGTH * u[0]
        geo.place(pose, (1.0 - fraction) * u[1:] + fraction * closed, np.zeros(3))
        return pose

    def cost(u):
        values = [np.r_[u[0] * 3, (u[1:] - closed) * 4]]
        jac = [np.diag(np.r_[3, np.full(len(closed), 4)])]
        for fraction in PATH:
            place(u, fraction)
            gap, excess, dg, de = geo.distances()
            delta = gap - OPEN_GAP * (1.0 - fraction)
            scale = np.where(delta < 0.0, 3000.0, 500.0)
            values.extend([delta * scale, excess * 10000])
            jac.extend(
                [(1.0 - fraction) * scale[:, None] * dg[:, cols], (1.0 - fraction) * de[:, cols] * 10000]
            )
            if fraction == 0:
                values.extend([np.minimum(gap - 0.0005, 0) * 40000, excess * 40000])
                jac.extend([(gap < 0.0005)[:, None] * dg[:, cols] * 40000, de[:, cols] * 40000])
        return np.concatenate(values), np.vstack(jac)

    upper = np.r_[MAX_START_HEIGHT / LENGTH, np.ones_like(closed)]
    u = _minimize(cost, np.r_[0.0, closed], np.zeros_like(upper), upper, 40).x
    neutral = np.clip(-geo.lo / geo.span, 0, 1)
    room = upper[0] - u[0]
    # Rank the same aperture/height grid as J by distance to the opening optimum.
    steps = [
        np.r_[h, a * (neutral - u[1:])]
        for a in (0.0, 0.05, 0.15, 0.35, 0.65, 1.0)
        for h in [*np.arange(0.0, room, 0.002 / LENGTH), room]
    ]
    for step in sorted(steps, key=np.linalg.norm):
        opened = u + step
        start = place(opened, 0)
        if not _clear(fitter, initial=True):
            continue
        # Screen the interior of the commanded interpolation. Dynamic contact and
        # the actual closing motion are still evaluated by the native controller.
        for fraction in np.arange(1, 16) / 16:
            place(opened, fraction)
            if not _clear(fitter, initial=False):
                break
        else:
            return start, geo.lo + opened[1:] * geo.span
    return None


def _fit(case, model, binding, pose):
    targets = case.targets
    wrist, controls = pose["wrist"], pose["controls"]
    if (
        str(targets["model_sha256"]) != binding.hand.entry["source"]["model_sha256"]
        or str(targets["hand"]) != binding.hand.name
        or not np.array_equal(targets["finger_names"], binding.finger_names)
        or not np.array_equal(pose["joint_names"], binding.hand.joint_names)
    ):
        raise ValueError("G replay hand or joint order changed")
    fitter = Fitter(model, case.demo, binding)
    check = fitter.check(targets["point_object"], targets["normal_object"], wrist, controls)
    if not check["passed"] or not np.allclose(
        pose["joint_positions"], check["joint_positions"], rtol=0, atol=1e-9
    ):
        raise ValueError("G closed pose failed revalidation")
    # Use the same marker error and signed pad gap as J for diagnostics.
    error = np.linalg.norm(fitter.geo.tips()[0] - case.demo.world(targets["point_object"]), axis=1)
    gap = np.asarray(check["gap_mm"]) * 0.001
    opening = _approach(fitter, wrist, controls)
    if opening is None:
        return None
    start, opened = opening
    return Fit(wrist, controls, opened, start, error, gap)


def _reference(case, root, gpu, pose, trial, episode):
    folder = root / case.name / f"{case.n}f"
    folder.mkdir(parents=True)
    if case.n == 2:
        _linkage(root, case.report["linkage_sha256"])
    scene = copyfile(case.xml, folder / "scene.xml")
    model = mujoco.MjModel.from_xml_path(str(scene))
    if fingerprint(model) != case.fingerprint or not np.isclose(
        model.body("object").mass[0], case.report["object_mass_kg"], rtol=1e-8, atol=0
    ):
        raise ValueError("Changed physical object in G hand replay")
    fit = _fit(case, model, get_hand(case.n, root), pose)
    if fit is None:
        return None
    save_npz(folder / "fit.npz", vars(fit))
    targets = dict(case.targets, trajectory_sha256=digest(folder / "fit.npz"))
    save_npz(folder / "targets.npz", targets)
    for key in (
        "hand",
        "finger_names",
        "geometry_sha256",
        "model_sha256",
        "point_object",
        "normal_object",
        "trajectory_sha256",
        "triangle_id",
        "barycentric",
        "source_frame_ids_per_finger",
    ):
        episode[key] = targets[key]
    save_npz(folder / "dot/episode.npz", episode)
    summary = dict(
        trial,
        reference="dot_success",
        reference_backend="gpu",
        reference_trial=0,
        reference_source=str(gpu),
        reference_targets_sha256=digest(case.folder / "targets.npz"),
        source_pose_sha256=case.report["pose_result_sha256"],
        physical_object_sha256=case.fingerprint,
        position_result_sha256=case.report["position_result_sha256"],
        object_mass_kg=case.report["object_mass_kg"],
        weight_n=case.report["weight_n"],
        initial_probe_outward_offsets_m=case.offsets.tolist(),
        scene=str(scene),
        case=str(folder),
        scene_sha256=digest(scene),
        targets_sha256=digest(folder / "targets.npz"),
        controller=dict(trial["controller"], mesh_normal_force_targets_n=case.loads[0].tolist()),
        force_qp=case.report["force_qp"],
        fit_max_mm=float(1000 * fit.error.max()),
    )
    checkpoint(folder / "dot/summary.json", summary)
    return replace(case, root=root, selected=0, targets=targets, report=summary)


def replay(case: PilotCase, source: Path, gpu: Path, work: Path) -> dict:
    """Run the native 8-substep, alpha=0.25 controller only for a measured DOT success."""
    source, gpu, work = Path(source).resolve(), Path(gpu).resolve(), _output(case, work)
    if work.is_relative_to(source) or work.is_relative_to(gpu) or any(work.iterdir()):
        raise ValueError("Use a new empty hand directory separate from the saved inputs")
    pose, trial, episode = _inputs(case, source, gpu)
    try:
        replay_case = _reference(case, work / "reference", gpu, pose, trial, episode)
        if replay_case is None:
            return {
                "hand_status": "no_clear_start",
                "hand_cpu": False,
                "hand_cpu_strict": False,
                "hand_reference": None,
                "hand_cpu_hold_s": None,
                "hand_peak_cm": None,
                "hand_cpu_cm": None,
                "hand_reach_3": None,
                "hand_reach_5": None,
                "hand_reach_8": None,
                "pre_count": None,
                "missing_at_lift": None,
                "missing_pre": None,
                "hand_up_ratio": None,
                "force_rmse_n": None,
                "moment_rmse_nm": None,
                "hand_fit_max_mm": None,
                "hand_trace": None,
            }
        row = run_hand(replay_case, work / "hand")
        native = work / "hand" / row["trace"]
        m = metrics.measure(replay_case.folder / "fit.npz", native, case.report["weight_n"])
        if row["reference"] != "dot_success" or row["physical_success"] != m["success"]:
            raise ValueError("Inconsistent measured hand replay")
        return {
            "hand_status": "evaluated",
            "hand_cpu": m["success"],
            "hand_cpu_strict": row["strict_success"],
            "hand_reference": row["reference"],
            "hand_cpu_hold_s": m["final_hold_s"],
            "hand_peak_cm": m["peak_cm"],
            "hand_cpu_cm": row["final_cm"],
            "hand_reach_3": m["reach_3"],
            "hand_reach_5": m["reach_5"],
            "hand_reach_8": m["reach_8"],
            "pre_count": m["pre_count"],
            "missing_at_lift": m["pre_count"] < case.n,
            "missing_pre": m["missing_pre"],
            "hand_up_ratio": m["up_ratio"],
            "force_rmse_n": m["force_rmse_n"],
            "moment_rmse_nm": m["moment_rmse_nm"],
            "hand_fit_max_mm": m["fit_max_mm"],
            "hand_trace": str(native.relative_to(work)),
        }
    finally:
        get_hand.cache_clear()
