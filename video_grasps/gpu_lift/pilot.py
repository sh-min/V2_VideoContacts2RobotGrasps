"""Read the frozen timestep pilot and replay identical inputs on either backend."""

import json
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from io import StringIO
from pathlib import Path

import numpy as np

from ..compare import torque
from ..compare.inputs import HANDS, Demo
from ..compare.prepare import CASES
from ..files import digest
from ..stage05_lift import LiftCriteria, normal_lift


@dataclass(frozen=True)
class PilotCase:
    root: Path
    name: str
    n: int
    demo: Demo
    targets: dict
    loads: np.ndarray
    selected: int | None
    report: dict

    @property
    def folder(self):
        return self.root / self.name / f"{self.n}f"

    @property
    def xml(self):
        return self.folder / "scene.xml"

    @property
    def vertices(self):
        return self.demo.vertices

    @property
    def pose(self):
        return self.demo.pose

    @property
    def fingerprint(self):
        return self.report["physical_object_sha256"]

    @property
    def offsets(self):
        return np.asarray(self.report["initial_probe_outward_offsets_m"], dtype=float)


def load_case(root: Path, name: str, n: int) -> PilotCase:
    """Pin the archived trial order, including failed loads and failed DOT lifts."""
    if name not in CASES or n not in HANDS:
        raise ValueError(f"Unknown timestep pilot {name}/{n}f")
    root = Path(root).resolve()
    folder = root / name / f"{n}f"
    report = json.loads((folder / "dot/summary.json").read_text())
    search = json.loads((folder / "search.json").read_text())
    demo = Demo(name)
    with np.load(folder / "targets.npz", allow_pickle=False) as archive:
        targets = dict(archive)
    if (
        report["scene_sha256"] != digest(folder / "scene.xml")
        or report["targets_sha256"] != digest(folder / "targets.npz")
        or str(targets["trajectory_sha256"]) != digest(folder / "fit.npz")
        or report["initial_pose_sha256"] != demo.hashes["settled_pose.npy"]
        or str(targets["geometry_sha256"]) != demo.hashes["geometry.npz"]
        or str(targets["haco_sha256"]) != demo.hashes["haco_reference.npz"]
    ):
        raise ValueError(f"Changed pilot inputs in {folder}")
    loads = np.array([trial["command_n"] for trial in search["trials"]], dtype=float)
    selected = search["selected"]
    if (
        loads.shape != (len(loads), n)
        or not np.isfinite(loads).all()
        or (loads <= 0).any()
        or type(selected) is not int
        or not 0 <= selected < len(loads)
    ):
        raise ValueError(f"Invalid load trials in {folder}")
    controller = asdict(normal_lift.Settings())
    del controller["preload_n"]
    controller["mesh_normal_force_targets_n"] = loads[selected].tolist()
    if (
        report["controller"] != controller
        or report["criteria"] != asdict(LiftCriteria())
        or report["timestep_s"] != 0.002
        or report["start_mode"] != "at_targets"
        or report["hand"] != HANDS[n]
        or report["hand"] != str(targets["hand"])
        or report["finger_names"] != targets["finger_names"].tolist()
        or report["result"] != search["trials"][selected]["result"]
    ):
        raise ValueError(f"Unpaired controller, hand or selected trial in {folder}")
    with np.load(folder / "dot/episode.npz", allow_pickle=False) as trace:
        for key in (
            "hand",
            "finger_names",
            "model_sha256",
            "geometry_sha256",
            "trajectory_sha256",
            "point_object",
            "normal_object",
        ):
            if not np.array_equal(trace[key], targets[key]):
                raise ValueError(f"Unpaired DOT trace field {key} in {folder}")
        if (
            bool(trace["dot_success"]) != report["success"]
            or str(trace["physical_object_sha256"]) != report["physical_object_sha256"]
            or not np.array_equal(trace["initial_object_pose_world"], demo.pose)
        ):
            raise ValueError(f"Changed DOT trace or initial pose in {folder}")
    return PilotCase(root, name, n, demo, targets, loads, selected, report)


def _output(case, out):
    path = Path(out).resolve()
    if path.is_relative_to(case.root) or path.is_relative_to(case.demo.folder.resolve()):
        raise ValueError("Benchmark outputs must be outside the frozen input directories")
    return path


def run_cpu(case: PilotCase, index: int, out: Path, *, normal_damping="absolute") -> dict:
    """Write one native DOT rollout in a new directory, preserving the source trace."""
    if not 0 <= index < len(case.loads):
        raise IndexError(index)
    out = _output(case, out)
    with redirect_stdout(StringIO()):
        normal_lift.run_prepared(
            case.folder,
            case.demo.folder,
            case.demo.pose_path,
            out.parent,
            False,
            (case.xml, case.targets, case.vertices, case.fingerprint),
            out,
            normal_force_targets_n=case.loads[index],
            probe_alignment_m=0.002,
            normal_damping=normal_damping,
        )
    return json.loads((out / "summary.json").read_text())


def run_hand(case: PilotCase, out: Path) -> dict:
    """Use the same saved DOT forces on both backends, even for a failed DOT lift."""
    if case.selected is None:
        raise ValueError("Hand replay requires the pilot's archived DOT trace")
    out = _output(case, out)
    task = (case.root, out, case.name, case.n, 8, 0.52, torque.MODES)
    # run_pair reads from case.root and exclusively creates its trial directory under out.
    (row,) = torque.run_pair(task, alphas=(0.25,), demo=case.demo)
    return row
