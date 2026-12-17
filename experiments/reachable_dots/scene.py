"""Read the measured I scene and regenerate D observations from the original video."""

from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np

from experiments.dot_reachability.models import CALIBRATION, check_joints, check_wonik
from video_grasps.compare import decomposition
from video_grasps.compare.full import read
from video_grasps.compare.inputs import Demo
from video_grasps.compare.placement import DotPlacement
from video_grasps.compare.prepare import ROOT
from video_grasps.compare.torque import get_hand
from video_grasps.contact_position.collision import read_solids
from video_grasps.files import digest
from video_grasps.gpu_lift import mass
from video_grasps.hull_abcd import geometry
from video_grasps.initialization import settling
from video_grasps.stage02_fingertips import PadBinding
from video_grasps.stage06_robot_hand.measurements import native_contact_layout


@dataclass(frozen=True)
class Scene:
    demo: Demo
    binding: PadBinding
    model: mj.MjModel
    placement: DotPlacement
    sites: dict
    item: dict
    audit: dict
    xml: Path
    parts: list[tuple[np.ndarray, np.ndarray]]


def _recording(folder, item, source_sha):
    """Load in the original material frame before applying the CoACD support shift."""
    path = folder / "source.json"
    meta = read(path)
    raw = Path(meta["recording"])
    if (
        digest(path) != source_sha
        or any(meta[k] != v for k, v in item.items())
        or meta["pose_kind"] != "recorded_orientation"
        or digest(raw / "initial_object_pose_world.npy") != meta["initial_sha256"]
    ):
        raise ValueError(f"Changed recording manifest for {item['case']}")
    demo = Demo.from_recording(raw, folder / "reference_pose.npy", item["episode"])
    if demo.hashes != meta["files"]:
        raise ValueError(f"Changed video observations or initial pose for {item['case']}")
    demo.source_sha256 = source_sha
    return demo


def _align(demo, model, pose_path, support):
    """Only the world height may differ from D. Keep the original mesh-local observations."""
    shift = support["table_shift_m"]
    expected = demo.pose.copy()
    expected[2, 3] += shift
    pose = np.load(pose_path, allow_pickle=False)
    if (
        digest(pose_path) != support["pose_sha256"]
        or not np.allclose(pose, expected, atol=1e-10, rtol=0)
        or abs(settling.bottom(settling.collision_vertices(model), pose)) > 1e-8
    ):
        raise ValueError("Inconsistent compound support pose")
    # origin and rotation are views of demo.pose.
    demo.pose[:] = pose
    demo.center[2] += shift
    demo.pose_path = pose_path
    demo.hashes[pose_path.name] = support["pose_sha256"]
    demo.support = support


def _archive(source, job, n):
    """Use archive identity and physical metadata only, ignoring all outcome and IK fields."""
    name = job["item"]["case"]
    key = Path(name) / f"{n}f"
    sites = source / "sites"
    path = sites / "pairs" / key / "result.json"
    manifest = read(sites / "completed.json")
    saved = read(path)
    row = read(source / "I/pairs" / key.with_suffix(".json"))
    batch = Path(row["traces"]).parts[0]
    if (
        row["arm"] != "I"
        or row["case"] != name
        or row["fingers"] != n
        or not batch.startswith("batch_")
        or Path(row["traces"]) != Path(batch) / "traces" / key
        or manifest["config"] != digest(sites / "config.json")
        or saved["config_sha256"] != manifest["config"]
        or digest(path) != manifest["pairs"][str(key)]
        or row["position_result_sha256"] != manifest["pairs"][str(key)]
        or saved["source_sha256"] != job["stage1_source_sha256"]
    ):
        raise ValueError(f"Changed source archive for {key}")
    folder = source / "I" / batch / "_prepared" / key
    support = read(folder.parent / "support.json")
    kg = mass.load_masses(ROOT / mass.CATALOG)[job["item"]["object"]]
    if (
        kg is None
        or row["object_mass_kg"] != kg
        or not np.isclose(support["object_mass_kg"], kg, rtol=1e-8, atol=1e-12)
        or support["source_sha256"] != saved["source_sha256"]
        or support["parts_sha256"] != saved["parts_sha256"]
        or support["physical_object_sha256"] != row["physical_sha256"]
        or any(support[k] != row[k] for k in ("pose_sha256", "parts_sha256", "table_shift_m"))
        or digest(saved["archive"]) != saved["parts_sha256"]
    ):
        raise ValueError(f"Changed measured mass or collision archive for {key}")
    return saved, folder, support


def load_scene(source, name, n, config) -> Scene:
    """Rebuild the screened material-site pool without using any preselected DOTs."""
    source = Path(source)
    jobs = [job for job in config["jobs"] if job["item"]["case"] == name]
    if (
        len(jobs) != 1
        or n not in jobs[0]["hands"]
        or Path(name).is_absolute()
        or len(Path(name).parts) != 2
        or ".." in Path(name).parts
        or config["methods"]["D"] != ["mesh", "mesh", "fine"]
    ):
        raise ValueError("Expected a D mesh recording and a matching native hand")
    job = jobs[0]
    item = job["item"]
    saved, folder, support = _archive(source, job, n)
    demo = _recording(source / "sites/inputs" / name, item, saved["source_sha256"])
    material_pose_sha = demo.hashes["reference_pose.npy"]

    if n == 2 and digest(CALIBRATION / "native_linkage_table.npz") != config["linkage_sha256"]:
        raise ValueError("Changed Robotiq linkage table")
    wonik = check_wonik() if n == 3 else None
    binding = get_hand(n, CALIBRATION)
    xml = folder / "scene.xml"
    model = mj.MjModel.from_xml_path(str(xml))
    check_joints(binding.hand.model, model, binding.hand.joint_names)
    native_contact_layout(model, binding)
    if (
        binding.hand.name != saved["row"]["hand"]
        or settling.fingerprint(model) != support["physical_object_sha256"]
    ):
        raise ValueError(f"Changed native hand or measured scene for {name} {n}f")
    _align(demo, model, folder.parent / "reference_pose.npy", support)
    placement = DotPlacement(xml, demo, check_surface_gap=True)
    parts, audit = read_solids(Path(saved["archive"]))
    if (
        len(parts) != saved["row"]["parts"]
        or settling.fingerprint(placement._model) != support["physical_object_sha256"]
    ):
        raise ValueError("Different object geometry in native and sphere scenes")

    # D uses MANO projected onto the material mesh, soft HaCO evidence and mesh
    # normals. The measured mass and aligned table are shared by scoring and IK.
    decomposition.material_observations(demo)
    raw = geometry.samples(demo, config["samples"])
    sites = geometry.checked_sites(demo, raw, "mesh", parts, placement)
    audit.update(
        support,
        archive=saved["archive"],
        scene_sha256=digest(xml),
        material_pose_sha256=material_pose_sha,
        geometry_sha256=demo.hashes["geometry.npz"],
        haco_sha256=demo.hashes["haco_reference.npz"],
        model_sha256=binding.hand.entry["source"]["model_sha256"],
        mass_sha256=mass.SHA256,
        linkage_sha256=config["linkage_sha256"],
        wonik=wonik,
    )
    return Scene(demo, binding, model, placement, sites, item, audit, xml, parts)
