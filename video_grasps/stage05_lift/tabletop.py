"""Prepare the shared free-object tabletop scene from a Stage 1 conversion."""
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import trimesh
from grasp_retargeting.native_hands import prepared_entry

from ..kinematics import verify_native_dimensions


def _numbers(values):
    return " ".join(format(x, ".12g") for x in np.ravel(values))


def _native_xml(entry):
    path = Path(entry["mjcf_path"])
    root = ET.parse(path).getroot()
    if root.findall(".//include") or root.findall(".//attach"):
        raise ValueError("Expected a self-contained pinned hand model")
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    for asset in root.findall("./asset/*[@file]"):
        folder = compiler.get(f"{asset.tag}dir", compiler.get("assetdir", ""))
        asset.set("file", str((path.parent / folder / asset.attrib["file"]).resolve()))
    for attr in ("assetdir", "meshdir", "texturedir"):
        compiler.attrib.pop(attr, None)
    compiler.set("fusestatic", "false")
    for keys in root.findall("keyframe"):
        root.remove(keys)
    return root


def prepare_tabletop(run, output, *, object_mass_kg, object_friction, support_friction, table_z_m, timestep_s):
    """Write scene.xml for the original hand with native actuators, a convex object collider and a horizontal table.

    Each friction triple is the MuJoCo sliding, torsional and rolling coefficient.
    The explicit object/table pair uses the supplied support coefficients.
    """
    run, output = Path(run), Path(output)
    mus = np.asarray([object_friction, support_friction], dtype=float)
    if (mus.shape != (2, 3) or not np.isfinite(mus).all() or np.any(mus < 0.)
            or not np.isfinite([object_mass_kg, table_z_m, timestep_s]).all() or min(object_mass_kg, timestep_s) <= 0):
        raise ValueError("Expected finite tabletop parameters, positive mass and timestep, and two friction triples")
    with np.load(run / "trajectory.npz", allow_pickle=False) as traj:
        entry = prepared_entry(str(traj["embodiment"]))
        recorded = json.loads((run / "native_model.json").read_text())
        fields = ("repository", "revision", "model_file", "model_sha256")
        if "assets_sha256" in recorded["source"]:
            fields += ("assets_sha256",)
        if (recorded["id"] != entry["id"] or any(recorded["source"][k] != entry["source"][k] for k in fields)
                or str(traj["source_revision"]) != entry["source"]["revision"]):
            raise ValueError("The tabletop must use the hand model from the original conversion")
    with np.load(run / "geometry.npz", allow_pickle=False) as geometry:
        vertices, faces = geometry["object_vertices"], geometry["object_faces"]
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4 or not np.isfinite(vertices).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or faces.dtype.kind not in "iu"
            or np.any(faces < 0) or np.any(faces >= len(vertices))):
        raise ValueError("Expected the video object's vertices in metres and original triangular faces")
    return write_tabletop(entry, vertices, faces, output, object_mass_kg=object_mass_kg,
                          friction=mus, table_z_m=table_z_m, timestep_s=timestep_s)


def write_tabletop(entry, vertices, faces, output, *, object_mass_kg, friction, table_z_m, timestep_s, impratio=None):
    """Compose a verified hand and object, including hands without a Stage 1 trajectory."""
    mus = np.asarray(friction, dtype=float)
    surface = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    root = _native_xml(entry)
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.attrib.update(timestep=str(timestep_s), gravity="0 0 -9.81", integrator="implicitfast", cone="elliptic",
                         iterations="60")
    if impratio is not None:
        option.set("impratio", str(impratio))
    world = root.find("worldbody")
    bodies = list(world.findall("body"))
    wrist = ET.SubElement(world, "body", name="robot_root")
    ET.SubElement(wrist, "freejoint", name="robot_free")
    ET.SubElement(wrist, "inertial", pos="0 0 0", mass=".01", diaginertia=".00001 .00001 .00001")
    for body in bodies:
        world.remove(body)
        wrist.append(body)
    for body in wrist.iter("body"):
        body.set("gravcomp", "1")
    assets = root.find("asset")
    if assets is None:
        assets = ET.SubElement(root, "asset")
    for name, mesh in (("object_surface", surface), ("object_hull", surface.convex_hull)):
        ET.SubElement(assets, "mesh", name=name, vertex=_numbers(mesh.vertices), face=_numbers(mesh.faces))
    obj = ET.SubElement(world, "body", name="object", pos=_numbers([0., 0., table_z_m - vertices[:, 2].min()]))
    ET.SubElement(obj, "freejoint", name="object_free")
    contact = dict(contype="1", conaffinity="1", solref=".008 1", solimp=".9 .95 .001 .5 2",
                   margin="0", gap="0", solmix="1", priority="0")
    ET.SubElement(obj, "geom", name="object_collision", type="mesh", mesh="object_hull", mass=str(object_mass_kg),
                  group="3", rgba="1 1 1 0", friction=_numbers(mus[0]), condim="4", **contact)
    ET.SubElement(obj, "geom", name="object_visual", type="mesh", mesh="object_surface", mass="0", group="1",
                  contype="0", conaffinity="0", rgba=".7 .7 .7 1")
    ET.SubElement(world, "geom", name="support_surface", type="plane", pos=_numbers([0., 0., table_z_m]),
                  size="1 1 .1", rgba=".91 .91 .89 1", friction=_numbers(mus[1]), condim="3", **contact)
    pairs = root.find("contact")
    if pairs is None:
        pairs = ET.SubElement(root, "contact")
    slide, torsion, roll = mus[1]
    ET.SubElement(pairs, "pair", geom1="object_collision", geom2="support_surface", condim="6",
                  friction=_numbers([slide, slide, torsion, roll, roll]), solref=contact["solref"],
                  solimp=contact["solimp"], margin="0", gap="0")
    ET.indent(root)
    xml = ET.tostring(root, encoding="unicode")
    verify_native_dimensions(mujoco.MjModel.from_xml_string(xml), entry)
    output.mkdir(parents=True, exist_ok=True)
    scene_path = output / "scene.xml"
    with scene_path.open("x", encoding="utf8") as stream:
        try:
            stream.write(xml + "\n")
        except BaseException:
            scene_path.unlink(missing_ok=True)
            raise
    return scene_path
