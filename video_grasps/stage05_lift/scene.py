"""Force-limited XYZ fingertip probes in the native tabletop object's collision scene."""
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from grasp_retargeting.mesh_geometry import homogeneous


class DotScene:
    def __init__(self, scene_xml, *, radius_m, mass_kg, force_limit_n, friction, torsion_m=0.):
        path = Path(scene_xml).resolve()
        src = ET.parse(path).getroot()
        mu = np.asarray(friction, dtype=float)
        if not np.isfinite(torsion_m) or torsion_m < 0.:
            raise ValueError('Expected a nonnegative torsional friction coefficient in metres')
        if (mu.ndim != 1 or not 2 <= len(mu) <= 5 or not np.isfinite(mu).all() or (mu < 0).any()
                or not np.isfinite([radius_m, mass_kg, force_limit_n]).all() or min(radius_m, mass_kg, force_limit_n) <= 0):
            raise ValueError("Expected a positive radius, probe mass and force limit, and sliding friction per digit")
        obj = src.find("./worldbody/body[@name='object']")
        table = src.find("./worldbody/geom[@name='support_surface']")
        if (obj is None or obj.find("freejoint[@name='object_free']") is None or table is None
                or table.get("type") != "plane" or obj.find("geom[@name='object_collision']") is None):
            raise ValueError("Expected a native tabletop scene with a free object")
        root = ET.Element("mujoco", model="dot_lift")
        compiler = src.find("compiler")
        if compiler is not None:
            root.append(compiler)
        opt = src.find("option")
        if opt is not None:
            root.append(opt)
        assets = ET.SubElement(root, "asset")
        for name in sorted({g.attrib["mesh"] for g in obj.iter("geom") if "mesh" in g.attrib}):
            mesh = src.find(f"./asset/mesh[@name='{name}']")
            if mesh is None:
                raise ValueError(f"Missing object mesh {name}")
            if "file" in mesh.attrib:
                folder = compiler.get("meshdir", compiler.get("assetdir", "")) if compiler is not None else ""
                mesh.set("file", str((path.parent / folder / mesh.attrib["file"]).resolve()))
            assets.append(mesh)
        world = ET.SubElement(root, "worldbody")
        world.extend([obj, table])
        contact = ET.SubElement(root, "contact")
        parts = [g.get('name') for g in obj.findall('geom')
                 if g.get('name', '') == 'object_collision' or g.get('name', '').startswith('object_collision_')]
        for pair in src.findall("./contact/pair"):
            if any({pair.get("geom1"), pair.get("geom2")} == {part, "support_surface"} for part in parts):
                contact.append(pair)
        actuators = ET.SubElement(root, "actuator")
        for i, coefficient in enumerate(mu):
            tip = f"tip_{i}"
            body = ET.SubElement(world, "body", name=tip)
            for axis, direction in zip("xyz", ("1 0 0", "0 1 0", "0 0 1")):
                joint = f"{tip}_{axis}"
                ET.SubElement(body, "joint", name=joint, type="slide", axis=direction, limited="false")
                ET.SubElement(actuators, "motor", name=joint, joint=joint, ctrllimited="true",
                              ctrlrange=f"{-force_limit_n} {force_limit_n}")
            ET.SubElement(body, "geom", name=tip, type="sphere", size=str(radius_m), mass=str(mass_kg),
                          condim="3", friction=f"{coefficient} 0 0", solref=".008 1", solimp=".9 .95 .001 .5 2")
            for part in parts:
                ET.SubElement(contact, "pair", geom1=part, geom2=tip, condim="4" if torsion_m else "3",
                              friction=f"{coefficient} {coefficient} {torsion_m} 0 0",
                              solref=".008 1", solimp=".9 .95 .001 .5 2", margin="0", gap="0")
        self.model = model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.count, self.force_limit_n = len(mu), force_limit_n
        self.q = np.array([[model.joint(f"tip_{i}_{axis}").qposadr[0] for axis in "xyz"] for i in range(len(mu))])
        self.data = mujoco.MjData(model)

    def reset(self, object_pose_world, probe_centers_world):
        pose = homogeneous(object_pose_world)
        centers = np.asarray(probe_centers_world, dtype=float)
        if centers.shape != (self.count, 3) or not np.isfinite(centers).all():
            raise ValueError("One initial physical center is required per probe")
        mujoco.mj_resetData(self.model, self.data)
        obj = self.model.joint("object_free").qposadr[0]
        self.data.qpos[obj:obj + 3] = pose[:3, 3]
        mujoco.mju_mat2Quat(self.data.qpos[obj + 3:obj + 7], np.ascontiguousarray(pose[:3, :3]).ravel())
        self.data.qpos[self.q] = centers
        mujoco.mj_forward(self.model, self.data)

    def step(self, forces_world_n):
        force = np.asarray(forces_world_n, dtype=float)
        if force.shape != (self.count, 3) or not np.isfinite(force).all():
            raise ValueError("Expected one finite motor force vector per probe")
        scale = np.minimum(1., self.force_limit_n / np.maximum(np.linalg.norm(force, axis=1), 1e-12))
        self.data.ctrl[:] = (force * scale[:, None]).ravel()
        mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
