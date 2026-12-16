"""Small mesh squeeze for CUDA installation and paired-control checks."""

from itertools import product
from types import SimpleNamespace

import mujoco
import numpy as np

from ..files import save_npz
from ..stage05_lift.episode import object_fingerprint


def cube(folder):
    """Construct a self-contained 40 mm box with a pair of opposing contact sites."""
    folder.mkdir(parents=True)
    vertices = np.array(list(product((-0.02, 0.02), repeat=3)))
    vertex = " ".join(map(str, vertices.ravel()))
    xml = folder / "scene.xml"
    xml.write_text(f"""<mujoco>
  <option cone="elliptic" impratio="10" timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" iterations="60"/>
  <asset><mesh name="cube" vertex="{vertex}"/></asset>
  <worldbody>
    <body name="object" pos="0 0 .02">
      <freejoint name="object_free"/>
      <geom name="object_collision" type="mesh" mesh="cube" mass=".12" condim="4" friction=".8 .005 .0001"/>
    </body>
    <geom name="support_surface" type="plane" size="1 1 .1"/>
  </worldbody>
  <contact><pair geom1="object_collision" geom2="support_surface" condim="6" friction=".8 .8 .005 .0001 .0001"/></contact>
</mujoco>""")
    model = mujoco.MjModel.from_xml_path(str(xml))
    fingerprint = object_fingerprint(
        model, model.geom("object_collision").id, model.geom("support_surface").id
    )
    pose = np.eye(4)
    pose[2, 3] = 0.02
    path = folder / "pose.npy"
    np.save(path, pose)
    normals = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    targets = {
        "hand": np.array("synthetic"),
        "finger_names": np.array(["left", "right"]),
        "source_frame_ids_per_finger": np.array([0, 0]),
        "point_object": 0.02 * normals,
        "normal_object": normals,
        "triangle_id": np.arange(2),
        "barycentric": np.eye(3)[:2],
        "geometry_sha256": np.array("cube"),
        "model_sha256": np.array("cube"),
        "selection_sha256": np.array("cube"),
    }
    save_npz(folder / "targets.npz", targets)
    return SimpleNamespace(
        selected=None,
        root=folder,
        folder=folder,
        xml=xml,
        targets=targets,
        n=2,
        name="cube",
        vertices=vertices,
        fingerprint=fingerprint,
        pose=pose,
        offsets=np.zeros(2),
        loads=np.array([[0.02, 0.02], [2.1, 2.1]]),
        demo=SimpleNamespace(folder=folder, pose_path=path),
    )
