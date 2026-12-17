"""Regression coverage for compound DOT collisions and GPU capacity limits."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import trimesh

from video_grasps.compare.decomposition import compound_scene
from video_grasps.files import digest
from video_grasps.gpu_lift.synthetic import cube
from video_grasps.stage05_lift.episode import object_fingerprint


def split_cube(path):
    """Tile the same 40 mm cube with 128 solids while keeping a single rigid body."""
    case = cube(path)
    tree = ET.parse(case.xml)
    asset = tree.find("asset")
    mesh = asset.find("mesh")
    ET.SubElement(asset, "mesh", dict(mesh.attrib, name="object_hull"))
    body = tree.find("./worldbody/body")
    body.find("geom").set("mesh", "object_hull")
    ET.SubElement(
        body, "geom", name="object_visual", type="mesh", mesh="cube", mass="0", contype="0", conaffinity="0"
    )
    tree.write(case.xml, encoding="unicode")
    model = mujoco.MjModel.from_xml_path(str(case.xml))
    grid = np.array([2, 2, 32])
    tile = trimesh.convex.convex_hull(case.vertices / grid)
    parts = []
    for index in np.ndindex(*grid):
        offset = -0.02 + (2 * np.asarray(index) + 1) * 0.02 / grid
        parts.append((tile.vertices + offset, tile.faces))
    model = compound_scene(case.xml, model, parts)
    case.fingerprint = object_fingerprint(
        model, model.geom("object_collision").id, model.geom("support_surface").id
    )

    # All five probes contact pieces other than object_collision, the first tile.
    normals = np.array([[-1, 0, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=float)
    points = normals * 0.02
    points[:, 2] = 0.00062
    points[:3, 1] = [0.005, 0.012, -0.012]
    points[3:, 0] = 0.005
    case.n = 5
    case.targets.update(
        point_object=points,
        normal_object=normals,
        finger_names=np.array(list("abcde")),
        source_frame_ids_per_finger=np.zeros(5, dtype=int),
        triangle_id=np.arange(5),
        barycentric=np.tile([1.0, 0.0, 0.0], (5, 1)),
    )
    np.savez(path / "targets.npz", **case.targets)
    case.report = {"position_result_sha256": "synthetic"}
    case.offsets = np.zeros(5)
    case.loads = np.tile([2.0, 1.0, 1.0, 1.0, 1.0], (7, 1))
    case.loads[1::2] *= 0.01  # Alternate strong and weak grips to detect cross-world leakage.
    return case


@unittest.skipUnless(find_spec("mujoco_warp") and find_spec("warp"), "Optional CUDA installation")
class MultipartDotTest(unittest.TestCase):
    def test_capacity_includes_plane_manifolds_and_all_probe_pairs(self):
        from video_grasps.gpu_lift.dot import _contact_capacity

        for cone, table, probe in (
            (mujoco.mjtCone.mjCONE_ELLIPTIC, 6, 3),
            (mujoco.mjtCone.mjCONE_PYRAMIDAL, 10, 4),
        ):
            for n in range(2, 6):
                self.assertEqual(_contact_capacity(1, n, cone), (48, 160))
                contacts, constraints = _contact_capacity(128, n, cone)
                plane = 128 * 4
                tips = 128 * n + n + n * (n - 1) // 2
                self.assertGreater(contacts, plane + tips)
                self.assertGreater(constraints, table * plane + probe * tips)

    def test_reset_checks_secondary_pieces(self):
        from video_grasps.gpu_lift.dot import prepare
        from video_grasps.stage05_lift.normal_lift import Settings

        with tempfile.TemporaryDirectory() as tmp:
            case = split_cube(Path(tmp) / "case")
            scene, _, kinds = prepare(case, Settings())
            self.assertEqual(kinds[scene.model.geom("object_visual").id], -3)
            self.assertEqual(np.count_nonzero(kinds == -2), 128)
            case.targets["point_object"][1, 0] -= 0.001
            with self.assertRaisesRegex(ValueError, "Probe 1 overlaps"):
                prepare(case, Settings())

    def test_seven_worlds_five_probes_all_parts(self):
        import warp as wp

        from video_grasps.gpu_lift.dot import run_gpu

        if not wp.is_cuda_available():
            self.skipTest("CUDA not available")
        with tempfile.TemporaryDirectory() as tmp:
            case = split_cube(Path(tmp) / "case")
            out = Path(tmp) / "result"
            summary = run_gpu(case, out, normal_damping="lift")
            self.assertEqual(summary["targets_sha256"], digest(case.folder / "targets.npz"))
            self.assertEqual(summary["batch_worlds"], 7)
            for j, trial in enumerate(summary["trials"]):
                self.assertEqual(trial["success"], j % 2 == 0)
            with np.load(out / "batch.npz") as z:
                self.assertEqual(z["matched"].shape, (7, 1301, 5))
                self.assertTrue(np.all(z["matched"][::2, -1] > 0.5))
                self.assertTrue(np.all(z["matched"][1::2, -1] < 0.1))
                self.assertTrue(np.isfinite(z["torque"]).all())
