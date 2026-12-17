"""Check native joint chains and the original Wonik URDF before scoring poses."""

from functools import lru_cache
from xml.etree import ElementTree

import mujoco as mj
import numpy as np

from video_grasps.compare.prepare import ALLEGRO, MODELS, ROOT
from video_grasps.compare.torque import get_hand
from video_grasps.files import digest

URDF = MODELS / ALLEGRO / "allegro_hand_description_3f.urdf"
CALIBRATION = ROOT / "runs/timestep_check/inputs"


def check_joints(source, scene, names):
    """Compare by name. The composed world also has two free joints."""
    a = np.array([source.joint(k).id for k in names])
    b = np.array([scene.joint(k).id for k in names])
    for field in ("jnt_type", "jnt_limited", "jnt_axis", "jnt_range", "jnt_pos"):
        if not np.allclose(getattr(source, field)[a], getattr(scene, field)[b], rtol=0, atol=5e-6):
            raise ValueError(f"Native and scene models disagree on {field}")
    return b


@lru_cache(maxsize=1)
def check_wonik():
    """Recompile the URDF with its STL assets, including fixed tip link transforms."""
    binding = get_hand(3, CALIBRATION)
    xml = URDF.read_text()
    tree = ElementTree.fromstring(xml)
    assets = {p.name: p.read_bytes() for p in (URDF.parent / "assets").glob("*.stl")}
    src = mj.MjModel.from_xml_string(xml, assets=assets)
    native = binding.hand.model
    names = binding.hand.joint_names
    if src.nq != len(names) or src.nq != 9:
        raise ValueError("Expected the 9-DOF Wonik V5 3F URDF")
    check_joints(src, native, names)
    tips = []
    for body in binding.body_names:
        tip = tree.find(f"./joint[@name='joint_{body[5:]}_tip']")
        if (tip is None or tip.get("type") != "fixed" or tip.find("parent").get("link") != body
                or tip.find("child").get("link") != body + "_tip"):
            raise ValueError(f"Missing fixed URDF tip on {body}")
        # The importer welds f4 from the fixed tip to its distal parent.
        ids = np.flatnonzero((src.geom_bodyid == src.body(body).id) &
                             (src.geom_dataid == src.mesh("f4").id))
        if len(ids) != 1:
            raise ValueError(f"Missing URDF collision pad on {body}")
        tips.append(ids[0])
    a, b = mj.MjData(src), mj.MjData(native)
    max_error = 0.0
    for fraction in (0.2, 0.5, 0.8):
        for name in names:
            lo, hi = src.joint(name).range
            a.joint(name).qpos[0] = b.joint(name).qpos[0] = lo + fraction * (hi - lo)
        mj.mj_fwdPosition(src, a)
        mj.mj_fwdPosition(native, b)
        pads = list(binding.geom_ids)
        error = np.linalg.norm(a.geom_xpos[tips] - b.geom_xpos[pads], axis=1)
        max_error = max(max_error, float(error.max()))
        if (max_error > 1e-5 or
                not np.allclose(a.geom_xmat[tips], b.geom_xmat[pads], rtol=0, atol=2e-5)):
            raise ValueError("Wonik URDF and MJCF give different fingertip poses")
    return dict(urdf_sha256=digest(URDF), joint_count=src.nq, max_fk_error_mm=1000 * max_error)
