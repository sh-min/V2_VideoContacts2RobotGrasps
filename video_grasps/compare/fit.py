"""Solve a collision-aware near grasp and a short closing motion for each native hand."""
from dataclasses import dataclass

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ..stage05_lift.tabletop import write_tabletop
from ..stage05_lift.contacts import collision_ids
from ..stage06_robot_hand.dot_recording import set_free
from ..stage06_robot_hand.measurements import native_contact_layout

# Initial angles for IK only. No poses or qpos are borrowed from a different embodiment.
SEED = {
    2: [35.],
    3: [-.05, -.15, .47, .05, -.15, .47, 0., -.18, .5],
    4: [1.12, 0., .45, .32]*3 + [1.45, 1.2, .45, -.3],
    5: [0., 0., .92, .74, 0., .18, .42] + [0., .9, .7]*3 + [.12, 0., .9, .7],
}


@dataclass
class Fit:
    wrist: np.ndarray
    controls: np.ndarray
    opened: np.ndarray
    start_wrist: np.ndarray
    error: np.ndarray
    gap: np.ndarray


def make_scene(demo, binding, folder):
    xml = write_tabletop(binding.hand.entry, demo.vertices, demo.faces, folder, object_mass_kg=.12,
                         friction=[[.8, .005, .0001]]*2, table_z_m=0., timestep_s=.002, impratio=10)
    return xml, mj.MjModel.from_xml_path(str(xml))


def basis(axis, approach):
    z = np.asarray(approach, dtype=float)
    z /= np.linalg.norm(z)
    x = axis - (axis @ z)*z
    x /= np.linalg.norm(x)
    return np.column_stack((x, np.cross(z, x), z))


def solve(model, demo, binding, targets):
    hand = binding.hand
    n = len(binding.finger_names)
    data = mj.MjData(model)
    _, _, obj, table, robot, pads = native_contact_layout(model, binding)
    parts = collision_ids(model, obj)
    set_free(model, data, 'object_free', demo.pose)
    qadr = [model.joint(j).qposadr[0] for j in hand.joint_names]
    bodies = [model.body(b).id for b in binding.body_names]
    lo, hi = hand.control_bounds.T
    seed = (np.array(SEED[n])-lo)/(hi-lo)
    anchors = demo.world(targets['point_object'])
    outward = targets['normal_object'] @ demo.rotation.T
    thumb = hand.entry['human_fingers'].index(0)
    opp = anchors[thumb] - np.delete(anchors, thumb, axis=0).mean(0)
    local_thumb = {2: [1,0,0], 3: [0,-1,0], 4: [-1,0,0], 5: [-1,0,0]}[n]
    base = basis(opp, [0,0,-1]) @ basis(np.array(local_thumb), [0,0,1]).T

    def pose(x):
        controls = lo + x[6:]*(hi-lo)
        rot = Rotation.from_rotvec(x[:3]).as_matrix() @ base
        wrist = np.eye(4)
        wrist[:3, :3] = rot
        set_free(model, data, 'robot_free', wrist)
        data.qpos[qadr] = hand.controls_to_qpos(controls)
        mj.mj_kinematics(model, data)
        rotations = data.xmat[bodies].reshape(-1,3,3)
        centers = data.xpos[bodies] + np.einsum('nij,nj->ni', rotations, binding.points_body)
        axes = np.einsum('nij,nj->ni', rotations, binding.normals_body)
        wrist[:3, 3] = (anchors-centers).mean(0) + .05*x[3:6]
        return wrist, controls, centers+wrist[:3, 3], axes

    def distances(wrist, controls):
        set_free(model, data, 'robot_free', wrist)
        data.qpos[qadr] = hand.controls_to_qpos(controls)
        mj.mj_fwdPosition(model, data)
        gaps = np.full(n, .05)
        for g, slot in pads.items():
            for part in parts:
                gaps[slot] = min(gaps[slot], mj.mj_geomDistance(model, data, g, part, .05, None))
        # A stable residual dimension even as the contact manifold changes.
        violation = np.zeros(model.ngeom)
        for c in data.contact:
            a, b = int(c.geom1), int(c.geom2)
            if a not in robot and b not in robot:
                continue
            if (a in parts or b in parts) and (a in pads or b in pads):
                continue
            k = a if a in robot else b
            violation[k] = max(violation[k], -c.dist)
        return gaps, violation

    def residual(x, collision):
        wrist, u, centers, axes = pose(x)
        r = [((centers-anchors)*1000).ravel(), ((axes+outward)*9).ravel(),
             (x[6:]-seed)*1.8, x[:3]*.7, [min(0., wrist[2,3]-.06)*300]]
        if collision:
            gap, excess = distances(wrist, u)
            r.extend([gap*3200, excess*7000])
        return np.concatenate(r)

    bounds = (np.r_[np.full(6,-4.), np.zeros(len(lo))], np.r_[np.full(6,4.), np.ones(len(lo))])
    x0 = np.r_[np.zeros(6), seed]
    opt = dict(bounds=bounds, ftol=2e-5, xtol=2e-5, diff_step=1e-5)
    x = least_squares(residual, x0, args=(False,), max_nfev=50, **opt).x
    x = least_squares(residual, x, args=(True,), max_nfev=50, **opt).x
    wrist, closed, centers, _ = pose(x)
    gaps, _ = distances(wrist, closed)
    error = np.linalg.norm(centers-anchors, axis=1)

    def open_cost(u):
        gap, violation = distances(wrist, lo + u*(hi-lo))
        return np.r_[1000*(gap-.004), 8000*violation, 6*(u-x[6:])]

    u = least_squares(open_cost, x[6:], bounds=(0., 1.), max_nfev=32, ftol=1e-4).x
    start = wrist.copy()
    # If opening introduces finger-finger collision, also try progressively
    # straighter configurations. Never reset in the fitted squeezing pose.
    neutral = np.clip(np.zeros_like(lo), lo, hi)
    for relax in (0., .05, .15, .35, .65, 1.):
        opened = (1.-relax)*(lo + u*(hi-lo)) + relax*neutral
        for dz in np.arange(0., .161, .002):
            start[2,3] = wrist[2,3]+dz
            gap, violation = distances(start, opened)
            if gap.min() > .00015 and violation.max() < .0001:
                return Fit(wrist, closed, opened, start, error, gaps)
    raise ValueError('No clear near-grasp start for this hand and demonstration')
