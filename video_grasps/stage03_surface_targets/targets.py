"""Preserve the source frame, finger, robot witness and original object triangle together."""
from pathlib import Path

import mujoco
import numpy as np
from grasp_retargeting.native_hands import NativeHand

from ..files import digest
from ..stage02_fingertips import bind_pads
from .surface import ObjectSurface, surface_samples


class MissingSurfaceWitness(ValueError):
    """The measured mesh has no eligible contact for one or more assigned fingers."""

    def __init__(self, frame_id, fingers):
        self.fingers = tuple(fingers)
        super().__init__(f"Frame {frame_id} has no eligible surface witness for {', '.join(self.fingers)}")


def _representative(cloud, gaps):
    direct = np.flatnonzero(gaps <= .002 + 1e-9)
    if not len(direct):
        return int(gaps.argmin())
    _, bins = np.unique(np.round(cloud[direct] / .001).astype(np.int64), axis=0, return_inverse=True)
    center = np.average(cloud[direct], axis=0, weights=1. / np.bincount(bins)[bins])
    order = np.lexsort((gaps[direct], np.linalg.norm(cloud[direct] - center, axis=1)))
    return int(direct[order[0]])


def surface_targets(run, dots, frame_id, *, pad_neighborhood_m, max_gap_m=.002, penetration_m=.001,
                    fingers=None, samples_per_mesh=2048, seed=20261112):
    """Use palmar samples near each Stage 2 dot. Missing evidence is reported by finger name."""
    if (not np.isfinite([pad_neighborhood_m, max_gap_m, penetration_m]).all()
            or min(pad_neighborhood_m, max_gap_m) <= 0 or penetration_m < 0 or samples_per_mesh < 1):
        raise ValueError("Invalid pad neighborhood or mesh sampling parameters")
    run = Path(run)
    with np.load(dots, allow_pickle=False) as pad, np.load(run / "trajectory.npz", allow_pickle=False) as traj, \
            np.load(run / "geometry.npz", allow_pickle=False) as geom:
        if (str(pad["geometry_sha256"]) != digest(run / "geometry.npz")
                or str(pad["trajectory_sha256"]) != digest(run / "trajectory.npz")
                or str(pad["hand"]) != str(traj["embodiment"])
                or not np.array_equal(pad["source_frame_ids"], traj["source_frame_ids"])
                or not np.array_equal(geom["source_frame_ids"], traj["source_frame_ids"])
                or not np.array_equal(pad["valid"], traj["valid"])):
            raise ValueError("Fingertip dots and object geometry must come from the same conversion")
        rows = np.flatnonzero((pad["source_frame_ids"] == frame_id) & pad["valid"])
        if len(rows) != 1:
            raise ValueError(f"No unique valid source frame {frame_id}")
        t = rows[0]
        hand = NativeHand(str(pad["hand"]))
        all_names = tuple(group["id"] for group in hand.entry["finger_groups"])
        if tuple(pad["finger_names"]) != all_names or str(pad["model_sha256"]) != hand.entry["source"]["model_sha256"]:
            raise ValueError("Native model or finger order differs from the fingertip archive")
        binding = bind_pads(hand, fingers)
        slots = [all_names.index(name) for name in binding.finger_names]
        centers, axes = pad["pad_centers_object_m"][t, slots], pad["pad_normals_object"][t, slots]
        inner = pad["pad_interiors_object_m"][t, slots]
        hand.set_qpos(traj["qpos"][t])
        transform = np.linalg.solve(geom["object_pose_cv"][t], traj["root_pose_cv"][t])
        if str(geom["collision_proxy"]) != "convex_hull":
            raise ValueError("Expected the convex penetration proxy from Stage 1")
        surface = ObjectSurface(geom["object_vertices"], geom["object_faces"], geom["hull_equations"])
        interior = surface.mesh.convex_hull.center_mass
        results, missing = [], []
        for slot, native_index in enumerate(slots):
            body = hand.model.body(hand.entry["finger_groups"][native_index]["tip_body"]).id
            chunks = []
            for gid in hand.geom_ids:
                if (hand.model.geom_bodyid[gid] != body or hand.model.geom_group[gid] > 2
                        or hand.model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH):
                    continue
                pose = transform @ hand.geom_pose(gid)
                samples = surface_samples(hand.geom_mesh(gid), samples_per_mesh, seed + gid)
                points = samples @ pose[:3, :3].T + pose[:3, 3]
                offsets = points - centers[slot]
                near = np.linalg.norm(offsets, axis=1) <= pad_neighborhood_m
                from_interior = points - inner[slot]
                near &= (from_interior @ axes[slot]) > .5 * np.linalg.norm(from_interior, axis=1)
                if not near.any():
                    continue
                found = surface.candidates(points[near], max_gap_m, penetration_m)
                if found is None:
                    continue
                normals = found["normal_object"].copy()
                sign = np.einsum("ij,ij->i", normals, found["point_object"] - interior)
                normals *= np.sign(sign)[:, None]
                keep = (found["status"] == 1) & ((normals @ axes[slot]) < 0)
                if keep.any():
                    found["normal_object"] = normals
                    chunks.append({k: found[k][keep] for k in
                                   ("point_object", "robot_point_object", "normal_object", "triangle_id", "barycentric", "gap_m")})
            if not chunks:
                missing.append(binding.finger_names[slot])
                continue
            combined = {key: np.concatenate([c[key] for c in chunks]) for key in chunks[0]}
            i = _representative(combined["point_object"], combined["gap_m"])
            results.append({key: value[i] for key, value in combined.items()})
        if missing:
            raise MissingSurfaceWitness(frame_id, missing)
        result = {key: np.stack([row[key] for row in results]) for key in results[0]}
        result.update(hand=hand.name, finger_names=binding.finger_names, source_frame_id=int(frame_id),
                      geometry_sha256=str(pad["geometry_sha256"]), trajectory_sha256=str(pad["trajectory_sha256"]),
                      model_sha256=str(pad["model_sha256"]), pad_neighborhood_m=pad_neighborhood_m,
                      max_gap_m=max_gap_m, penetration_tolerance_m=penetration_m,
                      samples_per_mesh=samples_per_mesh, sampling_seed=seed)
        return result
