"""Fit the native DexEE fingers while guiding the filmed wrist from MANO landmarks."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from grasp_retargeting.kinematics import camera_extrinsics, filter_trajectory, surface_samples
from grasp_retargeting.mesh_geometry import hull_plane_distance, sample_collision_grid, transform_points
from grasp_retargeting.native_hands import NativeHand

from .approach_shape import ApproachShape, human_bends
from .approach_weights import FADE_FINGER_LENGTHS, approach_weights
from .audit import world_up_in_camera, wrist_metrics
from .motion import command_bounds, control_slew_rates
from .motion_audit import trajectory_motion
from .pad_contact import PadContactFit
from .safe_trajectory import safe_filtered_controls
from .self_collision import FingerSelfCollision
from .wrist import FIT_VERSION, PALM_GUIDE, WRIST_GUIDES, palm_wrist_pose


HAND = 'shadow_dexee'
CONTACT_OBJECTIVE = 'inward_distal_pad_region'
SHAPE_OBJECTIVE = 'reference_finger_bend'
# The larger query horizon keeps the signed constraint informative on both
# sides of the required clearance. Distances beyond this horizon are capped.
FINGER_CLEARANCE_M = .001
COLLISION_HORIZON_M = .002
DISTANCE_EPS_M = 1e-8
TIP_INDICES = [4, 8, 12]  # Native F0/F1/F2 correspond to MANO thumb/index/middle.
GEOMETRY_KEYS = ('source_frame_ids', 'joints_cv', 'contact_mask', 'finger_labels',
                 'contact_points_object', 'collision_field', 'grid_origin', 'grid_step',
                 'object_pose_cv', 'hull_equations', 'fps', 'K')


def contact_targets(geometry, i, human_fingers):
    targets = {}
    for f, finger in enumerate(human_fingers):
        indices = np.flatnonzero(geometry['contact_mask'][i] & (geometry['finger_labels'] == finger))
        if indices.size:
            selected = np.linspace(0, indices.size - 1, min(8, indices.size), dtype=int)
            targets[f] = geometry['contact_points_object'][i, indices[selected]]
    return targets


class DexeeFit:
    """Pinned visual-fit objective evaluated in the guided hand frame."""

    def __init__(self, hand, geometry):
        self.hand = hand
        self.geometry = geometry
        self.field = geometry['collision_field'].astype(float)
        self.mount_id = hand.model.site('attachment_site').id
        self.knuckle_ids = [hand.model.body(f'F{f}/finger_knuckle').id for f in range(3)]
        self.slew_rates = control_slew_rates(hand)
        self.collision = FingerSelfCollision(hand, clearance_m=COLLISION_HORIZON_M)
        # Group 5 holds translucent debugging envelopes. Only group 0 is the
        # authored DexEE exterior (for fitting surfaces and the movie cache).
        hand.geom_ids = [gid for gid in hand.geom_ids if hand.model.geom_group[gid] == 0]
        neutral = np.clip(hand.entry['neutral_ctrl'], *hand.control_bounds.T)
        hand.set_qpos(hand.controls_to_qpos(neutral))
        self.reference_tips = hand.tips().copy()
        self.reference_mount = hand.data.site_xpos[self.mount_id].copy()
        self.reference_knuckles = hand.data.xpos[self.knuckle_ids].copy()
        self.finger_length = np.linalg.norm(self.reference_tips - self.reference_knuckles, axis=1).mean()
        meshes = {str(gid): [hand.geom_mesh(gid)] for gid in hand.geom_ids}
        self.samples = surface_samples(meshes, 64)
        self.pad_contact = PadContactFit(hand, geometry)
        self.shape = ApproachShape(hand)
        self.reference_bends = human_bends(geometry['joints_cv'])
        self.contact_distance_m = float(geometry.get('source_contact_distance_m', .006))
        self.shape_weights, self.source_gaps_m, self.weight_method = approach_weights(
            geometry, hand.entry['human_fingers'], self.contact_distance_m)

    def surfaces(self, object_from_hand):
        return {gid: transform_points(points, object_from_hand @ self.hand.geom_pose(int(gid)))
                for gid, points in self.samples.items()}

    def guide(self, joints):
        # Both the rotation and its translation anchor must be independent of
        # IK trial controls. Otherwise flexing a finger also moves its wrist.
        return palm_wrist_pose(self.reference_tips, self.reference_mount, self.reference_knuckles, joints)

    def safe_command(self, controls):
        self.hand.set_qpos(self.hand.controls_to_qpos(controls))
        distances = self.collision.distances()
        return bool(np.all(distances >= FINGER_CLEARANCE_M - DISTANCE_EPS_M)
                    and not np.any(self.collision.native_penetrations() > 0))

    def frame(self, i, guide, previous, dt, max_iterations):
        hand, geometry = self.hand, self.geometry
        target_tips = geometry['joints_cv'][i, TIP_INDICES]
        regions = self.pad_contact.regions(contact_targets(geometry, i, hand.entry['human_fingers']))
        object_from_camera = np.linalg.inv(geometry['object_pose_cv'][i])

        def translated_root(x):
            root = guide.copy()
            # These three variables are in centimetres along the palm's axes.
            root[:3, 3] += guide[:3, :3] @ (.01 * x[-3:])
            return root

        def loss(x):
            controls = hand.centre + hand.half * x[:-3]
            hand.set_qpos(hand.controls_to_qpos(controls))
            root = translated_root(x)
            tip_error = transform_points(hand.tips(), root) - target_tips
            cost = .4 * np.mean(tip_error**2) / .02**2
            cost += self.shape.loss(self.reference_bends[i], self.shape_weights[i])
            # Preserve registration of the three-tip centroid even if curling
            # requires the mount to translate away from the neutral guide.
            cost += .1 * np.sum((tip_error.mean(axis=0) / .01)**2)
            object_from_hand = object_from_camera @ root
            surfaces = self.surfaces(object_from_hand)
            distances = sample_collision_grid(np.concatenate(list(surfaces.values())), self.field,
                                              geometry['grid_origin'], geometry['grid_step'])
            depth = np.maximum(.0007 - distances, 0) / .003
            count = min(32, len(depth))
            cost += 50 * np.mean(np.partition(depth, -count)[-count:]**2)
            cost += self.pad_contact.loss(object_from_hand, regions)
            cost += .2 * np.mean((x[:-3] - previous[:-3])**2)
            if dt is not None:
                # Penalize changes in the residual, independently of the
                # demonstrated motion of the palm itself.
                step_scale_m = self.finger_length * self.slew_rates.max() * dt
                cost += np.sum((.01 * (x[-3:] - previous[-3:]) / step_scale_m)**2)
            return float(cost)

        if dt is None:  # The first observed pose has no preceding command.
            bounds = np.tile([-1., 1.], (len(hand.centre), 1))
        else:
            bounds = command_bounds(previous[:-3], hand.half, self.slew_rates, dt)

        @lru_cache(maxsize=128)
        def distances_at(normalized):
            controls = hand.centre + hand.half * normalized
            hand.set_qpos(hand.controls_to_qpos(controls))
            return self.collision.distances().copy()

        def separation(x):
            # SLSQP works on a millimetre scale; the geometry uses metres.
            return 1000 * (distances_at(tuple(x[:-3])) - FINGER_CLEARANCE_M)

        best = previous.copy()
        best_loss = loss(previous)
        if not np.isfinite(best_loss):
            raise ValueError(f'Invalid geometry at source frame {geometry["source_frame_ids"][i]}')
        if not self.safe_command(hand.centre + hand.half * previous[:-3]):
            raise ValueError(f'Infeasible initial finger posture at source frame {geometry["source_frame_ids"][i]}')

        def retain(x, score=None):
            nonlocal best, best_loss
            if (not np.isfinite(x).all() or np.any(x[:-3] < bounds[:, 0])
                    or np.any(x[:-3] > bounds[:, 1])
                    or not np.all(separation(x) >= -1000 * DISTANCE_EPS_M)):
                return False
            score = loss(x) if score is None else score
            if np.isfinite(score) and score < best_loss:
                if not self.safe_command(hand.centre + hand.half * x[:-3]):
                    return False
                best, best_loss = x.copy(), score
            return True

        fit = minimize(loss, previous.copy(), method='SLSQP',
                       bounds=list(bounds) + [(None, None)] * 3,
                       constraints=[{'type': 'ineq', 'fun': separation}],
                       callback=retain, options={'maxiter': max_iterations, 'eps': 1e-5, 'ftol': 1e-7})
        if not retain(fit.x, fit.fun) and np.isfinite(fit.x).all():
            # An iteration-limited solve can end just inside a collider. Test
            # intermediate poses directly, keeping the feasible improvement.
            for fraction in (.5, .25, .125, .0625, .03125):
                retain(previous + fraction * (fit.x - previous))
        return best, translated_root(best), bool(fit.success and np.array_equal(best, fit.x))


def run(args):
    output = args.output
    with np.load(output / 'geometry.npz', allow_pickle=False) as archive:
        geometry = {key: archive[key] for key in GEOMETRY_KEYS}
        for key in ('object_vertices', 'object_faces', 'raw_mano_cv'):
            if key in archive:
                geometry[key] = archive[key]
    geometry_report = json.loads((output / 'geometry_report.json').read_text())
    geometry['source_contact_distance_m'] = geometry_report.get('contact_distance_m', .006)
    ids, joints, object_poses = (geometry[key] for key in ('source_frame_ids', 'joints_cv', 'object_pose_cv'))
    if ids.ndim != 1 or not ids.size or ids.dtype.kind not in 'iu':
        raise ValueError('Expected nonempty integer source frame IDs')
    fps = float(geometry['fps'])
    steps = np.diff(ids.astype(np.int64))
    if not np.isfinite(fps) or fps <= 0 or np.any(steps <= 0):
        raise ValueError('Expected positive fps and strictly increasing source frame IDs')
    camera, _ = camera_extrinsics(output, ids)
    up = world_up_in_camera(args.world_up_file, camera, object_poses) if args.world_up_file else None
    hand = NativeHand(HAND)
    if list(hand.entry['human_fingers']) != [0, 1, 2]:
        raise ValueError('DexEE F0/F1/F2 must correspond to thumb/index/middle')
    neutral = np.clip(hand.entry['neutral_ctrl'], *hand.control_bounds.T)
    solver = DexeeFit(hand, geometry)
    # Catch missing anatomical landmarks before entering the per-frame optimizer.
    guides = []
    for i, frame in enumerate(ids):
        try:
            guides.append(solver.guide(joints[i]))
        except ValueError as exc:
            raise ValueError(f'Source frame {frame}: {exc}') from exc

    neutral_normalized = np.clip((neutral - hand.centre) / hand.half, -1., 1.)
    previous = np.r_[neutral_normalized, np.zeros(3)]
    raw_controls, raw_roots, converged = [], [], []
    for i, guide in enumerate(guides):
        dt = None if i == 0 else steps[i - 1] / fps
        previous, root, ok = solver.frame(i, guide, previous, dt, args.max_iterations)
        raw_controls.append(hand.centre + hand.half * previous[:-3])
        raw_roots.append(root)
        converged.append(ok)
        if i % 15 == 0 or i == len(ids) - 1:
            print(f'DexEE {args.wrist_guide} wrist fit {i+1}/{len(ids)}', flush=True)

    raw_controls, raw_roots = np.asarray(raw_controls), np.asarray(raw_roots)
    filtered, root_world, _ = filter_trajectory(raw_controls, raw_roots, camera, args.sigma)
    controls, smoothing_fraction = safe_filtered_controls(
        raw_controls, filtered, hand.control_bounds, solver.slew_rates, steps / fps, solver.safe_command)
    roots = camera @ root_world
    qpos = np.array([hand.controls_to_qpos(control) for control in controls])
    penetration, mounts, native_tips, fitted_tips, fitted_knuckles = [], [], [], [], []
    joint_gaps, joint_penetrations, fitted_bends = [], [], []
    for i, posture in enumerate(qpos):
        hand.set_qpos(posture)
        gaps = solver.collision.distances()
        depths = solver.collision.native_penetrations()
        if not np.all(gaps >= FINGER_CLEARANCE_M - DISTANCE_EPS_M) or not np.all(depths == 0):
            raise RuntimeError(f'Cross-finger collision guard failed at source frame {ids[i]}')
        joint_gaps.append(gaps.copy())
        joint_penetrations.append(depths.copy())
        fitted_bends.append(solver.shape.robot_bends())
        mounts.append(transform_points(hand.data.site_xpos[[solver.mount_id]], roots[i])[0])
        fitted_knuckles.append(transform_points(hand.data.xpos[solver.knuckle_ids], roots[i]))
        native_tips.append(hand.tips())
        fitted_tips.append(transform_points(native_tips[-1], roots[i]))
        surfaces = solver.surfaces(np.linalg.inv(object_poses[i]) @ roots[i])
        distance = hull_plane_distance(np.concatenate(list(surfaces.values())), geometry['hull_equations'])
        penetration.append(float(np.maximum(-distance, 0).max()))
    mounts, fitted_tips, fitted_knuckles = map(np.asarray, (mounts, fitted_tips, fitted_knuckles))
    human_tips = joints[:, TIP_INDICES]
    metrics = wrist_metrics(joints[:, 0], human_tips.mean(axis=1), mounts, fitted_tips.mean(axis=1),
                            object_poses[:, :3, 3], up_cv=up, intrinsics=geometry['K'], frame_ids=ids,
                            human_knuckle_centers_cv=joints[:, [5, 9]].mean(axis=1),
                            robot_knuckle_centers_cv=fitted_knuckles[:, 1:].mean(axis=1))
    joint_gaps, joint_penetrations = np.array(joint_gaps), np.array(joint_penetrations)
    pair_names = solver.collision.pair_names
    collision_report = dict(clearance_mm=FINGER_CLEARANCE_M * 1000, distance_cap_mm=COLLISION_HORIZON_M * 1000,
                            verified_frames=len(ids), final_violating_frames=0,
                            max_native_penetration_mm=float(joint_penetrations.max() * 1000),
                            min_capped_distance_mm_by_pair=dict(zip(pair_names, (joint_gaps.min(axis=0) * 1000).tolist())),
                            adjusted_smoothing_frames=int(np.count_nonzero(smoothing_fraction < 1)),
                            unchanged_raw_command_transitions=int(np.all(np.diff(raw_controls, axis=0) == 0, axis=1).sum()))
    hand.save_render_cache(output, qpos)
    np.savez_compressed(output / 'trajectory.npz', qpos=qpos, controls=controls,
                        root_pose_cv=roots, joint_names=hand.joint_names, control_names=hand.control_names,
                        source_frame_ids=ids, valid=np.ones(len(qpos), bool), embodiment=HAND, side='right',
                        source_revision=hand.entry['source']['revision'], fps=geometry['fps'],
                        refinement_converged=converged, penetration_after_m=penetration,
                        unsmoothed_controls=raw_controls, unsmoothed_root_pose_cv=raw_roots,
                        native_control_bounds=hand.control_bounds, smoothing_sigma_frames=args.sigma,
                        wrist_guide=args.wrist_guide, fit_version=FIT_VERSION, native_command_slew_rad_s=solver.slew_rates,
                        fitted_mount_cv_m=mounts, fitted_tips_cv_m=fitted_tips,
                        fitted_knuckles_cv_m=fitted_knuckles, self_collision_pairs=pair_names,
                        self_distance_capped_m=joint_gaps, native_cross_finger_penetration_m=joint_penetrations,
                        smoothing_fraction=smoothing_fraction, contact_objective=CONTACT_OBJECTIVE,
                        shape_objective=SHAPE_OBJECTIVE, human_reference_bends_rad=solver.reference_bends,
                        fitted_signed_bends_rad=np.asarray(fitted_bends), shape_reference_weights=solver.shape_weights,
                        source_digit_gap_m=solver.source_gaps_m)
    report = dict(hand=HAND, fingers=hand.entry['finger_count'], frames=len(ids), joint_positions=hand.model.nq,
                  native_controls=hand.model.nu, human_finger_mapping=hand.entry['human_fingers'],
                  solver_converged_frames=int(np.sum(converged)), smoothing_sigma_frames=args.sigma,
                  max_sampled_penetration_after_smoothing_mm=float(np.max(penetration) * 1000),
                  mean_fitted_tip_error_mm=float(np.linalg.norm(fitted_tips - human_tips, axis=2).mean() * 1000),
                  wrist_guide=args.wrist_guide, fit_version=FIT_VERSION, wrist_metrics=metrics, self_collision=collision_report,
                  contact_objective=dict(solver.pad_contact.settings, name=CONTACT_OBJECTIVE),
                  approach_shape=dict(solver.shape.settings, name=SHAPE_OBJECTIVE, weight_source=solver.weight_method,
                                      source_contact_distance_mm=solver.contact_distance_m * 1000.,
                                      fade_width_in_finger_lengths=FADE_FINGER_LENGTHS),
                  motion=trajectory_motion(camera, roots, qpos, native_tips, ids, fps),
                  command_slew_rad_s=solver.slew_rates.tolist(),
                  knuckle_landmarks={'robot': ['F1/finger_knuckle', 'F2/finger_knuckle'], 'MANO': [5, 9]})
    (output / 'native_retarget_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--hand', choices=(HAND,), required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--sigma', type=float, default=2.5)
    cli.add_argument('--max-iterations', type=int, default=60)
    cli.add_argument('--wrist-guide', choices=WRIST_GUIDES, default=PALM_GUIDE)
    cli.add_argument('--world-up-file', type=Path)
    run(cli.parse_args())
