"""Fit the native Robotiq, LEAP and Shadow hands to human HaCO regions throughout a clip."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from grasp_retargeting.kinematics import camera_extrinsics, filter_trajectory, palm_pose, surface_samples
from grasp_retargeting.mesh_geometry import hull_plane_distance, sample_collision_grid, transform_points
from grasp_retargeting.native_hands import NativeHand
from grasp_retargeting.native_retarget import pinch_pose

from ..files import digest, save_npz
from .haco_audit import audit_trajectory, load_haco_reference, save_audit
from .haco_targets import haco_regions
from .pad_contact import PadContactFit


HANDS = ('robotiq_2f85', 'leap_hand', 'shadow_hand')
KNUCKLES = {
    'leap_hand': ('if_bs', 'mf_bs', 'rf_bs'),
    'shadow_hand': ('rh_ffknuckle', 'rh_mfknuckle', 'rh_rfknuckle'),
}
OBJECTIVE = 'haco_object_surface_region'


class NativeHaCOFit:
    def __init__(self, hand, geometry, reference):
        self.hand = hand
        self.geometry = geometry
        self.pad = PadContactFit(hand, geometry)
        roles = hand.entry['human_fingers']
        scores, mask, threshold = reference
        self.regions = haco_regions(geometry, scores, contact_mask=mask, min_probability=threshold,
                                    surface=self.pad.surface, human_fingers=roles)
        self.tip_indices = np.array([4, 8, 12, 16, 20])[roles]
        self.neutral = np.clip(hand.entry['neutral_ctrl'], *hand.control_bounds.T)
        hand.set_qpos(hand.controls_to_qpos(self.neutral))
        self.rest_tips = hand.tips()
        self.knuckles = hand.data.xpos[[hand.model.body(name).id for name in KNUCKLES.get(hand.name, ())]].copy()
        samples = surface_samples({gid: [hand.geom_mesh(gid)] for gid in hand.geom_ids}, 64)
        self.geom_ids = np.asarray(list(samples))
        self.sample_points = np.stack(list(samples.values()))
        self.field = geometry['collision_field'].astype(float)

    def object_samples(self, object_from_hand):
        data = self.hand.data
        rotation = data.geom_xmat[self.geom_ids].reshape(-1, 3, 3)
        in_hand = self.sample_points @ rotation.transpose(0, 2, 1) + data.geom_xpos[self.geom_ids, None]
        return transform_points(in_hand.reshape(-1, 3), object_from_hand)

    def frame(self, row, previous, max_iterations):
        hand = self.hand
        joints = self.geometry['joints_cv'][row]
        target_tips = joints[self.tip_indices]
        if hand.name == 'robotiq_2f85':
            guide = pinch_pose(self.rest_tips, target_tips, joints[0])
        else:
            guide = palm_pose(self.knuckles, self.rest_tips[:3], joints[[5, 9, 13]], joints[0])
        object_from_camera = np.linalg.inv(self.geometry['object_pose_cv'][row])

        def wrist(params):
            pose = guide.copy()
            pose[:3, 3] += .01 * params[-3:]
            return pose

        def loss(params):
            actuators = hand.centre + hand.half * params[:-3]
            hand.set_qpos(hand.controls_to_qpos(actuators))
            root = wrist(params)
            tip_error = transform_points(hand.tips(), root) - target_tips
            object_from_hand = object_from_camera @ root
            points = self.object_samples(object_from_hand)
            distances = sample_collision_grid(points, self.field, self.geometry['grid_origin'], self.geometry['grid_step'])
            depth = np.maximum(.0007 - distances, 0.) / .003
            count = min(32, len(depth))
            collision_loss = 50 * np.mean(np.partition(depth, -count)[-count:] ** 2)
            return float(.4 * np.mean((tip_error / .02) ** 2) + collision_loss
                         + self.pad.loss(object_from_hand, self.regions[row], surface_side=True)
                         + .2 * np.mean((params[:-3] - previous[:-3]) ** 2) + .1 * np.sum(params[-3:] ** 2))

        initial_score = loss(previous)
        if not np.isfinite(initial_score):
            raise ValueError(f"Invalid fit at source frame {self.geometry['source_frame_ids'][row]}")
        bounds = [(-1., 1.)] * hand.model.nu + [(-3., 3.)] * 3
        result = minimize(loss, previous, method='L-BFGS-B', bounds=bounds,
                          options=dict(maxiter=max_iterations, eps=1e-5, ftol=1e-7))
        accept = np.isfinite(result.fun) and result.fun <= initial_score and np.isfinite(result.x).all()
        chosen = result.x if accept else previous.copy()
        return chosen, wrist(chosen), bool(accept and result.success)


def run(args):
    output = args.output
    geometry_path = output / 'geometry.npz'
    keys = ('source_frame_ids', 'raw_mano_cv', 'finger_labels', 'object_pose_cv', 'object_vertices', 'object_faces',
            'hull_equations', 'joints_cv', 'collision_field', 'grid_origin', 'grid_step', 'fps')
    with np.load(geometry_path, allow_pickle=False) as archive:
        geometry = {key: archive[key] for key in keys}
    ids = geometry['source_frame_ids']
    camera, _ = camera_extrinsics(output, ids)
    reference = load_haco_reference(args.haco_reference, geometry_path, ids)
    hand = NativeHand(args.hand)
    hand.prepare_linkage(output)
    fit = NativeHaCOFit(hand, geometry, reference)
    previous = np.r_[(fit.neutral - hand.centre) / hand.half, np.zeros(3)]
    raw_controls, raw_roots, converged = [], [], []
    for row, frame in enumerate(ids):
        previous, root, success = fit.frame(row, previous, args.max_iterations)
        raw_controls.append(hand.centre + hand.half * previous[:-3])
        raw_roots.append(root)
        converged.append(success)
        if row % 15 == 0 or row + 1 == len(ids):
            print(f'{args.hand} HaCO fit {row + 1}/{len(ids)} (source frame {frame})', flush=True)
    raw_controls, raw_roots = np.asarray(raw_controls), np.asarray(raw_roots)
    controls, world, _ = filter_trajectory(raw_controls, raw_roots, camera, args.sigma)
    roots = camera @ world
    qpos = np.stack([hand.controls_to_qpos(control) for control in controls])
    penetration = []
    for posture, root, obj in zip(qpos, roots, geometry['object_pose_cv']):
        hand.set_qpos(posture)
        points = fit.object_samples(np.linalg.solve(obj, root))
        penetration.append(float(np.maximum(-hull_plane_distance(points, geometry['hull_equations']), 0.).max()))
    hand.save_render_cache(output, qpos)
    trajectory = output / 'trajectory.npz'
    reference_hash = digest(args.haco_reference)
    valid = np.ones(len(ids), dtype=bool)
    save_npz(trajectory, dict(
        qpos=qpos, controls=controls, root_pose_cv=roots, joint_names=hand.joint_names, control_names=hand.control_names,
        source_frame_ids=ids, valid=valid, embodiment=hand.name, side='right', fps=geometry['fps'],
        source_revision=hand.entry['source']['revision'], native_control_bounds=hand.control_bounds,
        unsmoothed_controls=raw_controls, unsmoothed_root_pose_cv=raw_roots, refinement_converged=converged,
        penetration_after_m=penetration, smoothing_sigma_frames=args.sigma, contact_objective=OBJECTIVE,
        haco_reference_sha256=reference_hash))
    audit = audit_trajectory(geometry, qpos, roots, valid, fit.pad, fit.regions, fit.pad.surface)
    audit.update(geometry_sha256=digest(geometry_path), trajectory_sha256=digest(trajectory), reference_sha256=reference_hash)
    audit_name = 'haco_contact_audit.json'
    save_audit(output / audit_name, audit)
    report = dict(hand=hand.name, frames=len(ids), fingers=len(fit.tip_indices), joint_positions=hand.model.nq,
                  native_controls=hand.model.nu, human_finger_mapping=hand.entry['human_fingers'],
                  solver_converged_frames=int(np.sum(converged)), smoothing_sigma_frames=args.sigma,
                  max_sampled_penetration_after_smoothing_mm=1000 * max(penetration),
                  contact_objective=dict(fit.pad.settings, name=OBJECTIVE),
                  haco_contacts=dict(min_probability=reference[2], digit_summary=audit['digit_summary'],
                                     frames_with_all_digit_targets=len(audit['source_frames_with_all_digit_targets']),
                                     frames_with_all_pad_witnesses=len(audit['simultaneous_witness_frames']),
                                     audit=audit_name))
    (output / 'native_retarget_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--hand', choices=HANDS, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--sigma', type=float, default=2.5)
    cli.add_argument('--max-iterations', type=int, default=60)
    cli.add_argument('--haco-reference', type=Path, required=True)
    run(cli.parse_args())
