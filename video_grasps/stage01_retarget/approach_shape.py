"""Soft reference for middle and distal joint bend during the hand's approach."""

import numpy as np


BEND_TOLERANCE_RAD = np.deg2rad(10.)
BEND_SCALE_RAD = np.deg2rad(15.)


def chain_bends(points, flexion_axes=None):
    """Turning angles in radians along four ordered landmarks, zero for straight.

    Points may have arbitrary leading dimensions. Without axes, 3D landmarks
    determine bend magnitude; no hinge orientation is assumed for MANO or
    for its opposed thumb. On DexEE each native hinge supplies the signed turn
    of its two links in their common flexion plane. Unresolved segments (under
    a micrometre, or missing) mask only adjacent turns with NaN.
    """
    points = np.asarray(points, dtype=float)
    if points.shape[-2:] != (4, 3):
        raise ValueError('Expected four ordered 3D landmarks per finger')
    links = np.diff(points, axis=-2)
    before, after = links[..., :-1, :], links[..., 1:, :]
    cross = np.cross(before, after)
    dot = np.sum(before * after, axis=-1)
    if flexion_axes is None:
        sine = np.linalg.norm(cross, axis=-1)
    else:
        axes = np.asarray(flexion_axes, dtype=float)
        if axes.shape != cross.shape:
            raise ValueError('Expected one native flexion axis per turn')
        sine = np.sum(cross * axes, axis=-1)
    turns = np.arctan2(sine, dot)
    lengths = np.linalg.norm(links, axis=-1)
    usable = np.isfinite(lengths) & (lengths > 1e-6)
    return np.where(usable[..., :-1] & usable[..., 1:], turns, np.nan)


def human_bends(joints):
    """MANO thumb, index and middle turns from their base to their fingertip."""
    joints = np.asarray(joints, dtype=float)
    if joints.shape[-2:] != (21, 3):
        raise ValueError('Expected MANO joints ending in (21, 3)')
    fingers = joints[..., 1:13, :].reshape(*joints.shape[:-2], 3, 4, 3)
    return chain_bends(fingers)


class ApproachShape:
    """Match the shape of a digit independently of its length and wrist pose."""

    def __init__(self, hand):
        self.hand = hand
        names = [group['id'] for group in hand.entry['finger_groups']]
        if hand.name != 'shadow_dexee' or names != ['F0', 'F1', 'F2']:
            raise ValueError('Expected the ordered DexEE thumb/index/middle assignment')
        self.sites = np.array([[hand.model.site(f'{name}/{site}').id
                               for site in ('j1_site', 'j2_site', 'j3_site', 'fingertip_site')] for name in names])
        self.hinges = np.array([[hand.model.joint(f'{name}/{hinge}').id
                                for hinge in ('J2', 'J3')] for name in names])
        self.settings = dict(bend_tolerance_deg=float(np.rad2deg(BEND_TOLERANCE_RAD)),
                             bend_scale_deg=float(np.rad2deg(BEND_SCALE_RAD)),
                             native_sites=['j1_site', 'j2_site', 'j3_site', 'fingertip_site'],
                             native_signed_axes=['J2', 'J3'],
                             mano_joint_chains=[[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])

    def robot_bends(self):
        # The native tip site is offset on the distal link. A zero J3 command
        # produces about -8.9 degrees of geometric turn; FK includes that offset.
        return chain_bends(self.hand.data.site_xpos[self.sites], self.hand.data.xaxis[self.hinges])

    def loss(self, reference, weights):
        """Per-digit approach weights fade the shape residual down to zero."""
        reference, weights = np.asarray(reference, dtype=float), np.asarray(weights, dtype=float)
        if reference.shape != (3, 2) or weights.shape != (3,):
            raise ValueError('Expected two reference turns and one weight for each of three fingers')
        if not np.isfinite(weights).all() or np.any(weights < 0.) or np.any(weights > 1.):
            raise ValueError('Approach weights must be finite and within [0, 1]')
        if not np.any(weights):
            return 0.
        measured = self.robot_bends()
        if not np.isfinite(measured).all():
            raise ValueError('Degenerate native DexEE link or fingertip pose')
        excess = np.maximum(np.abs(measured - reference) - BEND_TOLERANCE_RAD, 0.)
        residual = np.where(np.isfinite(reference), excess / BEND_SCALE_RAD, 0.)
        # A fixed per-joint denominator preserves the fade, even for one active
        # finger. A backward DexEE bend cannot earn credit for human flexion.
        return float(weights @ np.mean(residual ** 2, axis=1))
