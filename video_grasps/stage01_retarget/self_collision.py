"""Signed cross-finger separation for Stage 1's fixed-base native hand."""
from itertools import combinations

import mujoco
import numpy as np


class FingerSelfCollision:
    """Measure the native colliders and convex hulls of the opaque rendered parts.

    The private query model uses the original kinematics and MuJoCo pair
    filtering. Separate collision-mask bits enable visual-to-visual queries
    only between different fingers. A positive margin lets the optimizer see
    a signed distance before surfaces touch. It does not alter the source MJCF
    or the hand used for visual fitting.
    """

    def __init__(self, hand, clearance_m=.002):
        if not np.isfinite(clearance_m) or clearance_m <= 0:
            raise ValueError("Expected a positive finite collision query margin")
        self.hand = hand
        self.clearance_m = float(clearance_m)
        model = hand.model
        groups = hand.entry['finger_groups']
        pairs = list(combinations(range(len(groups)), 2))
        if not pairs:
            raise ValueError("A cross-finger query needs at least two fingers")
        self.pair_names = tuple(f"{groups[a]['id']}-{groups[b]['id']}" for a, b in pairs)
        digits = np.full(model.ngeom, -1, dtype=int)
        for digit, group in enumerate(groups):
            bodies = [model.body(name).id for name in group['body_names']]
            selected = np.isin(model.geom_bodyid, bodies)
            if np.any(digits[selected] != -1):
                raise ValueError("A body belongs to more than one native finger")
            digits[selected] = digit

        # Contact IDs come from MuJoCo itself, preserving exclusions, the
        # welded-body filter and the parent-child filter of the native model.
        self._pair_index = np.full((model.ngeom, model.ngeom), -1, dtype=int)
        for slot, (a, b) in enumerate(pairs):
            self._pair_index[np.ix_(digits == a, digits == b)] = slot
            self._pair_index[np.ix_(digits == b, digits == a)] = slot

        used = int(np.bitwise_or.reduce(model.geom_contype | model.geom_conaffinity))
        bits = [1 << n for n in range(31) if not used & (1 << n)][:len(groups)]
        if len(bits) != len(groups):
            raise ValueError("No free collision mask bits for the rendered fingers")
        all_visual = sum(bits)
        spec = mujoco.MjSpec.from_file(str(hand.entry['mjcf_path']))
        visual = set(hand.geom_ids)
        for geom in spec.geoms:
            gid = model.geom(geom.name).id
            digit = digits[gid]
            if digit < 0:
                continue
            geom.margin = max(geom.margin, self.clearance_m)
            if (gid in visual and model.geom_group[gid] == 0 and hand.visual_rgba[gid][3] >= 1. - 1e-6
                    and model.geom_contype[gid] == model.geom_conaffinity[gid] == 0):
                geom.contype = bits[digit]
                geom.conaffinity = all_visual ^ bits[digit]
        for pair in spec.pairs:
            pair.margin = max(pair.margin, self.clearance_m)

        # Recompile so collision meshes, their convex hulls and the collision
        # broad phase include the visual geoms and the requested query margin.
        self._model = spec.compile()
        if (self._model.nq != model.nq or self._model.ngeom != model.ngeom
                or any(self._model.geom(i).name != model.geom(i).name for i in range(model.ngeom))
                or any(self._model.joint(i).name != model.joint(i).name for i in range(model.njnt))):
            raise ValueError("Collision probe is not aligned with the fitted native hand")
        self._data = mujoco.MjData(self._model)

    def _minimum(self, data, limit):
        distances = np.full(len(self.pair_names), limit, dtype=float)
        if data.ncon:
            contact = data.contact
            slots = self._pair_index[contact.geom1, contact.geom2]
            selected = slots >= 0
            np.minimum.at(distances, slots[selected], contact.dist[selected])
        return distances

    def distances(self):
        """Signed metres by digit pair, capped above at clearance_m.

        Uses the current hand qpos. Negative indicates overlap. No integration
        or motion of the original model is performed.
        """
        self._data.qpos[:] = self.hand.data.qpos
        mujoco.mj_fwdPosition(self._model, self._data)
        return self._minimum(self._data, self.clearance_m)

    def native_penetrations(self):
        """Depth in metres on the original contact-enabled geoms after hand.set_qpos()."""
        return np.maximum(-self._minimum(self.hand.data, 0.), 0.)
