"""Guard native fingertip compression and audit the actual hand–object separation."""
from copy import copy
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from .measurements import guarded_pad_name, native_contact_layout


DISTANCE_CAP_M = .008


def model_pair_attributes(model, a, b):
    """Reproduce automatic MuJoCo 3.3.7 contact properties in an explicit pair."""
    if model.geom_priority[a] != model.geom_priority[b]:
        dominant = a if model.geom_priority[a] > model.geom_priority[b] else b
        dim = model.geom_condim[dominant]
        slide, spin, roll = model.geom_friction[dominant]
        ref = model.geom_solref[dominant]
        imp = model.geom_solimp[dominant]
    else:
        dim = max(model.geom_condim[a], model.geom_condim[b])
        slide, spin, roll = np.maximum(model.geom_friction[a], model.geom_friction[b])
        mix = model.geom_solmix[[a, b]]
        weight = mix[0] / mix.sum() if mix.sum() > 1e-12 else .5
        ref_a, ref_b = model.geom_solref[[a, b]]
        ref = (weight * ref_a + (1. - weight) * ref_b if min(ref_a[0], ref_b[0]) > 0
               else np.minimum(ref_a, ref_b))
        imp = weight * model.geom_solimp[a] + (1. - weight) * model.geom_solimp[b]

    def numbers(values):
        return " ".join(format(float(x), ".16g") for x in values)

    return dict(condim=str(int(dim)), friction=numbers((slide, slide, spin, roll, roll)),
                solref=numbers(ref), solimp=numbers(imp),
                gap=numbers([max(model.geom_gap[a], model.geom_gap[b])]))


def write_guarded_scene(source, output, model, binding, effective_margin_m):
    """Only pad–object pairs change. All mesh assets and other pairs remain in place."""
    _, _, obj, _, _, pads = native_contact_layout(model, binding)
    tree = ET.parse(source)
    root = tree.getroot()
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    names = []
    for geom in pads:
        hand, fruit = model.geom(geom).name, model.geom(obj).name
        if not hand:
            body = model.body(int(model.geom_bodyid[geom]))
            offset = int(geom - body.geomadr[0])
            node = next(n for n in root.iter("body") if n.get("name") == body.name)
            geoms = node.findall("geom")
            if len(geoms) != int(body.geomnum[0]) or geoms[offset].get("name"):
                raise ValueError(f"Cannot identify the unnamed physical pad on {body.name}")
            hand = guarded_pad_name(body.name, offset)
            geoms[offset].set("name", hand)
        pair = next((p for p in contact.findall("pair")
                     if {p.get("geom1"), p.get("geom2")} == {hand, fruit}), None)
        if pair is None:
            pair = ET.SubElement(contact, "pair", geom1=hand, geom2=fruit,
                                 **model_pair_attributes(model, geom, obj))
        gap = float(pair.get("gap", "0"))
        pair.set("margin", format(effective_margin_m + gap, ".16g"))
        names.append([hand, fruit])
    tree.write(output, encoding="utf8")
    return names


class SurfaceGuard:
    """Use measured loads and clearance to trim each digit's closure command."""

    def __init__(self, binding, initial_controls, margin_m, force_limit_n, *, allow_pad_touch=False):
        self.binding = binding
        self.initial = np.asarray(initial_controls, dtype=float)
        self.margin_m = margin_m
        self.force_limit_n = force_limit_n
        self.allow_pad_touch = allow_pad_touch
        self.factors = np.ones(len(binding.finger_names))
        hand = binding.hand
        groups = {entry["id"]: entry["joint_names"] for entry in hand.entry["finger_groups"]}
        self.finger_joints = [groups[name] for name in binding.finger_names]
        if hand.name == "robotiq_2f85":
            # The calibrated linkage has one close command shared by both jaws.
            self.control_owners = np.ones((len(binding.finger_names), len(hand.control_names)), dtype=bool)
        else:
            lookup = {name: i for i, name in enumerate(hand.joint_names)}
            self.control_owners = np.stack([
                np.any(np.abs(hand.control_inverse[[lookup[j] for j in joints]]) > 1e-8, axis=0)
                for joints in self.finger_joints])
        if not self.control_owners.any(axis=1).all():
            raise ValueError("A selected finger has no active native control")
        self.last_time = None

    def configure(self, model):
        _, _, self.object, _, hands, self.pads = native_contact_layout(model, self.binding)
        listed = {int(b if a == self.object else a) for a, b in zip(model.pair_geom1, model.pair_geom2)
                  if self.object in (a, b)}
        ct, ca = model.geom_contype, model.geom_conaffinity
        self.hands = sorted(g for g in hands if g in listed or ((ct[g] & ca[self.object]) | (ct[self.object] & ca[g])))
        body_slots = {int(model.jnt_bodyid[model.joint(name).id]): i
                      for i, names in enumerate(self.finger_joints) for name in names}
        self.slots = self.pads.copy()
        for gid in self.hands:
            if gid in self.slots:
                continue
            body = int(model.geom_bodyid[gid])
            while body and body not in body_slots:
                body = int(model.body_parentid[body])
            self.slots[gid] = body_slots.get(body)
        self.alternate = copy(model)
        self.alternate.opt.disableflags ^= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)

    def observe(self, model, data, *, measure_loads=True):
        if self.last_time == float(data.time):
            return self.observation
        if self.last_time is None:
            self.configure(model)
        self.last_time = float(data.time)
        gap_by_geom = dict.fromkeys(self.hands, DISTANCE_CAP_M)
        loads = np.zeros(len(self.factors))
        force = np.empty(6)
        for j, contact in enumerate(data.contact[:data.ncon]):
            a, b = int(contact.geom1), int(contact.geom2)
            if self.object not in (a, b):
                continue
            other = b if a == self.object else a
            if other not in gap_by_geom:
                continue
            gap_by_geom[other] = min(gap_by_geom[other], float(contact.dist))
            slot = self.slots[other]
            if slot is not None and measure_loads:
                mujoco.mj_contactForce(model, data, j, force)
                loads[slot] += max(0., float(force[0]))
        # Contact.dist is the real geom distance, independent of margin. For
        # unlisted contacts, query the physical closest surfaces up to the cap.
        nearby = np.linalg.norm(data.geom_xpos[self.hands] - data.geom_xpos[self.object], axis=1)
        nearby -= model.geom_rbound[self.hands] + model.geom_rbound[self.object]
        segment = np.empty(6)
        for i in np.flatnonzero(nearby < DISTANCE_CAP_M):
            hand = self.hands[i]
            if gap_by_geom[hand] < DISTANCE_CAP_M:
                continue
            first, second = sorted((hand, self.object), key=lambda g: model.geom_type[g])
            gap = mujoco.mj_geomDistance(model, data, first, second, DISTANCE_CAP_M, segment)
            if abs(gap) < 1e-10:
                gap = mujoco.mj_geomDistance(self.alternate, data, first, second, DISTANCE_CAP_M, segment)
            gap_by_geom[hand] = float(gap)
        finger_gaps = np.full(len(self.factors), DISTANCE_CAP_M)
        nonpad_finger_gaps = np.full(len(self.factors), DISTANCE_CAP_M)
        pad_gaps = np.full(len(self.factors), DISTANCE_CAP_M)
        palm_gap = DISTANCE_CAP_M
        for gid, gap in gap_by_geom.items():
            slot = self.slots[gid]
            if slot is None:
                palm_gap = min(palm_gap, gap)
            else:
                finger_gaps[slot] = min(finger_gaps[slot], gap)
                if gid in self.pads:
                    pad_gaps[slot] = min(pad_gaps[slot], gap)
                else:
                    nonpad_finger_gaps[slot] = min(nonpad_finger_gaps[slot], gap)
        self.observation = dict(minimum_gap_m=min(gap_by_geom.values()), finger_gaps_m=finger_gaps,
                                nonpad_finger_gaps_m=nonpad_finger_gaps, pad_gaps_m=pad_gaps,
                                palm_gap_m=palm_gap, finger_loads_n=loads)
        return self.observation

    def filter(self, model, data, nominal, *, reference=None):
        current = self.observe(model, data)
        force_excess = np.maximum(current["finger_loads_n"] / self.force_limit_n - 1., 0.)
        finger_gaps = current["nonpad_finger_gaps_m"] if self.allow_pad_touch else current["finger_gaps_m"]
        closest = np.minimum(finger_gaps, current["palm_gap_m"])
        buffer = .20 * self.margin_m
        proximity = np.maximum((buffer - closest) / buffer, 0.)
        if self.allow_pad_touch:
            pad_overlap = np.where(current["pad_gaps_m"] < 0., 1. - current["pad_gaps_m"] / buffer, 0.)
            proximity = np.maximum(proximity, pad_overlap)
        rate = .8 - 12. * force_excess - 18. * proximity
        self.factors = np.clip(self.factors + model.opt.timestep * np.clip(rate, -30., .8), 0., 1.)
        scale = np.where(self.control_owners, self.factors[:, None], 1.).min(axis=0)
        reference = self.initial if reference is None else reference
        return reference + scale * (nominal - reference)
