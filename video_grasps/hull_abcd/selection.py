"""One shortlist per hand and arm. No settling, position search or second selector."""

from collections import Counter

import numpy as np

from ..compare import recovery, refine_sites, surface_sites
from ..compare.inputs import MissingSite, NoSeparatedSet
from ..stage03_surface_targets.dot_sets import separate, shortlist
from . import geometry


def anchors(demo, binding, sites, source):
    if source == "hull":
        # Reproduce the unrefined Stage 1 anchor without evaluating the old set's LP.
        try:
            choices, costs, _ = demo.target_candidates(
                binding, weights=demo.variant_weights
            )
            indices = demo.target_indices(binding, choices, costs)
        except (MissingSite, NoSeparatedSet):
            return None  # As in Stage 1, anchors are optional for the single shortlist.
        return demo.vertices[demo.hull_ids[indices]]

    # Identical object-frame video prior in B/C/D, independent of the collider,
    # normals, table clearance and any previous trial's winner.
    points = sites["point"]
    if not hasattr(demo, "material_prior"):
        demo.material_prior = {}
        for i, (cloud, _) in enumerate(demo.clouds):
            if len(cloud):
                scores, _ = demo.site_costs(
                    i, points, np.zeros_like(points), demo.variant_weights
                )
                demo.material_prior[i] = points[scores.argmin()]
    return np.stack(
        [demo.material_prior[i] for i in binding.hand.entry["human_fingers"]]
    )


def select(demo, binding, sites, placement, source, item, config):
    roles = binding.hand.entry["human_fingers"]
    missing = [int(role) for role in roles if not len(demo.clouds[role][0])]
    report = {
        "screening": dict(Counter(sites["reason"].tolist())),
        "missing_roles": missing,
        "evidence": demo.variant_info,
        "anchor": "v2" if source == "hull" else "material_video",
        "selector": "KP",
    }
    if missing:
        return None, dict(report, status="missing_evidence")
    if not np.any(sites["reason"] == "ok"):
        return None, dict(report, status="missing_site")
    prior = anchors(demo, binding, sites, source)
    pool = surface_sites.digit_pool(
        demo, sites, roles, demo.variant_weights, placement.radius_m
    )
    ix, costs, stats = shortlist(
        pool,
        len(roles),
        placement.radius_m,
        placement.support,
        anchors=prior,
        options=config["options"],
        budget=config["budget"],
    )
    report.update(stats)
    if ix is None:
        return None, report
    ranking = recovery.rank(
        config,
        binding,
        item,
        pool["point"][ix],
        pool["normal"][ix],
        costs,
        placement.support,
    )
    chosen = ix[ranking["winner"]]
    pick = {
        key: pool[key][chosen]
        for key in ("point", "normal", "tri", "bary", "frame", "center", "offset")
    }
    points, normals = pick["point"], pick["normal"]
    check = placement.check(points, normals)
    if (
        points.shape != (len(roles), 3)
        or not check["valid"].all()
        or not separate(points, pick["center"], placement.radius_m)
        or not np.allclose(check["centers_object_m"], pick["center"], atol=1e-9, rtol=0)
    ):
        raise ValueError("Selected set failed the final clearance check")
    targets = refine_sites.targets(demo, binding, pick)
    report.update(
        status="placed",
        ranking=ranking,
        shortlist_size=len(ix),
        prior_points=None if prior is None else prior.tolist(),
    )
    return targets, report


def measure(targets, report, support):
    """Only this stage evaluates the selected DOTs. The resulting forces never change them."""
    if targets is None:
        return {"group": report["status"], "placed": False}
    p, n = targets["point_object"], targets["normal_object"]
    roles = list(targets["human_fingers"])
    thumb = roles.index(0)
    cosine = float((n @ n[thumb]).min())
    result = support.solve(p, n)
    force, wrench = geometry.direction_feasibility(p, n, support)
    if result["balanced"]:
        group = "balanced"
    elif not force:
        group = "force_direction"
    elif not wrench:
        group = "torque"
    else:
        group = "load_limits"
    report.update(
        support=result,
        com_m=support.com.tolist(),
        weight_up_object_n=support.weight_up.tolist(),
        object_radius_m=support.length_m,
        mu=support.mu,
        min_normal_n=support.min_normal_n,
        force_limit_n=support.limit_n,
    )
    return {
        "group": group,
        "placed": True,
        "opposed": cosine < 0,
        "angle_deg": float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))),
        "force_possible": force,
        "wrench_possible": wrench,
        "balanced": result["balanced"],
        "residual": result["residual"],
        "peak_normal_n": result["peak_normal_n"],
        "force_error_n": result["force_error_n"],
        "torque_error_nm": result["torque_error_nm"],
    }
