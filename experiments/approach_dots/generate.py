"""Select the best *jointly* reachable DOT set at the settled object pose."""

from dataclasses import replace

import numpy as np

from experiments.projected_dots.fit import ProjectedFitter
from experiments.projected_dots.generate import _diagnostic
from experiments.projected_dots.sites import update
from experiments.reachable_dots.generate import _fit, _verify
from experiments.surface_workspace.seeds import SurfaceSeeds
from video_grasps.compare.refine_sites import targets

from . import ARMS, BRANCHES, STEPS
from .path import plan_path
from .physics import lift_details, offset_mm
from .search import initial_sets


def _trials(scene, config, fitter, seeds, initial, report):
    radius = config["radius_m"]
    trials = []
    for branch, parent in enumerate(initial[:BRANCHES]):
        current, previous = parent, None
        for i, stage in enumerate(("initial", "projected"), 1):
            p, n = current.sites["point"], current.sites["normal"]
            details = lift_details(
                scene.placement.support,
                p,
                n,
                rotation=scene.demo.rotation,
                gravity=float(-scene.model.opt.gravity[2]),
            )
            details["offset_mm"] = float(offset_mm(scene.placement.support, p, scene.demo.rotation))
            trial = _fit(scene, seeds, fitter, current, branch, stage, STEPS, previous)
            trials.append(trial)
            record = _diagnostic(trial, radius, i)
            record["workspace_index"] = record.pop("atlas_index")
            record["starts"][0]["workspace_seed"] = seeds.diagnostic
            record.update(
                normals_object=n.tolist(), source_frames=current.sites["frame"].tolist(), predicted=details
            )
            report["trials"].append(record)
            if i == 1:
                previous = trial.pose
                current, stats = update(scene, seeds, config, parent, current, previous)
                report["searches"].append(dict(stats, branch=branch, after_round=i))
                if not stats["changed"]:
                    break
    return trials


def _endpoint(trajectory, pose, reference, sites):
    for key in ("wrist", "controls", "joint_positions"):
        if not np.allclose(trajectory[key][-1], pose[key], rtol=0, atol=1e-9):
            raise ValueError(f"Approach misses verified {key}")
    for key, value in (
        ("reference_pose", reference),
        ("point_object", sites["point"]),
        ("normal_object", sites["normal"]),
        ("joint_names", pose["joint_names"]),
    ):
        if not np.array_equal(trajectory[key], value):
            raise ValueError(f"Approach changed {key}")


def generate(scene, config, arm, device="cuda:0"):
    """Rank feasible poses from both starts, stopping at the first path witness."""
    fitter = ProjectedFitter(scene.model, scene.demo, scene.binding)
    seeds = SurfaceSeeds(scene, fitter)
    bank = seeds.workspace.bank
    report = {
        "arm": arm,
        "collision": scene.audit,
        "item": scene.item,
        "evidence": scene.demo.variant_info,
        "fingers": len(scene.binding.finger_names),
        "settled_pose": scene.demo.pose.tolist(),
        "workspace": {
            "samples_per_group": bank.samples,
            "groups": [[str(scene.binding.finger_names[i]) for i in group] for group in bank.groups],
        },
        "candidates": {},
        "searches": [],
        "trials": [],
        "approaches": [],
    }
    initial, reason = initial_sets(seeds, config, report["candidates"], **ARMS[arm], device=device)
    if reason:
        return dict(report, status=reason), None, None

    trials = _trials(scene, config, fitter, seeds, initial, report)
    report["fits"] = sum(len(t.poses) for t in trials)
    report["verified_sets"] = sum(bool(t.pose["passed"]) for t in trials)
    feasible = []
    for i, trial in enumerate(trials):
        for j, pose in enumerate(trial.poses):
            if pose["passed"]:
                candidate = replace(trial, poses=[pose])
                feasible.append((candidate.rank(), i, j, candidate))
    if not feasible:
        i = min(range(len(trials)), key=lambda k: trials[k].pose["score"])
        pose = trials[i].pose
        report.update(
            status="no_verified_pose",
            closest_trial=i,
            closest_failed=pose["failed"],
            closest_metrics=dict(pose, finger_names=list(scene.binding.finger_names)),
        )
        return report, None, None

    for _, i, j, candidate in sorted(feasible):
        parent = initial[candidate.branch]
        verified = _verify(scene, fitter, candidate, parent, config["radius_m"])
        sites = candidate.proposal.sites
        diag, path = plan_path(fitter, sites["point"], sites["normal"], verified)
        report["approaches"].append(dict(diag, trial=i, start=j))
        if diag["passed"] != (path is not None):
            raise ValueError("Inconsistent trajectory witness")
        if path is None:
            continue
        _endpoint(path, verified, scene.demo.pose, sites)
        report.update(
            status="placed",
            branch=candidate.branch,
            stage=candidate.stage,
            selected_trial=i,
            selected_start=j,
            projection=candidate.pose["projection"],
            pose=verified,
            support=candidate.proposal.support,
            initial_points_object_m=parent.sites["point"].tolist(),
            displacement_mm=(candidate.proposal.move * config["radius_m"] * 1000).tolist(),
        )
        result = targets(scene.demo, scene.binding, sites)
        result.update(reference_pose=scene.demo.pose.copy(), condition="after")
        return report, result, path

    failed = sorted({reason for diag in report["approaches"] for reason in diag["failed"]})
    return dict(report, status="no_approach_path", closest_failed=failed), None, None
