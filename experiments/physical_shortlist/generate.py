"""Use the original D fitting, pose ranking, and contact/path checks after shortlisting."""

from dataclasses import replace

import numpy as np

from experiments.approach_dots.generate import _endpoint, _trials
from experiments.approach_dots.path import plan_path
from experiments.projected_dots.fit import ProjectedFitter
from experiments.reachable_dots.generate import _verify
from experiments.surface_workspace.seeds import SurfaceSeeds
from video_grasps.compare.refine_sites import targets

from . import ARMS, uncertainty
from .search import initial_sets


def _sensitivity(scene, trials, report, device):
    """Both arms get the same post-hoc stress test. It does not order IK solutions."""
    support = scene.placement.support
    centers = uncertainty.scenarios(support, scene.demo.vertices, ARMS["F"])
    values = uncertainty.scores(
        support,
        np.stack([t.proposal.sites["point"] for t in trials]),
        np.stack([t.proposal.sites["normal"] for t in trials]),
        centers,
        rotation=scene.demo.rotation,
        gravity=float(-scene.model.opt.gravity[2]),
        device=device,
    )
    report["test_centers_object_m"] = centers.tolist()
    errors = values[:, 0] if report["arm"] == "E" else values.max(axis=1)
    for record, row in zip(report["trials"], values, strict=True):
        record["test_errors"] = row.tolist()
    report["candidates"]["best_verified"] = min(
        (float(errors[i]) for i, t in enumerate(trials) if t.pose["passed"]), default=None
    )
    return values, errors


def generate(scene, config, arm, device="cuda:0"):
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
    initial, reason = initial_sets(seeds, config, report["candidates"], arm, device)
    if reason:
        return dict(report, status=reason), None, None
    trials = _trials(scene, config, fitter, seeds, initial, report)
    report["fits"] = sum(len(t.poses) for t in trials)
    report["verified_sets"] = sum(bool(t.pose["passed"]) for t in trials)
    values, errors = _sensitivity(scene, trials, report, device)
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
        report["candidates"].update(
            selected_error=float(errors[i]),
            nominal_selected=float(values[i, 0]),
            worst_selected=float(values[i].max()),
        )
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
