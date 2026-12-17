"""Alternate constrained hand IK with updates on the collision and material meshes."""

from experiments.reachable_dots.generate import Trial, _fit, _verify
from experiments.reachable_dots.proposals import initial_sets
from video_grasps.compare.refine_sites import targets

from .fit import ProjectedFitter
from .sites import update


def _diagnostic(trial, radius, iteration):
    record = trial.diagnostic(radius)
    record["round"] = iteration
    record["points_object_m"] = trial.proposal.sites["point"].tolist()
    for row, pose in zip(record["starts"], trial.poses, strict=True):
        row.update(projection=pose["projection"], nfev=pose["nfev"])
    return record


def generate(scene, prior, config, *, branches, steps, rounds=2):
    """Use only this method's trials, irrespective of the outcome in B."""
    if rounds < 1 or branches < 1 or steps < 4:
        raise ValueError("Expected positive rounds, branches and at least four IK evaluations")
    report = {
        "collision": scene.audit,
        "item": scene.item,
        "evidence": scene.demo.variant_info,
        "fingers": len(scene.binding.finger_names),
        "candidates": {},
        "searches": [],
        "trials": [],
    }
    initial, reason = initial_sets(scene, prior, config, report["candidates"])
    if reason:
        return dict(report, status=reason), None

    fitter = ProjectedFitter(scene.model, scene.demo, scene.binding)
    radius = config["radius_m"]
    trials = []
    for branch, parent in enumerate(initial[:branches]):
        current, previous = parent, None
        for iteration in range(1, rounds + 1):
            stage = "initial" if iteration == 1 else "projected"
            trial = _fit(scene, prior, fitter, current, branch, stage, steps, previous)
            trials.append(trial)
            report["trials"].append(_diagnostic(trial, radius, iteration))
            if iteration == rounds:
                break
            # Never reset the displacement limit at a later iteration.
            previous = trial.pose
            current, stats = update(scene, prior, config, parent, current, previous)
            report["searches"].append(dict(stats, branch=branch, after_round=iteration))
            if not stats["changed"]:
                break

    report["fits"] = sum(len(t.poses) for t in trials)
    report["verified_sets"] = sum(t.pose["passed"] for t in trials)
    if not report["verified_sets"]:
        i = min(range(len(trials)), key=lambda k: trials[k].pose["score"])
        closest = trials[i].pose
        report.update(
            status="no_verified_pose",
            closest_trial=i,
            closest_failed=closest["failed"],
            closest_metrics=dict(closest, finger_names=list(scene.binding.finger_names)),
        )
        return report, None

    winner = min(trials, key=Trial.rank)
    parent = initial[winner.branch]
    # Recheck the *same* DOTs and motor commands with B's unmodified screen
    # and physical tests. Never substitute the estimated separated points.
    checked = _verify(scene, fitter, winner, parent, radius)
    report.update(
        status="placed",
        branch=winner.branch,
        stage=winner.stage,
        selected_trial=next(i for i, trial in enumerate(trials) if trial is winner),
        projection=winner.pose["projection"],
        pose=checked,
        support=winner.proposal.support,
        initial_points_object_m=parent.sites["point"].tolist(),
        displacement_mm=(winner.proposal.move * radius * 1000).tolist(),
    )
    result = targets(scene.demo, scene.binding, winner.proposal.sites)
    result.update(reference_pose=scene.demo.pose.copy(), condition="after")
    return report, result
