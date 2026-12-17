"""Generate G from common-wrist surface matches. No outcome or DOTs from F are inputs."""

from experiments.projected_dots.fit import ProjectedFitter
from experiments.projected_dots.generate import _diagnostic
from experiments.projected_dots.sites import update
from experiments.reachable_dots.generate import Trial, _fit, _verify
from experiments.workspace_dots import ARMS
from video_grasps.compare.refine_sites import targets

from .search import initial_sets
from .seeds import SurfaceSeeds


def generate(scene, prior, config):
    """Keep F's two IK starts, three branches, one DOT update and final gate."""
    if prior.n != len(scene.binding.finger_names):
        raise ValueError("Mismatched hand in paired comparison")
    fitter = ProjectedFitter(scene.model, scene.demo, scene.binding)
    seeds = SurfaceSeeds(scene, fitter)
    bank = seeds.workspace.bank
    report = {
        "collision": scene.audit,
        "item": scene.item,
        "evidence": scene.demo.variant_info,
        "fingers": prior.n,
        "workspace": {
            "samples_per_group": bank.samples,
            "groups": [[str(scene.binding.finger_names[i]) for i in group] for group in bank.groups],
        },
        "candidates": {},
        "searches": [],
        "trials": [],
    }
    initial, reason = initial_sets(seeds, config, report["candidates"])
    if reason:
        return dict(report, status=reason), None

    radius = config["radius_m"]
    trials = []
    for branch, parent in enumerate(initial[:3]):
        current, previous = parent, None
        for iteration, stage in enumerate(("initial", "projected"), 1):
            trial = _fit(scene, seeds, fitter, current, branch, stage, ARMS["F"]["steps"], previous)
            trials.append(trial)
            record = _diagnostic(trial, radius, iteration)
            # The common Proposal type uses this integer to look up the seed.
            # In G it identifies a matched configuration, not a 192-atlas row.
            record["workspace_index"] = record.pop("atlas_index")
            record["starts"][0]["workspace_seed"] = seeds.diagnostic
            record["normals_object"] = current.sites["normal"].tolist()
            record["source_frames"] = current.sites["frame"].tolist()
            report["trials"].append(record)
            if iteration == 1:
                previous = trial.pose
                current, stats = update(scene, seeds, config, parent, current, previous)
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

    index, winner = min(enumerate(trials), key=lambda pair: Trial.rank(pair[1]))
    parent = initial[winner.branch]
    verified = _verify(scene, fitter, winner, parent, radius)
    report.update(
        status="placed",
        branch=winner.branch,
        stage=winner.stage,
        selected_trial=index,
        projection=winner.pose["projection"],
        pose=verified,
        support=winner.proposal.support,
        initial_points_object_m=parent.sites["point"].tolist(),
        displacement_mm=(winner.proposal.move * radius * 1000).tolist(),
    )
    result = targets(scene.demo, scene.binding, winner.proposal.sites)
    result.update(reference_pose=scene.demo.pose.copy(), condition="after")
    return report, result
