"""Select DOTs and one shared, independently rechecked native hand pose."""

from dataclasses import dataclass

import numpy as np

from experiments.dot_reachability.solver import starts
from video_grasps.compare.refine_sites import targets
from video_grasps.stage03_surface_targets.dot_sets import screen, separate

from .fit import Fitter
from .proposals import Proposal, attention, initial_sets, refine


@dataclass
class Trial:
    proposal: Proposal
    branch: int
    stage: str
    poses: list

    @property
    def pose(self):
        return min(self.poses, key=lambda p: (not p["passed"], p["score"]))

    def rank(self):
        # Prefer a verified pose, then static balance. No equilibrium veto.
        p = self.proposal
        return (not self.pose["passed"], not p.support["balanced"], p.cost + 0.25 * self.pose["score"])

    def diagnostic(self, radius):
        p = self.proposal
        return {
            "branch": self.branch,
            "stage": self.stage,
            "atlas_index": p.atlas_index,
            "video_cost": p.temporal,
            "reach_cost": p.reach,
            "physics_cost": p.physics,
            "kp_cost": p.attention,
            "balanced": p.support["balanced"],
            "residual": p.support["residual"],
            "displacement_mm": (p.move * radius * 1000).tolist(),
            "starts": [
                {"passed": a["passed"], "failed": a["failed"], "score": a["score"]} for a in self.poses
            ],
        }


def _fit(scene, prior, fitter, option, branch, stage, steps, previous=None):
    p, n = option.sites["point"], option.sites["normal"]
    atlas = prior.seed(p, n, option.atlas_index, scene.demo.pose)
    # Both starts are always fitted. The second follows the parent pose on a move.
    if previous is None:
        wrist, fraction = next(starts(fitter.geo, scene.demo.world(p)))
        other = fitter.center_seed(p, n, (wrist, fitter.geo.lo + fraction * fitter.geo.span))
    else:
        other = np.asarray(previous["wrist"]), np.asarray(previous["controls"])
    poses = [fitter.fit(p, n, start, steps) for start in (atlas, other)]
    return Trial(option, branch, stage, poses)


def _verify(scene, fitter, trial, parent, radius):
    """The final contact set must be valid at its saved pose, including after any movement."""
    sites = trial.proposal.sites
    p, n = sites["point"], sites["normal"]
    demo, placement = scene.demo, scene.placement
    count = len(scene.binding.finger_names)
    checked = screen(sites, demo.vertices, demo.faces, placement)
    if (
        p.shape != (count, 3)
        or not (checked["reason"] == "ok").all()
        or not separate(p, checked["center"], placement.radius_m)
        or not np.allclose(checked["center"], sites["center"], rtol=0, atol=1e-9)
        or np.any(np.linalg.norm(p - parent.sites["point"], axis=1) > radius + 1e-9)
    ):
        raise ValueError("Final DOTs failed the mesh, sphere or displacement check")
    pose = trial.pose
    verified = fitter.check(p, n, np.asarray(pose["wrist"]), np.asarray(pose["controls"]))
    if not verified["passed"] or verified["failed"]:
        raise ValueError("Final DOTs cannot reproduce the reported closed pose")
    return verified


def generate(scene, prior, config, *, branches, steps):
    """Never publish targets for a failed search or reuse an older method's DOTs."""
    report = {
        "collision": scene.audit,
        "item": scene.item,
        "evidence": scene.demo.variant_info,
        "fingers": len(scene.binding.finger_names),
        "candidates": {},
        "searches": [],
    }
    initial, reason = initial_sets(scene, prior, config, report["candidates"])
    if reason:
        return dict(report, status=reason), None

    fitter = Fitter(scene.model, scene.demo, scene.binding)
    parents = initial[:branches]
    trials = []
    shifted = []
    for branch, parent in enumerate(parents):
        trial = _fit(scene, prior, fitter, parent, branch, "initial", steps)
        trials.append(trial)
        moved, stats = refine(scene, prior, config, parent, trial.pose)
        report["searches"].append(stats)
        if moved is not None:
            shifted.append((branch, moved))
    if shifted:
        attention(scene, config, [p for _, p in shifted])
        for branch, moved in shifted:
            trials.append(_fit(scene, prior, fitter, moved, branch, "moved", steps, trials[branch].pose))

    radius = config["radius_m"]
    report["trials"] = [trial.diagnostic(radius) for trial in trials]
    report["fits"] = sum(len(t.poses) for t in trials)
    report["verified_sets"] = sum(t.pose["passed"] for t in trials)
    if not report["verified_sets"]:
        closest = min((pose for t in trials for pose in t.poses), key=lambda a: a["score"])
        report["closest_failed"] = closest["failed"]
        report["closest_metrics"] = {
            k: closest[k]
            for k in (
                "max_pad_mm",
                "max_local_gap_mm",
                "max_abs_gap_mm",
                "max_angle_deg",
                "pad_mm",
                "local_gap_mm",
                "angle_deg",
                "gap_mm",
                "surface_valid",
                "self_collision_mm",
                "nonpad_mm",
                "table_mm",
                "max_joint_excess_deg",
                "coupling_ok",
            )
        }
        report["closest_metrics"]["finger_names"] = list(scene.binding.finger_names)
        return dict(report, status="no_verified_pose"), None

    winner = min(trials, key=Trial.rank)
    parent = parents[winner.branch]
    pose = _verify(scene, fitter, winner, parent, radius)
    report.update(
        status="placed",
        branch=winner.branch,
        stage=winner.stage,
        pose=pose,
        support=winner.proposal.support,
        initial_points_object_m=parent.sites["point"].tolist(),
        displacement_mm=(winner.proposal.move * radius * 1000).tolist(),
    )
    result = targets(scene.demo, scene.binding, winner.proposal.sites)
    result.update(reference_pose=scene.demo.pose.copy(), condition="after")
    return report, result
