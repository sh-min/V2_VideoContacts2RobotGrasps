"""Apply C's unchanged scoring, constrained IK, DOT updates and publication checks."""

from functools import cached_property

import numpy as np

from experiments.contact_ik.solver import _Geometry
from experiments.projected_dots.generate import generate as projected

from . import ARMS, DEFAULT_SAMPLES
from .workspace import workspace_for


class WorkspacePrior:
    """Only replace the first IK seed. Keep proposal ranking identical across arms."""

    def __init__(self, scene, prior, samples):
        self.scene = scene
        self.evaluate = prior.evaluate
        self.samples = samples
        self.diagnostics = []

    @cached_property
    def workspace(self):
        binding = self.scene.binding
        return workspace_for(
            len(binding.finger_names), binding.hand.entry["source"]["model_sha256"], self.samples
        )

    @cached_property
    def geo(self):
        return _Geometry(self.scene.model, self.scene.demo, self.scene.binding)

    def seed(self, points, normals, index, pose):
        # The old index is recorded by the common shortlist scorer, but is
        # deliberately not used to construct the hand or select a seed here.
        if not np.array_equal(pose, self.scene.demo.pose):
            raise ValueError("Unexpected object pose in workspace search")
        world = points @ pose[:3, :3].T + pose[:3, 3]
        outward = normals @ pose[:3, :3].T
        start, diagnostic = self.workspace.seed(self.geo, world, outward)
        self.diagnostics.append(diagnostic)
        return start


def generate(scene, prior, config, *, arm, samples=DEFAULT_SAMPLES):
    settings = ARMS[arm]
    workspace = settings["seed"] == "workspace"
    init = WorkspacePrior(scene, prior, samples) if workspace else prior
    report, targets = projected(scene, init, config, branches=3, steps=settings["steps"], rounds=2)
    if workspace and report["trials"]:
        report["workspace"] = {
            "samples_per_group": samples,
            "groups": [
                [str(scene.binding.finger_names[i]) for i in group] for group in init.workspace.bank.groups
            ],
        }
        for trial, diagnostic in zip(report["trials"], init.diagnostics, strict=True):
            trial["starts"][0]["workspace_seed"] = diagnostic
    return report, targets
