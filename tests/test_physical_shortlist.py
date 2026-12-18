"""Shortlisting policy, reach constraints and the identical Q15 handoff on a synthetic box."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import test_reachable_dots as synthetic

from experiments.approach_dots import study
from experiments.dot_reachability.models import CALIBRATION
from experiments.physical_shortlist import ARMS, search, worker
from experiments.physical_shortlist.__main__ import arguments


class TestRanking(unittest.TestCase):
    def test_fronts_crowding_ties_and_invalid_input(self):
        pick = search.pareto_indices
        costs = np.arange(40)
        scores = 40 - costs
        for k in (3, 24):
            selected = pick(costs, scores, k)
            self.assertEqual(len(set(selected)), k)
            self.assertIn(0, selected)
            self.assertIn(39, selected)
        np.testing.assert_array_equal(pick([2, 1, 2], [2, 1, 3], 2), [1, 0])
        np.testing.assert_array_equal(pick([1, 1, 1, 2], [3, 3, 3, 2], 2), [0, 3])
        np.testing.assert_array_equal(pick([0, 0, 0], [0, 0, 0], 2), [0, 1])
        with self.assertRaises(ValueError):
            pick([0, 0], [np.nan, 1], 1)
        self.assertNotEqual(arguments([]).output, arguments(["--cohort", "failed"]).output)
        self.assertEqual(arguments([]).cohort, "under8")
        self.assertEqual(arguments([]).arms, ["E", "F"])

    def test_worst_case_survives_both_prunings_with_disjoint_contacts(self):
        # The only candidate robust to the second hypothesis is last in D cost.
        # 12 wrists x 4 sets -> 3 per wrist -> 24 distinct sets overall.
        fake = SimpleNamespace(
            scene=SimpleNamespace(placement=SimpleNamespace(support=object())),
            measure=lambda *_: (None, None, 0.0),
        )
        sites = {"point": np.arange(96 * 3).reshape(96, 3), "normal": np.zeros((96, 3))}
        groups = []
        for w in range(12):
            ids = np.arange(8 * w, 8 * w + 8).reshape(4, 2)
            cost = np.arange(4, dtype=float) + w * 4
            groups.append((w, ids, ids, np.zeros(4), cost, cost))
        scores = np.column_stack([np.linspace(0.01, 0.2, 48), np.linspace(0.9, 0.8, 48)])
        scores[-1, 1] = 0.21
        for count in (1, 2):
            log = {}
            with patch.object(search.uncertainty, "scores", return_value=scores[:, :count]):
                options = search._screen(
                    fake,
                    groups,
                    [np.eye(3)] * 12,
                    [np.zeros(3)] * 12,
                    sites,
                    24,
                    np.zeros((count, 3)),
                    log,
                    {},
                    "cpu",
                )
            self.assertEqual(len(options), 24)
            self.assertEqual(log["best_pool"], log["best_24"])
            self.assertEqual(any(q.ids[0] == 94 for q in options), count == 2)
            self.assertEqual(log["best_24"], 0.01 if count == 1 else 0.21)


@unittest.skipUnless(
    find_spec("warp")
    and (synthetic.MODELS / "ranked.json").is_file()
    and (CALIBRATION / "native_linkage_table.npz").is_file(),
    "Native assets and CUDA required",
)
class TestHandoff(unittest.TestCase):
    def test_frozen_prefix_then_nominal_q15_for_both_arms(self):
        import warp as wp

        if not wp.is_cuda_available():
            self.skipTest("CUDA unavailable")
        fixture = synthetic.TestGeneration()
        self.addCleanup(fixture.doCleanups)
        original, _, config = fixture.case()
        with TemporaryDirectory() as tmp, wp.ScopedDevice("cuda:0"):
            root = Path(tmp)
            _, frozen = study._settle(root, original, {})
            prefix = next(root.glob("settled/*/*/*/state.npz"))
            job = {
                "case": original.item["case"],
                "fingers": 2,
                "record": "fixture",
                "prefix": str(prefix),
                "prefix_sha256": study.digest(prefix),
            }
            with patch(
                "experiments.settle_first.isolated.run", side_effect=AssertionError("settle replayed")
            ):
                scene, state = worker.restore(original, job)
            nominal = scene.placement.support.com.copy()
            for arm in ARMS:
                row = worker.evaluate(root, job, arm, "sha", scene, state, config, "cuda:0")
                self.assertEqual(study.cached(root, job, arm, "sha"), row)
                self.assertTrue(row["placed"] and row["strict_8"])
                self.assertEqual(row["best_pool"], row["best_24"])
                self.assertEqual(row["scenario_count"], 1 if arm == "E" else 7)
                self.assertGreaterEqual(row["worst_selected"], row["nominal_selected"])
                self.assertEqual(
                    row["selected_error"], row["worst_selected" if arm == "F" else "nominal_selected"]
                )
                folder = study.base.folder(root / arm, job)
                with np.load(folder / "lift/batch.npz") as batch, np.load(folder / "approach.npz") as path:
                    np.testing.assert_array_equal(batch["free_state"], frozen["free_state"])
                    np.testing.assert_array_equal(batch["com_body"], nominal)
                    np.testing.assert_array_equal(path["point_object"], batch["point_object"])
            with self.assertRaisesRegex(ValueError, "prefix"):
                worker.restore(original, dict(job, prefix_sha256="changed"))
