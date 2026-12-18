"""Synthetic continuation and GPU batching tests without touching experiment outputs."""

import fcntl
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from experiments.online_force import full_friction, study
from experiments.parallel_force import __main__ as runner
from video_grasps.files import digest
from video_grasps.gpu_lift.synthetic import cube


class ParallelTests(unittest.TestCase):
    def test_partial_and_retry(self):
        jobs = full_friction.expand([{"case": "box/0", "fingers": 2}, {"case": "box/0", "fingers": 3}])
        done = {study.trial_key(jobs[0]): {"status": "ok"}, study.trial_key(jobs[1]): {"status": "error"}}
        self.assertEqual(list(runner.pending(jobs, done, 4, False)), [jobs[2:4], jobs[4:]])
        self.assertEqual(
            list(runner.pending(jobs, done, 2, True)), [jobs[1:3], jobs[3:4], jobs[4:6], jobs[6:]]
        )

    @unittest.skipUnless(find_spec("mujoco_warp") and find_spec("warp"), "CUDA environment")
    def test_guarded_resume(self):
        import warp as wp

        wp.config.quiet = True
        if not wp.is_cuda_available():
            self.skipTest("CUDA not available")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = cube(root / "box")
            case.loads = np.array([[1.0, 1.0]])
            case.report = {"weight_n": 0.12 * 9.81}
            selection = case.folder / "selection.json"
            selection.write_text("{}")
            job = {
                "case": "box/0",
                "fingers": 2,
                "folder": str(case.folder),
                "selection_sha": digest(selection),
            }
            # One prior checkpoint from the serial driver. The other three
            # levels belong in one batch. Also exercise a full eight-world batch.
            prior = dict(job, case="box/1")
            cfg = {
                "method": study.FULL_METHOD,
                "planning_mu": 0.62,
                "hardware": {"device": "cuda:0"},
                "jobs": full_friction.expand([prior, job]),
                "population": [dict(item, placed=True, G_dot=True) for item in (prior, job)],
            }
            dest = root / "run"
            dest.mkdir()
            study.checkpoint(dest / "config.json", cfg)
            sha = digest(dest / "config.json")
            opts = runner.arguments(["--output", str(dest), "--resume"])
            with (dest / ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(SystemExit):
                    runner.resume(opts)
            with (
                patch.object(study, "plan", return_value=cfg),
                patch.object(study, "load_prepared", return_value=case),
            ):
                first = cfg["jobs"][0]
                work = dest / "serial"
                work.mkdir()
                with wp.ScopedDevice("cuda:0"):
                    row = study.run_pair(first, work, ac=True)
                row["work"] = work.name
                p = study.trial_path(dest, first)
                p.parent.mkdir(parents=True)
                study.checkpoint(
                    p,
                    {
                        "case": first["case"],
                        "fingers": 2,
                        "mu": 0.8,
                        "config": sha,
                        "result": row,
                        "trace_sha": digest(work / "batch.npz"),
                    },
                )
                before = digest(p)
                runner.resume(opts)
                self.assertEqual(digest(p), before)
                with patch.object(runner, "run_group", side_effect=AssertionError("unexpected rerun")):
                    runner.resume(opts)
                _, done = study.restore(dest, True)
                self.assertEqual(len(done), 8)
                for (name, _, mu), result in done.items():
                    self.assertEqual(result["status"], "ok")
                    self.assertEqual(result["qp_count"], 185)
                    self.assertTrue(result["A_strict_8"] and result["C_strict_8"])
                    if result["work"] == "serial":
                        continue
                    self.assertEqual(
                        result["gpu_levels"], "0.8,1.0,1.2,1.4" if name == "box/0" else "1.0,1.2,1.4"
                    )
                    with np.load(dest / result["work"] / "batch.npz") as z:
                        np.testing.assert_allclose(z["dot_object_pair_friction"][:, :2], mu)
                        np.testing.assert_array_equal(z["goals"][0], z["goals"][1])
                        np.testing.assert_array_equal(z["position"][0, :376], z["position"][1, :376])
                        np.testing.assert_allclose(z["C_qp_normal_n"].sum(axis=1), 2.0, atol=1e-7)
                        if mu == 0.8:
                            with np.load(work / "batch.npz") as old:
                                self.assertEqual(set(z.files), set(old.files))
                                np.testing.assert_allclose(z["position"], old["position"], atol=1e-4)
                self.assertEqual(digest(dest / "config.json"), sha)


if __name__ == "__main__":
    unittest.main()
