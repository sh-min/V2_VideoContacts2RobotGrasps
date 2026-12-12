"""Stage contracts without stepping physics or starting an optimizer."""
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from video_grasps.files import save_npz
from video_grasps.stage02_fingertips import bind_pads
from video_grasps.stage03_surface_targets.surface import ObjectSurface
from video_grasps.stage03_surface_targets.targets import _representative, surface_targets
from video_grasps.stage04_approach import (ApproachProgressReward, ApproachRewardSettings, AssignedPadReward,
                                            digit_features, project_approach)
from video_grasps.stage05_lift import DotLiftObserver, DotScene, LiftCriteria, LiftEvidence
from video_grasps.stage05_lift.episode import check_approach_phases, object_fingerprint
from video_grasps.stage05_lift.tabletop import prepare_tabletop
from video_grasps.stage06_robot_hand import replay_episode


class GeometryTests(unittest.TestCase):
    def test_original_surface_triangle_and_robot_witness(self):
        vertices = np.array([[0., 0., 0.], [.1, 0., 0.], [0., .1, 0.], [0., 0., .1]])
        hull = ConvexHull(vertices)
        faces = np.vstack(([0, 0, 0], hull.simplices))
        mesh = ObjectSurface(vertices, faces, hull.equations)
        samples = np.array([[.02, .02, -.001], [.02, .02, .012]])
        candidates = mesh.candidates(samples, .002, .001)
        np.testing.assert_array_equal(candidates["status"], [1, 2])
        tri = vertices[faces[candidates["triangle_id"]]]
        np.testing.assert_allclose(np.einsum("ni,nij->nj", candidates["barycentric"], tri), candidates["point_object"])
        np.testing.assert_allclose(candidates["robot_point_object"], samples)

    def test_direct_correspondence_has_priority(self):
        samples = np.array([[0, 0, 0], [.01, .02, 0], [0, .03, 0]])
        self.assertEqual(_representative(samples, np.array([.005, .001, .004])), 1)
        self.assertEqual(_representative(samples, np.array([.005, .007, .004])), 2)

    def test_geometry_provenance_follows_the_clip(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_npz(root / "geometry.npz", {"source_frame_ids": [1]})
            save_npz(root / "trajectory.npz", {"source_frame_ids": [1]})
            save_npz(root / "dots.npz", {"geometry_sha256": "different"})
            with self.assertRaisesRegex(ValueError, "same conversion"):
                surface_targets(root, root / "dots.npz", 1, pad_neighborhood_m=.01)

    def test_features_scale_with_object_and_preserve_digit_order(self):
        pads = np.array([[0., 0., 0.], [.1, 0., 0.]])
        goals = np.array([[.02, 0., 0.], [.08, 0., 0.]])
        features = digit_features(pads, goals, goals, pads, [.25, .5], .1)
        np.testing.assert_allclose(features[:, 0], [.2, -.2])
        np.testing.assert_allclose(features[:, 3:9], 0.)
        np.testing.assert_allclose(features[:, 9], [.25, .5])

    def test_shared_reward_matches_assigned_pads_for_all_hand_sizes(self):
        for count in range(2, 6):
            targets = np.zeros((count, 3))
            far = targets + [.08, 0., 0.]
            zero, loads = np.zeros(count), np.ones(count)
            tracker = AssignedPadReward(targets)
            self.assertEqual(tracker.observe(0., far, zero, zero, airborne=False), 0.)
            self.assertGreater(tracker.observe(.1, targets, loads, loads, airborne=False), 0.)
            self.assertEqual(tracker.metrics()["assigned_pad_matched_count"], count)
            self.assertEqual(tracker.observe(.2, targets, loads, loads, airborne=False), 0.)
            loads[0] = tracker.settings.force_cap_n * 2.
            self.assertLess(tracker.observe(.3, targets, loads, loads, airborne=False), 0.)
            self.assertEqual(tracker.metrics()["assigned_pad_matched_count"], count - 1)

    def test_moving_reference_cannot_reward_stationary_digits(self):
        pads = np.zeros((3, 3))
        far = pads + [.08, 0., 0.]
        guide = ApproachProgressReward(.05)
        self.assertEqual(guide.advance(pads, pads, far), 0.)
        self.assertEqual(guide.advance(pads, pads, pads), 0.)
        self.assertGreater(ApproachProgressReward(.05).advance(far, pads, pads), 0.)
        schedule = ApproachRewardSettings()
        self.assertGreater(schedule.weight(0, 100), schedule.weight(50, 100))
        self.assertEqual(schedule.weight(100, 100), 0.)

    @unittest.skipUnless(os.getenv("CGR_MODEL_DIR"), "Set CGR_MODEL_DIR to prepared native hands")
    def test_native_material_points_and_joint_bounded_approach(self):
        from grasp_retargeting.native_hands import HAND_IDS, NativeHand
        for name in HAND_IDS:
            hand = NativeHand(name)
            binding = bind_pads(hand)
            self.assertEqual(len(binding.finger_names), hand.entry["finger_count"])
            np.testing.assert_allclose(np.linalg.norm(binding.normals_body, axis=1), 1.)
            if name == "shadow_dexee":
                hand.set_qpos(hand.controls_to_qpos(hand.centre))
                rot = hand.data.xmat[binding.body_ids].reshape(-1, 3, 3)
                initial = hand.data.xpos[binding.body_ids] + np.einsum("nij,nj->ni", rot, binding.points_body)
                requested = np.stack([initial, initial + [.01, 0., 0.]])
                actual, path = project_approach(binding, np.eye(4), hand.centre, [0., .02], requested)
                np.testing.assert_allclose(actual[0], initial, atol=1e-9)
                self.assertTrue(np.all(path.controls >= hand.control_bounds[:, 0] - 1e-9))
                self.assertTrue(np.all(path.controls <= hand.control_bounds[:, 1] + 1e-9))
                self.assertLessEqual(np.linalg.norm(path.wrist_world[-1, :3, 3]), path.settings.max_wrist_speed_m_s * .02 + 1e-9)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Install the policy extra")
    def test_policy_action_layout_and_terminal_advantages(self):
        import torch
        from video_grasps.stage04_approach.policy import ApproachPolicy
        from video_grasps.stage04_approach.ppo import advantages
        for fingers, actuators in ((2, 1), (3, 12), (4, 16), (5, 20)):
            width, actions = 12 + 10*fingers, 6 + actuators + fingers
            policy = ApproachPolicy(width, actions, fingers)
            with torch.no_grad():
                out, _, prob, value = policy.evaluate(torch.zeros(2, width))
                self.assertEqual(tuple(out.shape), (2, actions))
                self.assertEqual(tuple(prob.shape), tuple(value.shape))
        adv, _ = advantages(torch.tensor([[1.], [2.]]), torch.zeros(2, 1), torch.tensor([[True], [False]]),
                            torch.tensor([1.]), gamma=1., gae_lambda=1.)
        np.testing.assert_array_equal(adv.numpy().ravel(), [1., 3.])


class LiftTests(unittest.TestCase):
    def tracker(self, mode):
        return LiftEvidence(["left", "right"], 1., .05, start_mode=mode, criteria=LiftCriteria(success_hold_s=.1))

    @staticmethod
    def sample(tracker, t, phase, table, loads=(.5, .5), upward=1.):
        tracker.observe(time_s=t, phase=phase, table_force_n=table, matched_loads_n=loads, matched_upward_n=upward,
                        rise_m=.09, bottom_clearance_m=.09, clean_contacts=True)

    def test_success_requires_final_contiguous_loaded_hold(self):
        evidence = self.tracker("from_approach")
        for t, phase in enumerate(["settle", "approach", "squeeze", "lift", "hold", "hold", "hold"]):
            self.sample(evidence, t*.05, phase, float(t < 3))
        self.assertTrue(evidence.report()["success"])
        self.sample(evidence, .35, "hold", 0., (0., 1.))
        self.assertFalse(evidence.report()["success"])
        self.assertAlmostEqual(evidence.report()["best_hold_s"], .1)

    def test_from_approach_cannot_credit_an_at_target_reset(self):
        for mode, expected in (("at_targets", True), ("from_approach", False)):
            evidence = self.tracker(mode)
            for t, phase in enumerate(["squeeze", "lift", "hold", "hold", "hold"]):
                self.sample(evidence, t*.05, phase, float(t == 0))
            self.assertEqual(evidence.report()["success"], expected)

    def test_at_targets_can_seat_after_weight_transfers_from_table_to_tips(self):
        for mode, initial_table, expected in (("at_targets", 1., True), ("at_targets", 0., False),
                                                ("from_approach", 1., False)):
            with self.subTest(mode=mode, initial_table=initial_table):
                evidence = self.tracker(mode)
                self.sample(evidence, 0., "settle", initial_table, loads=(0., 0.), upward=0.)
                self.sample(evidence, .05, "squeeze", 0., upward=.7)
                self.assertFalse(evidence.seated)
                self.sample(evidence, .10, "squeeze", 0.)
                self.assertEqual(evidence.seated, expected)
                for t in (.15, .20, .25):
                    self.sample(evidence, t, "hold", 0.)
                self.assertEqual(evidence.report()["success"], expected)

    def test_gap_or_phase_reset_is_detected(self):
        evidence = self.tracker("from_approach")
        self.sample(evidence, 0., "settle", 1.)
        with self.assertRaisesRegex(ValueError, "continuous physics"):
            self.sample(evidence, .15, "approach", 1.)
        with self.assertRaises(ValueError):
            check_approach_phases(["settle", "approach", "squeeze", "settle", "lift", "hold"])

    @staticmethod
    def prepare_dot_scene(directory):
        xml = """<mujoco><option timestep=".005"/><worldbody>
          <geom name="support_surface" type="plane" size="1 1 .01"/>
          <body name="object" pos="0 0 .02"><freejoint name="object_free"/>
          <geom name="object_collision" type="sphere" size=".02" mass=".1"/></body>
          </worldbody></mujoco>"""
        scene_xml = Path(directory) / "scene.xml"
        scene_xml.write_text(xml)
        scene = DotScene(scene_xml, radius_m=.004, mass_kg=.035, force_limit_n=1., friction=[.6]*2)
        pose = np.eye(4)
        pose[2, 3] = .02
        scene.reset(pose, [[-.024, 0., .02], [.024, 0., .02]])
        targets = dict(hand="unit", finger_names=["left", "right"], source_frame_id=4, geometry_sha256="a",
                       trajectory_sha256="b", model_sha256="c", point_object=[[-.02, 0, 0], [.02, 0, 0]],
                       normal_object=[[-1, 0, 0], [1, 0, 0]], triangle_id=[0, 1], barycentric=[[1, 0, 0]]*2)
        return scene_xml, scene, pose, targets

    def test_dot_scene_uses_original_object_and_caps_motor_norms(self):
        with TemporaryDirectory() as tmp:
            scene_xml, scene, pose, targets = self.prepare_dot_scene(tmp)
            base = mujoco.MjModel.from_xml_path(str(scene_xml))
            def fingerprint(m):
                return object_fingerprint(m, m.geom("object_collision").id, m.geom("support_surface").id)
            self.assertEqual(fingerprint(base), fingerprint(scene.model))
            obs = DotLiftObserver(scene.model, scene.data, targets, [[0, 0, -.02]], start_mode="at_targets",
                                  pad_points_local_m=[[.004, 0, 0], [-.004, 0, 0]])
            obs.observe("squeeze")
            np.testing.assert_allclose(obs.centers[0], [[-.02, 0., .02], [.02, 0., .02]])
            with self.assertRaisesRegex(ValueError, "continuous approach"):
                obs.save_for_robot_hand(Path(tmp) / "episode.npz", initial_wrist_world=pose, initial_native_controls=[0.])
            with patch("mujoco.mj_step") as step:
                scene.step([[3., 4., 0.], [0., 0., .3]])
                step.assert_called_once()
                np.testing.assert_allclose(scene.data.ctrl, [.6, .8, 0., 0., 0., .3])

    @unittest.skipUnless(os.getenv("CGR_MODEL_DIR"), "Set CGR_MODEL_DIR to prepared native hands")
    def test_shared_tabletop_from_legacy_conversion(self):
        from grasp_retargeting.native_hands import source_entries
        entry = source_entries()["shadow_dexee"]
        source = dict(entry["source"])
        source.pop("assets_sha256")
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "native_model.json").write_text(json.dumps(dict(id=entry["id"], source=source)))
            save_npz(run / "trajectory.npz", dict(embodiment=entry["id"], source_revision=source["revision"]))
            vertices = np.array([[0., 0., 0.], [.04, 0., 0.], [0., .04, 0.], [0., 0., .04]])
            save_npz(run / "geometry.npz", dict(object_vertices=vertices,
                                                object_faces=[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]))
            path = prepare_tabletop(run, run / "prepared", object_mass_kg=.1, object_friction=[.6, .005, .001],
                                    support_friction=[.8, .005, .001], table_z_m=.04, timestep_s=.004)
            native = mujoco.MjModel.from_xml_path(str(path))
            dot = DotScene(path, radius_m=.004, mass_kg=.035, force_limit_n=1., friction=[.6]*3).model
            def fingerprint(m):
                return object_fingerprint(m, m.geom("object_collision").id, m.geom("support_surface").id)
            self.assertEqual(fingerprint(native), fingerprint(dot))
            dot.pair_friction[0, 0] *= .5
            self.assertNotEqual(fingerprint(native), fingerprint(dot))

    def test_continuous_handoff_keeps_phases_points_and_initial_state(self):
        with TemporaryDirectory() as tmp:
            _, scene, pose, targets = self.prepare_dot_scene(tmp)
            offsets = [[.004, 0, 0], [-.004, 0, 0]]
            observer = DotLiftObserver(scene.model, scene.data, targets, [[0., 0., -.02]],
                                       start_mode="from_approach", criteria=LiftCriteria(success_hold_s=.01),
                                       pad_points_local_m=offsets)
            phases = ["settle", "approach", "squeeze", "lift", "hold", "hold", "hold"]
            dt = scene.model.opt.timestep
            sample = SimpleNamespace(precise_loads=np.ones(2), precise_upward=1.,
                                     tip_table=np.zeros(2), tip_tip=np.zeros(2))
            obj = scene.model.joint("object_free").qposadr[0]
            with patch("video_grasps.stage05_lift.episode.measure_pad_contacts", return_value=sample):
                for index, phase in enumerate(phases):
                    height = .02 if index < 3 else .12
                    sample.table_force = 1. if index < 3 else 0.
                    scene.data.time = index * dt
                    scene.data.qpos[obj + 2] = height
                    scene.data.qpos[scene.q[:, 2]] = height
                    mujoco.mj_forward(scene.model, scene.data)
                    observer.observe(phase)
            episode = Path(tmp) / "episode.npz"
            observer.save_for_robot_hand(episode, initial_wrist_world=pose, initial_native_controls=[.2])
            with np.load(episode, allow_pickle=False) as record:
                self.assertTrue(record["dot_success"])
                self.assertEqual(str(record["start_mode"]), "from_approach")
                np.testing.assert_array_equal(record["phase"], phases)
                np.testing.assert_array_equal(record["finger_names"], targets["finger_names"])
                np.testing.assert_allclose(record["time_s"], np.arange(len(phases)) * dt)
                np.testing.assert_allclose(record["initial_object_pose_world"], pose)
                np.testing.assert_allclose(record["initial_native_controls"], [.2])
                np.testing.assert_allclose(record["fingertip_points_world_m"][-1], [[-.02, 0., .12], [.02, 0., .12]])

    def test_native_replay_rejects_contact_initialized_archive(self):
        with TemporaryDirectory() as tmp:
            episode = Path(tmp)/"episode.npz"
            save_npz(episode, dict(dot_success=True, start_mode="at_targets"))
            with self.assertRaisesRegex(ValueError, "continuous dot"):
                replay_episode(tmp, episode, {"embodiment": "shadow_dexee"})


if __name__ == "__main__":
    unittest.main()
