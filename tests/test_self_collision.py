"""Static checks for signed cross-finger distances and native filtering."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np

from video_grasps.stage01_retarget.self_collision import FingerSelfCollision


class FingerSelfCollisionTests(unittest.TestCase):
    def make_probe(self, exclude=''):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / 'hand.xml'
        # Two individually sliding fingers plus a distant third one. The
        # opaque exteriors protrude 2 mm each past the physical colliders.
        bodies = []
        for i, x in enumerate([0., .0246, .1]):
            bodies.append(f'''
                <body name="F{i}" pos="{x} 0 0">
                  <joint name="q{i}" type="slide" axis="1 0 0"/>
                  <geom name="collider{i}" size=".010" group="3"/>
                  <geom name="visible{i}" size=".012" group="0" contype="0" conaffinity="0"/>
                  <geom name="helper{i}" size=".040" group="5" contype="0" conaffinity="0"/>
                </body>''')
        path.write_text('<mujoco><worldbody>' + ''.join(bodies) + '</worldbody>'
                        + '<contact>' + exclude + '</contact></mujoco>')
        model = mujoco.MjModel.from_xml_path(str(path))
        data = mujoco.MjData(model)
        mujoco.mj_fwdPosition(model, data)
        groups = [dict(id=f'F{i}', body_names=[f'F{i}']) for i in range(3)]
        visual = [model.geom(f'{name}{i}').id for i in range(3) for name in ('visible', 'helper')]
        hand = SimpleNamespace(model=model, data=data, entry={'finger_groups': groups, 'mjcf_path': path},
                               geom_ids=visual, visual_rgba={i: np.ones(4) for i in visual})
        return hand, FingerSelfCollision(hand, clearance_m=.002)

    def test_query_margin_native_and_visual_surfaces(self):
        hand, probe = self.make_probe()
        self.assertEqual(probe.pair_names, ('F0-F1', 'F0-F2', 'F1-F2'))
        np.testing.assert_allclose(probe.distances(), [.0006, .002, .002], atol=1e-10)
        np.testing.assert_array_equal(probe.native_penetrations(), 0.)
        # Visual parts overlap by 0.4mm. Native surfaces still have clearance.
        hand.data.qpos[1] = -.001
        mujoco.mj_fwdPosition(hand.model, hand.data)
        np.testing.assert_allclose(probe.distances()[0], -.0004, atol=1e-10)
        np.testing.assert_array_equal(probe.native_penetrations(), 0.)
        # Now both penetrate. No private margin is applied to the original.
        hand.data.qpos[1] = -.006
        mujoco.mj_fwdPosition(hand.model, hand.data)
        np.testing.assert_allclose(probe.native_penetrations(), [.0014, 0., 0.], atol=1e-10)
        np.testing.assert_allclose(probe.distances(), [-.0054, .002, .002], atol=1e-10)
        self.assertEqual(hand.model.geom_margin.max(), 0.)

    def test_native_body_exclusions_remain_in_force(self):
        hand, probe = self.make_probe('<exclude body1="F0" body2="F1"/>')
        hand.data.qpos[1] = -.01
        mujoco.mj_fwdPosition(hand.model, hand.data)
        np.testing.assert_array_equal(probe.distances(), [.002, .002, .002])
        np.testing.assert_array_equal(probe.native_penetrations(), 0.)
