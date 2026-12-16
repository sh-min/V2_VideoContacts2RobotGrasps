"""Synthetic feedback tests. Run explicitly in the optional MuJoCo Warp env."""

import unittest
from importlib.util import find_spec

import mujoco as mj
import numpy as np

from video_grasps.compare.torque import enable_effort
from video_grasps.gpu_lift.hand import warp_hand
from video_grasps.stage06_robot_hand import replay

_MODEL = """
<mujoco>
    <option integrator="implicitfast" timestep="0.00025" cone="elliptic"/>
    <worldbody>
        <geom type="plane" size="1 1 .1"/>
        <body pos="0 0 .2"><freejoint/><geom type="box" size=".01 .02 .03"/>
          <body pos=".06 0 0">
              <joint name="q" range="-90 90"/>
              <geom size=".01" pos=".02 0 0"/>
          </body>
        </body>
    </worldbody>
    <actuator>
        <position joint="q" kp="4" kv=".08" ctrlrange="-.9 .9" forcerange="-.3 .3"/>
    </actuator>
</mujoco>"""


@unittest.skipUnless(find_spec("mujoco_warp") and find_spec("warp"), "Optional MJWarp environment")
class HandReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import warp as wp

        if not wp.is_cuda_available():
            raise unittest.SkipTest("Requires CUDA")

    def test_impedance_switch_and_free_wrist(self):
        model = mj.MjModel.from_xml_string(_MODEL)
        cpu = mj.MjData(model)
        gpu = mj.MjData(model)
        for data in (cpu, gpu):
            data.ctrl[0] = 0.001
            data.xfrc_applied[1, 0] = 0.2
            mj.mj_forward(model, data)
        with warp_hand("cuda:0") as stats:
            self.assertIsNot(replay.mujoco, mj)
            for interval in range(4):
                if interval == 1:
                    enable_effort(model)
                elif interval == 2:
                    cpu.ctrl[0] = gpu.ctrl[0] = -0.0001
                    cpu.xfrc_applied[1, 0] = gpu.xfrc_applied[1, 0] = -0.15
                mj.mj_step(model, cpu, nstep=8)
                mj.mj_forward(model, cpu)
                replay.mujoco.mj_step(model, gpu, nstep=8)
                replay.mujoco.mj_forward(model, gpu)
                self.assertAlmostEqual(cpu.time, gpu.time, places=12)
                np.testing.assert_allclose(cpu.qpos, gpu.qpos, atol=2.0e-6)
                np.testing.assert_allclose(cpu.qvel, gpu.qvel, atol=2.0e-5)
                np.testing.assert_array_equal(cpu.ctrl, gpu.ctrl)
        self.assertIs(replay.mujoco, mj)
        self.assertEqual((stats.gpu_steps, stats.cpu_steps, stats.cpu_observations), (32, 0, 4))
        self.assertEqual((stats.graphs, stats.motor_updates), (1, 1))

    def test_split_tendon_uses_private_sparse_model(self):
        model = mj.MjModel.from_xml_string("""
        <mujoco>
          <option integrator="implicitfast" timestep=".00025" cone="elliptic"/>
          <worldbody>
            <body><freejoint/><geom size=".03"/>
              <body pos=".08 0 0"><joint name="a" type="slide"/><geom size=".01"/></body>
              <body pos="-.08 0 0"><joint name="b" type="slide"/><geom size=".01"/></body>
            </body>
          </worldbody>
          <tendon><fixed name="split">
            <joint joint="a" coef=".5"/><joint joint="b" coef=".5"/>
          </fixed></tendon>
          <actuator>
            <position tendon="split" kp="100" kv="10" ctrlrange="0 .1" forcerange="-5 5"/>
          </actuator>
        </mujoco>""")
        before = model.opt.jacobian
        data = mj.MjData(model)
        data.ctrl[:] = 0.01
        mj.mj_forward(model, data)
        with warp_hand("cuda:0") as stats:
            replay.mujoco.mj_step(model, data, nstep=8)
        self.assertEqual(model.opt.jacobian, before)
        self.assertEqual(stats.sparse_tendon_graphs, 1)
        self.assertTrue(np.isfinite(data.qpos).all())
        self.assertGreater(data.qpos[-1], 0.0)
        self.assertAlmostEqual(data.qpos[-1], data.qpos[-2], places=6)

    def test_no_silent_cpu_path(self):
        with self.assertRaisesRegex(ValueError, "CUDA"), warp_hand("cpu"):
            pass
        with (
            self.assertRaisesRegex(RuntimeError, "without a GPU integration"),
            warp_hand("cuda:0"),
        ):
            pass
        self.assertIs(replay.mujoco, mj)
