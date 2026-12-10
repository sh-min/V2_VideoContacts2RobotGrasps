"""Check native setpoint motion limits without fitting or stepping a hand."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from video_grasps.stage01_retarget.motion import command_bounds, control_slew_rates


XML = """<mujoco>
  <extension><plugin plugin="mujoco.pid">
    <instance name="slow"><config key="slewmax" value="1.5"/></instance>
    <instance name="fast"><config key="slewmax" value="3"/></instance>
  </plugin></extension>
  <actuator>
    <plugin name="a" instance="fast" plugin="mujoco.pid"/>
    <plugin name="b" instance="slow" plugin="mujoco.pid"/>
    <plugin name="c" instance="fast" plugin="mujoco.pid"/>
  </actuator>
</mujoco>"""


class DexeeMotionTests(unittest.TestCase):
    def read_config(self, xml, names=("b", "c", "a"), digest=None):
        data = xml.encode()
        with TemporaryDirectory() as temp:
            path = Path(temp) / "hand.xml"
            path.write_bytes(data)
            metadata = {"model_sha256": digest or sha256(data).hexdigest()}
            hand = SimpleNamespace(control_names=names, entry={"mjcf_path": str(path), "source": metadata})
            return control_slew_rates(hand)

    def test_pid_instances_follow_actual_control_names(self):
        np.testing.assert_allclose(self.read_config(XML), [1.5, 3., 3.])
        with self.assertRaisesRegex(ValueError, "model XML"):
            self.read_config(XML, digest="stale")
        with self.assertRaisesRegex(ValueError, "control names"):
            self.read_config(XML, names=("a", "a", "c"))

    def test_missing_ambiguous_or_invalid_pid_config_is_rejected(self):
        for before, after in (("slewmax", "other"), ('instance="fast"', 'instance="absent"'),
                              ('value="1.5"', 'value="0"'), ('value="1.5"', 'value="NaN"'),
                              ('value="1.5"', 'value="bad"'), ('name="fast"', 'name="slow"'),
                              ('name="b"', 'name="a"'), ('plugin="mujoco.pid"', 'plugin="other"')):
            with self.subTest(replacement=after), self.assertRaisesRegex(ValueError, "PID"):
                self.read_config(XML.replace(before, after))

    def test_bounds_respect_native_units_and_limits(self):
        previous = [1., -.95, 0.]
        half = [.25, .5, 1.]
        rates = [1., .5, 2.]
        np.testing.assert_allclose(command_bounds(previous, half, rates, .1),
                                   [[.6, 1.], [-1., -.85], [-.2, .2]])
        np.testing.assert_allclose(command_bounds(previous, half, rates, 20), [[-1., 1.]] * 3)

    def test_invalid_time_or_state_is_rejected(self):
        for dt in (0., -1., np.nan, np.inf, [.1]):
            with self.subTest(dt=dt), self.assertRaisesRegex(ValueError, "duration"):
                command_bounds([0.], [1.], [2.], dt)
        for previous, half, rates in (([0.], [0.], [2.]), ([0.], [np.nan], [2.]),
                                      ([0.], [1.], [-.1]), ([0.], [1.], [np.inf]),
                                      ([1.1], [1.], [2.]), ([np.nan], [1.], [2.]),
                                      ([], [], []), ([0., .1], [1.], [2.])):
            with self.subTest(state=(previous, half, rates)), self.assertRaises(ValueError):
                command_bounds(previous, half, rates, .1)
