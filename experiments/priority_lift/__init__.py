"""Cumulative priorities for the archived under-1 cm Q launches."""

from experiments.rotation_control import ARMS as BASE
from experiments.rotation_control import MU as MU
from experiments.rotation_control import Gains as Gains

LEVELS = ("H1", "H2", "H3", "H4")
ARMS = BASE + LEVELS
SIDES = 64
MAX_PIVOTS = 512
