"""Reachable contact selection with a verified hand approach and a Q15 DOT lift."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
METHOD = "G_after_settle_approach_Q15_v1"
# Each arm has the same settled object, IK, hand path and DOT lift requirements.
ARMS = {
    "A": {"torque": False, "shift": False},
    "B": {"torque": True, "shift": False},
    "C": {"torque": False, "shift": True},
    "D": {"torque": True, "shift": True},
}
BRANCHES = 3
STEPS = 120
