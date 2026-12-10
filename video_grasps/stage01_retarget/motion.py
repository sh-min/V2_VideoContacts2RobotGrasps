"""Native DexEE position-command slew limits for the visual retargeting fit."""
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def control_slew_rates(hand):
    """Read mujoco.pid setpoint limits in rad/s, in the fitted control order."""
    data = Path(hand.entry["mjcf_path"]).read_bytes()
    if sha256(data).hexdigest() != hand.entry["source"]["model_sha256"]:
        raise ValueError("Slew configuration differs from the native model XML")
    root = ET.fromstring(data)
    rates_by_instance = {}
    for instance in root.findall("./extension/plugin[@plugin='mujoco.pid']/instance"):
        instance_name = instance.get("name")
        configs = instance.findall("./config[@key='slewmax']")
        if not instance_name or instance_name in rates_by_instance or len(configs) != 1:
            raise ValueError(f"Expected a unique PID instance and slewmax for {instance_name}")
        try:
            rate = float(configs[0].attrib["value"])
        except (ValueError, KeyError) as exc:
            raise ValueError(f"Invalid PID slewmax for {instance_name}") from exc
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError(f"Expected positive finite PID slewmax for {instance_name}")
        rates_by_instance[instance_name] = rate

    rates_by_control = {}
    for actuator in root.findall("./actuator/*"):
        control = actuator.get("name")
        instance = actuator.get("instance")
        if (not control or control in rates_by_control or actuator.tag != "plugin"
                or actuator.get("plugin", "mujoco.pid") != "mujoco.pid" or instance not in rates_by_instance):
            raise ValueError(f"Cannot resolve native PID slewmax for actuator {control}")
        rates_by_control[control] = rates_by_instance[instance]
    controls = hand.control_names
    if len(controls) == 0 or len(controls) != len(rates_by_control) or set(controls) != set(rates_by_control):
        raise ValueError("Fitted control names differ from the native PID actuators")
    return np.array([rates_by_control[name] for name in controls])


def command_bounds(previous_normalized, half_range, rates, dt):
    """Return normalized (low, high) bounds after dt seconds of native setpoint slew."""
    previous = np.asarray(previous_normalized, dtype=float)
    half = np.asarray(half_range, dtype=float)
    rate = np.asarray(rates, dtype=float)
    if previous.ndim != 1 or not previous.size or half.shape != previous.shape or rate.shape != previous.shape:
        raise ValueError("Expected one previous command, half range and slew rate per native control")
    if not np.isfinite(previous).all() or np.any(np.abs(previous) > 1):
        raise ValueError("Previous normalized commands must lie in [-1, 1]")
    if not np.isfinite(half).all() or np.any(half <= 0) or not np.isfinite(rate).all() or np.any(rate <= 0):
        raise ValueError("Native control half ranges and slew rates must be positive and finite")
    if np.ndim(dt) or not np.isfinite(dt) or dt <= 0:
        raise ValueError("Expected a positive finite frame duration")
    step = rate * dt / half
    return np.column_stack((np.maximum(previous - step, -1.), np.minimum(previous + step, 1.)))
