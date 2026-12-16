"""CUDA integration for the articulated hand, preserving the CPU feedback clock.

Only the hand replay's integration call is redirected. Its explicit native
mj_forward after each interval still supplies all contacts, Jacobians and
actuator measurements to the original controller and success checks.
"""

from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from threading import get_ident

import mujoco as mj
import numpy as np


@dataclass
class HandStats:
    gpu_steps: int = 0
    cpu_steps: int = 0
    cpu_observations: int = 0
    graphs: int = 0
    motor_updates: int = 0
    sparse_tendon_graphs: int = 0


class _Interval:
    """One fixed-structure model. All held-command substeps run on the device."""

    # MotorController changes position servos to bounded effort at squeeze onset.
    _motor_fields = ("actuator_gainprm", "actuator_biasprm", "actuator_ctrlrange")

    def __init__(self, model, nstep, stats):
        import mujoco_warp as mjw
        import warp as wp

        if model.nmocap or model.nplugin or model.nuserdata or model.na:
            raise NotImplementedError("GPU hand replay requires stateless motors and a free wrist")
        if nstep < 1:
            raise ValueError("Expected positive physics substeps")
        self.model, self.nstep, self.stats = model, nstep, stats
        self.wp = wp
        # MJWarp 0.0.2's dense implicit solve can produce NaNs for split
        # tendons coupling sibling DOFs (Robotiq). Use its sparse matrix
        # storage on a private model, retaining physical parameters and dt.
        gpu_model = model
        if np.any(model.actuator_trntype == mj.mjtTrn.mjTRN_TENDON):
            gpu_model = copy(model)
            gpu_model.opt.jacobian = mj.mjtJacobian.mjJAC_SPARSE
            stats.sparse_tendon_graphs += 1
        self.m = mjw.put_model(gpu_model)
        self.d = mjw.make_data(gpu_model, nworld=1, nconmax=256, njmax=512)
        self.motor_state = {name: getattr(model, name).copy() for name in self._motor_fields}

        # Feed forces, equality flags, controls and warm-start with the state.
        # Write back only the physics prefix. Keeping ctrl and xfrc_applied at
        # native precision matters for the strict effort-limit assertions.
        self.out_sig = int(mjw.State.TIME | mjw.State.PHYSICS | mjw.State.WARMSTART)
        self.in_sig = int(
            self.out_sig
            | mjw.State.CTRL
            | mjw.State.QFRC_APPLIED
            | mjw.State.XFRC_APPLIED
            | mjw.State.EQ_ACTIVE
        )
        self.out_size = mj.mj_stateSize(model, self.out_sig)
        self.state = np.empty(mj.mj_stateSize(model, self.in_sig))
        host = {"device": "cpu", "pinned": True}
        self.host_state = wp.empty((1, self.state.size), dtype=float, **host)
        self.host_counts = wp.empty((nstep, 3), dtype=int, **host)
        self.exchange = self.host_state.numpy()[0]
        self.counts = self.host_counts.numpy()
        self.device_state = wp.empty((1, self.state.size), dtype=float)
        self.device_counts = wp.empty((nstep, 3), dtype=int)
        # The default active mask uses a synchronous bool fill in Warp 1.11.
        # Allocate it here to keep the graph free of legacy-stream writes.
        self.active = wp.ones(1, dtype=bool)
        with wp.ScopedCapture() as capture:
            mjw.set_state(self.m, self.d, self.device_state, self.in_sig, active=self.active)
            for i in range(nstep):
                mjw.step(self.m, self.d)
                # Buffer exhaustion can be transient during a control interval.
                for j, a in enumerate((self.d.ncollision, self.d.nacon, self.d.nefc)):
                    wp.copy(self.device_counts, a, dest_offset=i * 3 + j, count=1)
            mjw.get_state(self.m, self.d, self.device_state, self.out_sig, active=self.active)
        self.graph = capture.graph
        stats.graphs += 1

    def advance(self, data):
        changed = False
        for name, saved in self.motor_state.items():
            current = getattr(self.model, name)
            if not np.array_equal(saved, current):
                # Use the same device pointers referenced by the captured graph.
                getattr(self.m, name).assign(current[None].astype(np.float32))
                saved[...] = current
                changed = True
        self.stats.motor_updates += int(changed)
        mj.mj_getState(self.model, data, self.state, self.in_sig)
        self.exchange[:] = self.state
        self.wp.copy(self.device_state, self.host_state)
        self.wp.capture_launch(self.graph)
        self.wp.copy(self.host_state, self.device_state, count=self.out_size)
        self.wp.copy(self.host_counts, self.device_counts)
        self.wp.synchronize_stream()
        sizes = (self.d.naconmax, self.d.naconmax, self.d.njmax)
        if (self.counts > sizes).any():
            raise RuntimeError(f"MJWarp hand capacity exceeded: {self.counts.max(axis=0)} > {sizes}")
        result = self.state[: self.out_size]
        result[:] = self.exchange[: self.out_size]
        expected = data.time + self.model.opt.timestep * self.nstep
        if not np.isfinite(result).all() or abs(result[0] - expected) > 1e-5:
            raise RuntimeError("Invalid state or time after MJWarp hand integration")
        # Avoid accumulating float32 clock error across phase transitions.
        result[0] = expected
        mj.mj_setState(self.model, data, result, self.out_sig)
        self.stats.gpu_steps += self.nstep


class _ReplayAPI:
    """A module-local adapter. Other users of mujoco (including DOT) are unaffected."""

    def __init__(self, stats):
        self.stats = stats
        self.interval = None
        self.owner = get_ident()

    def __getattr__(self, name):
        return getattr(mj, name)

    def mj_step(self, model, data, *, nstep=1):
        if get_ident() != self.owner:
            raise RuntimeError("CUDA hand replay must run in the owning thread")
        if self.interval is None or self.interval.model is not model or self.interval.nstep != nstep:
            self.interval = _Interval(model, nstep, self.stats)
        self.interval.advance(data)

    def mj_forward(self, model, data):
        mj.mj_forward(model, data)
        self.stats.cpu_observations += 1


@contextmanager
def warp_hand(device):
    """Use within a single-threaded worker around torque.run_pair."""
    import warp as wp

    from ..stage06_robot_hand import replay

    gpu = wp.get_device(device)
    if not gpu.is_cuda:
        raise ValueError("GPU hand replay requires a CUDA device")
    if replay.mujoco is not mj:
        raise RuntimeError("A hand replay backend is already active")
    stats = HandStats()
    with wp.ScopedDevice(gpu):
        replay.mujoco = _ReplayAPI(stats)
        try:
            yield stats
            if not stats.gpu_steps:
                raise RuntimeError("Hand replay finished without a GPU integration")
        finally:
            replay.mujoco = mj
