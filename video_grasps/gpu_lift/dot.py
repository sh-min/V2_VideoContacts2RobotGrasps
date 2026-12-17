"""Batched closed-loop normal-force DOT lifts using Warp and CUDA graphs."""

import json
from pathlib import Path
from time import perf_counter

import mujoco
import mujoco_warp as mw
import numpy as np
import warp as wp

from ..files import digest, save_npz
from ..stage05_lift import DotScene, LiftCriteria, LiftEvidence
from ..stage05_lift.contacts import collision_ids
from ..stage05_lift.episode import object_fingerprint
from ..stage05_lift.normal_lift import NORMAL_DAMPING, Settings, smooth
from . import kernels as k


def schedule(s, dt):
    """Match run_prepared's observation at reset and its four phases."""
    rows = [(-1.0, 0.0, 0.0)]
    phases = ["settle"]
    for phase, duration in (
        ("settle", s.settle_s),
        ("squeeze", s.squeeze_s),
        ("lift", s.lift_s),
        ("hold", s.hold_s),
    ):
        if phase == "lift":
            pre_end = len(rows) - 1
        steps = max(1, int(np.ceil(duration / dt - 1.0e-10)))
        f, v = smooth(np.arange(1, steps + 1) * dt, steps * dt)
        for amount, rate in zip(f, v):
            load = -1.0 if phase == "settle" else amount if phase == "squeeze" else 1.0
            z = amount if phase == "lift" else float(phase == "hold")
            dz = rate if phase == "lift" else 0.0
            rows.append((load, s.commanded_lift_m * z, s.commanded_lift_m * dz))
            phases.append(phase)
    return np.asarray(rows, dtype=np.float32), phases, pre_end


def prepare(case, s):
    """Compile the same geometry and use the signed-gap retraction of the CPU run."""
    n = case.n
    pts = np.asarray(case.targets["point_object"], dtype=float)
    normals = np.asarray(case.targets["normal_object"], dtype=float)
    offsets = np.asarray(case.offsets, dtype=float)
    vertices = np.asarray(case.vertices)
    if (
        not 2 <= n <= 5
        or pts.shape != (n, 3)
        or normals.shape != pts.shape
        or not np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1.0e-5)
        or not np.isfinite(pts).all()
        or offsets.shape != (n,)
        or not np.all((offsets >= 0.0) & (offsets <= 0.002))
        or vertices.ndim != 2
        or vertices.shape[1] != 3
        or not len(vertices)
        or not np.isfinite(vertices).all()
    ):
        raise ValueError("Invalid probe positions, normals, offsets or object vertices")
    scene = DotScene(
        case.xml,
        radius_m=s.radius_m,
        mass_kg=s.probe_mass_kg,
        friction=[s.sliding_friction] * n,
        force_limit_n=s.force_limit_n,
    )
    m = scene.model
    centers = (pts + (s.radius_m + offsets[:, None]) * normals) @ case.pose[:3, :3].T + case.pose[:3, 3]
    scene.reset(case.pose, centers)
    table = m.geom("support_surface").id
    collision = m.geom("object_collision").id
    if object_fingerprint(m, collision, table) != case.fingerprint:
        raise ValueError("Mismatch in physical object, support or time step")
    parts = collision_ids(m, collision)
    kinds = np.full(m.ngeom, -3, dtype=np.int32)
    kinds[table] = -1
    kinds[list(parts)] = -2
    for i in range(n):
        tip = m.geom(f"tip_{i}").id
        kinds[tip] = i
        gaps = [mujoco.mj_geomDistance(m, scene.data, geom, tip, 1.0, None) for geom in (*parts, table)]
        if not np.isfinite(gaps).all() or min(gaps) < -1.0e-5:
            raise ValueError(f"Probe {i} overlaps object or table at reset")
    a, b = np.triu_indices(n, 1)
    if np.min(np.linalg.norm(centers[a] - centers[b], axis=1)) < 2 * s.radius_m - 1.0e-5:
        raise ValueError("Probes overlap at reset")
    if not (
        m.nq == 7 + n * 3
        and m.nv == 6 + n * 3
        and m.nu == n * 3
        and np.array_equal(scene.q.ravel(), np.arange(7, m.nq))
        and m.joint("object_free").dofadr[0] == 0
        and np.allclose(m.opt.gravity[:2], 0.0)
        and m.opt.gravity[2] < 0
    ):
        raise ValueError("Expected a free object followed by XYZ probes")
    return scene, centers, kinds


def _contact_capacity(parts, probes, cone):
    """Bound MuJoCo Warp 0.0.2 contacts and constraint rows per DOT world."""
    # Each convex piece has up to four plane contacts and one contact per
    # sphere. Include all sphere-plane and sphere-sphere interference pairs.
    plane = 4 * parts
    sphere = probes * parts + probes + probes * (probes - 1) // 2
    # The same allocation also bounds the number of broadphase pairs. Leave
    # a spare slot for the >= saturation guards and keep the single-hull floors.
    contacts = max(48, plane + sphere + 1)
    # Piece/table pairs have up to six constrained axes, spheres three.
    # Pyramidal friction uses two rows for each non-normal dimension.
    if cone == mujoco.mjtCone.mjCONE_PYRAMIDAL:
        rows = 10 * plane + 4 * sphere
    else:
        rows = 6 * plane + 3 * sphere
    # Warp specializes its tiled solver on njmax. Reuse a few sizes across
    # meshes to avoid recompiling for every distinct decomposition.
    constraints = 160
    while constraints <= rows:
        constraints *= 2
    return contacts, constraints


def _rollout(cases, prepared, settings, criteria, timeline, pre_end, tracking, dwell_steps, normal_damping):
    case = cases[0]
    scene, _, kinds = prepared[0]
    counts = [len(c.loads) for c in cases]
    commands = np.concatenate([c.loads for c in cases])

    def worlds(items):
        return np.repeat(np.stack(items), counts, axis=0).astype(np.float32)

    centers = worlds([p[1] for p in prepared])
    axes = worlds([c.targets["normal_object"] for c in cases])
    anchors = wp.array(worlds([c.targets["point_object"] for c in cases]), dtype=wp.vec3)
    m, d = scene.model, scene.data
    num, n = commands.shape
    obj = m.body("object").id
    weight = float(-m.body_subtreemass[obj] * m.opt.gravity[2])
    table_z = float(d.geom_xpos[m.geom("support_surface").id, 2])
    frames = len(timeline)
    dev_m = mw.put_model(m)
    nconmax, njmax = _contact_capacity(int(np.count_nonzero(kinds == -2)), n, m.opt.cone)
    dev = mw.put_data(m, d, nworld=num, nconmax=nconmax, njmax=njmax)
    # Share the compiled model. Each world starts at its own measured pose and sites.
    dev.qpos.assign(worlds([p[0].data.qpos for p in prepared]))
    dev.qacc_warmstart.assign(worlds([p[0].data.qacc_warmstart for p in prepared]))
    tick = wp.zeros(1, dtype=int)
    lift = wp.zeros(num, dtype=int)
    launch_frame = wp.full(num, pre_end, dtype=int)
    started = wp.zeros(num, dtype=int)
    overflow = wp.zeros(num, dtype=int)
    forces = wp.empty((num, frames, n), dtype=wp.vec3)
    torques = wp.empty_like(forces)
    loads = wp.empty((num, frames, n), dtype=float)
    matched = wp.empty_like(loads)
    rotations = wp.empty((num, frames), dtype=wp.mat33)
    positions = wp.empty((num, frames), dtype=wp.vec3)
    # Column blocks contain the global measurement followed by one block per digit.
    conditions = wp.empty((num, frames * (n + 1)), dtype=wp.vec3)
    contact_ids = wp.array(np.arange(dev.naconmax, dtype=np.int32), dtype=int)
    local = wp.empty(dev.naconmax, dtype=wp.spatial_vector)
    commands_time = wp.array(timeline, dtype=wp.vec3)
    servo_centers = wp.array(centers, dtype=wp.vec3)
    if tracking:
        from .tracking_kernel import track_centers

        # A DOT center lies one probe radius plus the signed-gap correction off the surface.
        local_centers = worlds(
            [
                c.targets["point_object"]
                + (settings.radius_m + c.offsets[:, None]) * c.targets["normal_object"]
                for c in cases
            ]
        )
        goals = wp.empty_like(forces)
        tracking_args = [
            tick,
            commands_time,
            lift,
            pre_end,
            launch_frame,
            int(tracking == "C"),
            wp.array(local_centers, dtype=wp.vec3),
            positions,
            rotations,
            servo_centers,
            goals,
        ]
    control_args = [
        tick,
        commands_time,
        lift,
        launch_frame,
        pre_end,
        wp.array(commands, dtype=float),
        servo_centers,
        wp.array(axes, dtype=wp.vec3),
        anchors,
        NORMAL_DAMPING[normal_damping],
        obj,
        7,
        6,
        settings.stiffness_n_m,
        settings.damping_ns_m,
        settings.force_limit_n,
        wp.vec3(*(-settings.probe_mass_kg * m.opt.gravity)),
        dev.xmat,
        dev.qpos,
        dev.qvel,
        forces,
        dev.ctrl,
    ]
    c = dev.contact
    observed = [
        tick,
        wp.array(kinds, dtype=int),
        n,
        obj,
        anchors,
        criteria.contact_tolerance_m,
        dev.nacon,
        dev.ncollision,
        dev.nefc,
        dev.njmax,
        c.worldid,
        c.geom,
        c.pos,
        c.frame,
        local,
        dev.xpos,
        dev.xmat,
        dev.xipos,
        torques,
        positions,
        rotations,
        forces,
        loads,
        matched,
        conditions,
        overflow,
    ]
    gate = [
        tick,
        n,
        frames,
        conditions,
        matched,
        criteria.contact_threshold_n,
        criteria.support_threshold_n,
        max(weight - criteria.support_threshold_n, weight * criteria.min_upward_weight_fraction),
        pre_end,
        started,
        lift,
        pre_end if dwell_steps is None else int(np.flatnonzero(timeline[:, 0] >= 0)[0]),
        0 if dwell_steps is None else dwell_steps,
        wp.zeros(num, dtype=int),
        launch_frame,
    ]

    def measure():
        mw.forward(dev_m, dev)
        mw.contact_force(dev_m, dev, contact_ids, False, local)
        wp.launch(k.observe, dim=(num, n), inputs=observed)
        wp.launch(k.summarize, dim=num, inputs=gate)

    measure()
    # Only one submission per controller period. No per-step host feedback.
    with wp.ScopedCapture() as cap:
        wp.launch(k.advance, dim=1, inputs=[tick])
        if tracking:
            wp.launch(track_centers, dim=(num, n), inputs=tracking_args)
        wp.launch(k.servo, dim=(num, n), inputs=control_args)
        mw.step(dev_m, dev)
        wp.launch(
            k.check_capacity,
            dim=num,
            inputs=[dev.nacon, dev.ncollision, dev.nefc, dev.naconmax, dev.njmax, overflow],
        )
        measure()
    wp.synchronize_device()
    begin = perf_counter()
    for _ in range(frames - 1):
        wp.capture_launch(cap.graph)
    wp.synchronize_device()
    elapsed = perf_counter() - begin
    if tick.numpy()[0] != frames - 1 or overflow.numpy().any():
        raise RuntimeError(
            f"Incomplete CUDA graph or exhausted buffers (worlds={num}, nconmax={nconmax}, njmax={njmax})"
        )
    if not np.allclose(dev.time.numpy(), (frames - 1) * m.opt.timestep, atol=0.0003):
        raise RuntimeError("Invalid GPU simulation time")
    vertices = wp.array(case.vertices, dtype=wp.vec3)
    clearance = wp.full((num, frames), value=1.0e20, dtype=float)
    wp.launch(
        k.clearance,
        dim=(num, frames, (len(case.vertices) + 63) // 64),
        inputs=[vertices, positions, rotations, table_z, clearance],
    )
    trace = {
        "position": positions.numpy(),
        "rotation": rotations.numpy(),
        "forces": forces.numpy(),
        "torque": torques.numpy().sum(axis=2),
        "normal": loads.numpy(),
        "matched": matched.numpy(),
        "bottom": clearance.numpy(),
        "conditions": conditions.numpy()[:, :frames],
        "lift": lift.numpy(),
    }
    if dwell_steps is not None:
        # Worlds share the CUDA graph length, not the transition or scoring window.
        gate_frames = np.where(trace["lift"] != 0, launch_frame.numpy(), -1)
        trace["launch_frame"] = gate_frames
        trace["valid_frames"] = np.where(gate_frames < 0, pre_end + 1, frames - pre_end + gate_frames)
    if tracking:
        trace["goals"] = goals.numpy()
    return trace, weight, elapsed, float(dev_m.opt.tolerance.numpy().item())


def _invalid(trace):
    return any(not np.isfinite(x).all() for x in trace.values()) or np.any(trace["bottom"] >= 1.0e19)


def run_gpu(case, out: Path, device="cuda:0", *, normal_damping="absolute"):
    """Use all predeclared normal-load trials in parallel; never use a CPU fallback."""
    return run_many([case], [out], device, normal_damping=normal_damping)[0]


def run_many(cases, outputs, device="cuda:0", *, tracking=None, dwell_ms=None, normal_damping="absolute"):
    """Batch every load and demonstration sharing a physical mesh and finger count."""
    if tracking not in (None, "B", "C"):
        raise ValueError("Tracking must be B or C")
    if normal_damping not in NORMAL_DAMPING:
        raise ValueError(f"Unknown normal damping mode: {normal_damping}")
    if not wp.get_device(device).is_cuda:
        raise ValueError("GPU lift requires CUDA")
    if not cases or len(outputs) != len(cases):
        raise ValueError("Expected one destination per case")
    settings, criteria = Settings(), LiftCriteria()
    prepared = []
    for case in cases:
        if (
            case.loads.ndim != 2
            or case.loads.shape[1] != case.n
            or not len(case.loads)
            or not np.isfinite(case.loads).all()
            or (case.loads <= 0.0).any()
        ):
            raise ValueError("Invalid loads")
        if (
            case.n != cases[0].n
            or case.fingerprint != cases[0].fingerprint
            or not np.array_equal(case.vertices, cases[0].vertices)
        ):
            raise ValueError("Cannot batch different collision scenes or hands")
        prepared.append(prepare(case, settings))
        if not np.array_equal(prepared[0][2], prepared[-1][2]):
            raise ValueError("Cannot batch different contact layouts")
    dt = float(prepared[0][0].model.opt.timestep)
    timeline, phases, pre_end = schedule(settings, dt)
    dwell_steps = None
    if dwell_ms is not None:
        from .timing import intervals

        dwell_steps = intervals(dwell_ms, dt, phases.count("squeeze"))
    with wp.ScopedDevice(device):
        trace, weight, seconds, tol = _rollout(
            cases, prepared, settings, criteria, timeline, pre_end, tracking, dwell_steps, normal_damping
        )
    isolate = (
        tracking or dwell_steps is not None or "object_mass_kg" in (getattr(cases[0], "report", None) or {})
    )
    if not isolate and _invalid(trace):
        raise RuntimeError("Invalid simulation state in batch")
    reports = []
    start = 0
    for case, setup, out in zip(cases, prepared, outputs, strict=True):
        end = start + len(case.loads)
        part = {key: values[start:end] for key, values in trace.items()}
        if isolate and _invalid(part):
            # A nonfinite trial invalidates its whole case, not the neighboring demonstrations.
            reports.append({"dot_error": "Invalid simulation state in DOT case"})
            start = end
            continue
        reports.append(
            _save(
                case,
                out,
                setup[1],
                part,
                dt,
                timeline,
                phases,
                pre_end,
                weight,
                criteria,
                seconds,
                tol,
                device,
                len(trace["lift"]),
                tracking,
                dwell_steps,
                normal_damping,
            )
        )
        start = end
    return reports


def _save(
    case,
    out,
    centers,
    trace,
    dt,
    timeline,
    phases,
    pre_end,
    weight,
    criteria,
    seconds,
    tol,
    device,
    batch_worlds,
    tracking=None,
    dwell_steps=None,
    normal_damping="absolute",
):
    reports = []
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    saved_phases = phases
    goals = trace.pop("goals", None)
    if goals is None:
        goals = np.broadcast_to(centers, trace["forces"].shape).copy()
    if dwell_steps is not None:
        from .timing import launch_frames

        expected = launch_frames(
            trace["matched"],
            trace["conditions"],
            phases.index("squeeze"),
            pre_end,
            dwell_steps,
            criteria,
            weight,
        )
        if not np.array_equal(expected, trace["launch_frame"]):
            raise RuntimeError("GPU and recorded contact windows disagree")
        saved_phases = np.full((len(case.loads), len(phases)), "unused", dtype="U8")
    for j, command in enumerate(case.loads):
        evidence = LiftEvidence(
            case.targets["finger_names"], weight, dt, start_mode="at_targets", criteria=criteria
        )
        y = trace["bottom"][j]
        started = bool(trace["lift"][j])
        gate = pre_end
        trial_phases = phases
        if dwell_steps is not None:
            gate = int(trace["launch_frame"][j]) if started else pre_end
            trial_phases = phases[: gate + 1] + (phases[pre_end + 1 :] if started else [])
            if len(trial_phases) != trace["valid_frames"][j]:
                raise RuntimeError("Invalid per-load timeline")
            saved_phases[j, : len(trial_phases)] = trial_phases
        if not tracking and started:
            goals[j, gate + 1 : len(trial_phases), :, 2] += timeline[pre_end + 1 :, None, 1]
            goals[j, len(trial_phases) :] = goals[j, len(trial_phases) - 1]
        for t, phase in enumerate(trial_phases):
            table, upward, interference = map(float, trace["conditions"][j, t])
            evidence.observe(
                time_s=t * dt,
                phase=phase,
                table_force_n=table,
                matched_loads_n=trace["matched"][j, t],
                matched_upward_n=upward,
                rise_m=float(y[t] - y[0]),
                bottom_clearance_m=float(y[t]),
                clean_contacts=interference < criteria.contact_threshold_n,
            )
            if t == gate and (dwell_steps is None or started):
                ready = (
                    evidence.seated
                    and evidence.support_source(table, upward)
                    and np.all(trace["matched"][j, t] >= criteria.contact_threshold_n)
                    and interference < criteria.contact_threshold_n
                )
                if bool(ready) != bool(trace["lift"][j]):
                    raise RuntimeError("Inconsistent pre-lift gate")
        result = evidence.report()
        outcome = (
            "held"
            if result["success"]
            else "lost_or_insufficient_hold"
            if started
            else "not_seated_at_lift"
        )
        result.update(
            lift_command_started=started,
            result=outcome,
            command_n=command.tolist(),
            final_rise_m=float(y[len(trial_phases) - 1] - y[0]),
        )
        if dwell_steps is not None:
            result.update(launch_s=gate * dt if started else None, valid_frames=len(trial_phases))
        if tracking and started:
            xy = trace["position"][j, gate : len(trial_phases), :2].astype(float)
            rotation = trace["rotation"][j, gate : len(trial_phases)].astype(float)
            cosine = (np.einsum("tij,ij->t", rotation, rotation[0]) - 1) * 0.5
            result.update(
                max_xy_mm=float(1000 * np.linalg.norm(xy - xy[0], axis=1).max()),
                max_rotation_deg=float(np.rad2deg(np.arccos(np.clip(cosine.min(), -1, 1)))),
            )
        reports.append(result)
    save_npz(
        out / "batch.npz",
        dict(
            **trace,
            goals=goals,
            phases=saved_phases,
            time_s=np.arange(len(phases)) * dt,
            loads=case.loads,
            centers=centers,
            pose=case.pose,
        ),
    )
    summary = {
        "trials": reports,
        "worlds": len(reports),
        "steps_per_world": len(phases) - 1,
        "gpu_rollout_s": seconds * len(reports) / batch_worlds,
        "solver_tolerance": tol,
        "batch_rollout_s": seconds,
        "batch_worlds": batch_worlds,
        "timestep_s": dt,
        "device": str(device),
        "physical_object_sha256": case.fingerprint,
    }
    if tracking:
        summary["tracking"] = tracking
    if "position_result_sha256" in (getattr(case, "report", None) or {}):
        summary["targets_sha256"] = digest(case.folder / "targets.npz")
    if "object_mass_kg" in (getattr(case, "report", None) or {}):
        if not np.isclose(weight, case.report["weight_n"], rtol=1e-8, atol=1e-10):
            raise ValueError("DOT and hand scenes disagree on object weight")
        summary.update(object_mass_kg=case.report["object_mass_kg"], weight_n=weight)
    if dwell_steps is not None:
        summary.update(dwell_ms=dwell_steps * dt * 1000, deadline_s=pre_end * dt)
    if normal_damping != "absolute":
        summary["normal_damping"] = normal_damping
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary
