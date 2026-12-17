"""CPU reference, GPU lift and bounded CPU hand workers for shared-mesh batches."""

import traceback
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import nullcontext
from copy import copy
from dataclasses import replace
from hashlib import sha256
from itertools import groupby
from multiprocessing import get_context
from os import getpid
from time import perf_counter

from .pilot import run_cpu, run_hand


def best(trials, loads):
    """Match dot_search, including the first successful candidate rule."""
    for i, trial in enumerate(trials):
        if trial["success"]:
            return i
    return max(
        range(len(trials)),
        key=lambda i: (
            trials[i]["lift_command_started"],
            trials[i]["best_hold_s"],
            trials[i]["peak_matched_rise_m"],
            -float(sum(loads[i])),
        ),
    )


def dot_pair(case, path, args, row):
    from .dot import run_gpu

    cpu = []
    mode = getattr(args, "normal_damping", "absolute")
    if not args.gpu_only:
        start = perf_counter()
        cpu = [run_cpu(case, i, path / "cpu" / str(i), normal_damping=mode) for i in range(len(case.loads))]
        row["dot_cpu_s"] = perf_counter() - start
        a = best(cpu, case.loads)
        row.update(cpu_selected=a, dot_cpu=bool(cpu[a]["success"]), dot_cpu_hold_s=cpu[a]["final_hold_s"])
        if case.selected is not None:
            row["cpu_reproduced_archive"] = bool(
                a == case.selected and cpu[a]["success"] == case.report["success"]
            )
    start = perf_counter()
    summary = run_gpu(case, path / "gpu", args.device, normal_damping=mode)
    row["dot_gpu_s"] = perf_counter() - start
    reference = record_gpu(case, path / "gpu", row, summary)
    if cpu:
        row["trial_agreement"] = sum(
            bool(x["success"]) == bool(y["success"]) for x, y in zip(cpu, summary["trials"], strict=True)
        )
        return {"backend": "cpu", "selected": a, "report": cpu[a], "trial_dir": path / "cpu" / str(a)}
    return reference


def record_gpu(case, path, row, summary):
    row["batch_worlds"] = summary["batch_worlds"]
    gpu = summary["trials"]
    b = best(gpu, case.loads)
    row.update(
        gpu_selected=b,
        dot_gpu=bool(gpu[b]["success"]),
        dot_gpu_hold_s=gpu[b]["final_hold_s"],
        dot_rollout_s=summary["gpu_rollout_s"],
        dot_gpu_steps=summary["worlds"] * summary["steps_per_world"],
    )
    return {"backend": "gpu", "selected": b, "report": gpu[b], "trial_dir": path}


def hand_pair(case, path, args, row):
    from .hand import warp_hand

    if not args.gpu_only:
        start = perf_counter()
        cpu = run_hand(case, path / "cpu")
        row.update(
            hand_cpu_s=perf_counter() - start,
            hand_cpu=bool(cpu["physical_success"]),
            hand_cpu_cm=cpu["final_cm"],
            hand_cpu_hold_s=cpu["final_hold_s"],
            hand_cpu_strict=bool(cpu["strict_success"]),
            hand_reference=cpu["reference"],
        )
        if "force_qp" in case.report:
            for key in (
                "tip_commands",
                "tip_clipped",
                "tip_clipped_by_finger",
                "tip_peak_request_n",
                "tip_clipped_excess_n",
                "saturation_frames",
                "force_rmse_n",
                "moment_rmse_nm",
            ):
                row[key] = cpu[key]
    if args.hybrid:
        return
    start = perf_counter()
    with warp_hand(args.device) as stats:
        gpu = run_hand(case, path / "gpu")
    if stats.gpu_steps != 1600 * 8 or stats.cpu_steps:
        raise RuntimeError(f"Unexpected hand integration count: {stats}")
    row.update(
        hand_gpu_s=perf_counter() - start,
        hand_gpu=bool(gpu["physical_success"]),
        hand_gpu_cm=gpu["final_cm"],
        hand_gpu_hold_s=gpu["final_hold_s"],
        hand_gpu_strict=bool(gpu["strict_success"]),
        hand_cpu_steps=stats.cpu_steps,
        hand_gpu_steps=stats.gpu_steps,
        hand_cpu_observations=stats.cpu_observations,
        hand_reference=gpu["reference"],
    )


def record_error(row, stage, exc, path):
    row[stage + "_error"] = f"{type(exc).__name__}: {exc}"
    (path / (stage + "_error.log")).write_text(traceback.format_exc(), encoding="utf-8")
    print(f"  {stage} error: {exc}")


def _finish_hand(case, attempt, args, row, reference):
    start = perf_counter()
    path = args.output / row["traces"]
    try:
        if args.mode == "frozen":
            from .frozen_hand import prepare_replay

            root = attempt / f"_references_{getpid()}"
            row["reference_backend"] = reference["backend"]
            try:
                case = prepare_replay(case, root, **reference)
            except ValueError as exc:
                if str(exc) != "No clear near-grasp start for this hand and demonstration":
                    raise
                row["hand_status"] = "no_clear_start"
                return row
            row["reference_path"] = str(case.folder.relative_to(args.output))
        else:
            row["reference_backend"] = "archive"
        hand_pair(case, path / "hand", args, row)
        row["hand_status"] = "evaluated"
    except Exception as exc:  # noqa: BLE001 - preserve per-case traceback for resume
        record_error(row, "hand", exc, path)
    finally:
        row["elapsed_s"] += perf_counter() - start
    return row


def _begin(item, attempt, args):
    name, n, case, status = item
    row = {"case": name, "fingers": n, "status": status, "elapsed_s": 0.0}
    if getattr(args, "normal_damping", "absolute") != "absolute":
        row["normal_damping"] = args.normal_damping
    if status == "qp_error":
        row["dot_error"] = f"QP failed. See {attempt.name}/_prepared/{name}/{n}f/qp_error.json"
    if case is not None:
        path = attempt / "traces" / name / f"{n}f"
        path.mkdir(parents=True, exist_ok=False)
        row.update(trials=len(case.loads), traces=str(path.relative_to(args.output)))
        if "object_mass_kg" in case.report:
            row.update(object_mass_kg=case.report["object_mass_kg"], weight_n=case.report["weight_n"])
        if "position_result_sha256" in case.report:
            for key in ("position_result_sha256", "parts", "parts_sha256", "pose_sha256", "table_shift_m"):
                row[key] = case.report[key]
        if "force_qp" in case.report:
            plan = case.report["force_qp"]
            row.update({k: v for k, v in plan.items() if k != "predicted_forces_world_n"})
            row.update(
                stage1_sha256=case.report["stage1_sha256"],
                physical_sha256=case.fingerprint,
                normal_loads_n=case.loads[0].tolist(),
            )
        if args.mode == "frozen":
            key = "initial_balanced" if args.no_settle else "resting_balanced"
            row[key] = bool(case.report["support"]["balanced"])
        else:
            row["archive_selected"] = case.selected
            row["archive_success"] = bool(case.report["success"])
    return row


def evaluate(item, attempt, args):
    row = _begin(item, attempt, args)
    case = item[2]
    if case is None:
        return row
    path = args.output / row["traces"]
    print(f"  {case.name} {case.n}f | {len(case.loads)} load candidates")
    reference = None
    if args.stage != "hand":
        start = perf_counter()
        try:
            reference = dot_pair(case, path / "dot", args, row)
        except Exception as exc:  # noqa: BLE001 - preserve per-case traceback for resume
            record_error(row, "dot", exc, path)
        row["elapsed_s"] = perf_counter() - start
    if args.stage != "dot" and (args.mode != "frozen" or reference):
        return _finish_hand(case, attempt, args, row, reference)
    return row


def _completed(pending, block):
    if pending:
        complete, _ = wait(pending, timeout=None if block else 0, return_when=FIRST_COMPLETED)
        for task in complete:
            pending.remove(task)
            yield task.result()


def batched(items, attempt, args, *, tracking=None, dwell_ms=None):
    """Run shared-mesh DOT batches. Only native hand workers run in subprocesses."""
    from .dot import run_many

    details = (
        tracking
        or getattr(args, "timing", False)
        or getattr(args, "hrdex_mass", False)
        or dwell_ms is not None
    )
    pool = (
        ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"))
        if args.hybrid
        else nullcontext()
    )
    pending = set()
    with pool as workers:
        for obj, group in groupby(items, key=lambda item: item[0].split("/")[0]):
            batches = defaultdict(list)
            print(f"  {obj} | preparing frozen sites")
            for item in group:
                row = _begin(item, attempt, args)
                case = item[2]
                if case is None:
                    yield row
                else:
                    vertices = sha256(case.vertices.tobytes()).digest()
                    batches[case.n, case.fingerprint, vertices].append((case, row))
            for entries in batches.values():
                paths = [args.output / row["traces"] / "dot/gpu" for case, row in entries]
                count = sum(len(c.loads) for c, _ in entries)
                print(f"  {obj} {entries[0][0].n}f | {len(entries)} cases, {count} GPU worlds")
                start = perf_counter()
                try:
                    results = run_many(
                        [case for case, _ in entries],
                        paths,
                        args.device,
                        tracking=tracking,
                        dwell_ms=dwell_ms,
                        normal_damping=getattr(args, "normal_damping", "absolute"),
                    )
                except Exception as exc:  # noqa: BLE001 - preserve per-case traceback for resume
                    for (_, row), path in zip(entries, paths, strict=True):
                        record_error(row, "dot", exc, path.parent.parent)
                        yield row
                    continue
                elapsed = perf_counter() - start
                for (case, row), path, result in zip(entries, paths, results, strict=True):
                    # Share joint compute time by simulated world count, never count it twice.
                    row["elapsed_s"] = row["dot_gpu_s"] = elapsed * len(case.loads) / count
                    if details:
                        if "dot_error" in result:
                            row["dot_error"] = result["dot_error"]
                            yield row
                            continue
                        row["lift_started"] = any(t["lift_command_started"] for t in result["trials"])
                    ref = record_gpu(case, path, row, result)
                    if details:
                        chosen = ref["report"]
                        if getattr(args, "timing", False):
                            row["launch_s"] = chosen.get(
                                "launch_s", 0.75 if chosen["lift_command_started"] else None
                            )
                        row.update(
                            outcome=chosen["result"],
                            max_xy_mm=chosen.get("max_xy_mm"),
                            max_rotation_deg=chosen.get("max_rotation_deg"),
                        )
                    if args.stage == "dot":
                        yield row
                    elif workers is None:
                        yield _finish_hand(case, attempt, args, row, ref)
                    else:
                        # The worker needs the object pose and mesh. Avoid pickling
                        # all video observations and hull candidates per hand.
                        demo = copy(case.demo)
                        demo.clouds = []
                        demo.hull_planes = demo.hull_ids = demo.normals = demo.faces = None
                        item = replace(case, demo=demo)
                        pending.add(workers.submit(_finish_hand, item, attempt, args, row, ref))
                        yield from _completed(pending, len(pending) >= 2 * args.workers)
        while pending:
            yield from _completed(pending, True)
