"""Compare DOT tracking or launch timing on failures of one frozen no-settle run."""

import argparse
import csv
from collections import Counter
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter

import numpy as np

from ..compare.full import checkpoint, read
from ..files import digest
from . import timing
from .__main__ import before_damping, before_mass, before_mesh, before_preload, before_qp, before_timing, hardware
from .frozen import frozen_plan, iter_frozen, pending_recordings
from .runner import batched

METHODS = ("B", "C")


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("runs/gpu_frozen_both_hybrid_no_settle"))
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--timing", action="store_true", help="Compare fixed and contact-triggered starts for A and B"
    )
    parser.add_argument("--dwell-ms", type=int, help="Required continuous contact in ms, default 20")
    parser.add_argument(
        "--all-gated", action="store_true", help="Include all no-start A cases in the timing study"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--plan", action="store_true", help="Verify the cohort without integration or writes"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Retry only missing or errored method results"
    )
    parser.set_defaults(mode="frozen", stage="dot", no_settle=True, gpu_only=True, hybrid=False)
    args = parser.parse_args(argv)
    default = Path("runs/gpu_dot_tracking_failed")
    if args.timing:
        if args.dwell_ms is None:
            args.dwell_ms = 20
        if not 0 <= args.dwell_ms <= 448 or args.dwell_ms % 2:
            parser.error("--dwell-ms must be an even number from 0 to 448")
        tag = "gated" if args.all_gated else "contact"
        default = Path(f"runs/gpu_dot_timing_{tag}_{args.dwell_ms}ms")
    elif args.all_gated or args.dwell_ms is not None:
        parser.error("--dwell-ms and --all-gated require the timing experiment")
    args.output, args.baseline = (args.output or default).resolve(), args.baseline.resolve()
    return args


def cohort(args):
    """Freeze A's manifest order. A hand failure is neither necessary nor sufficient."""
    baseline = args.baseline
    config = read(baseline / "config.json")
    if (
        config["mode"] != "frozen"
        or "mass_source" in config
        or config.get("initial_pose") != "stage1_reference"
        or not (config["gpu_only"] or config["hybrid"])
    ):
        raise ValueError("Expected a frozen GPU DOT baseline with --no-settle")
    stage = Path(config["input"]).resolve()
    if any(args.output.is_relative_to(path) for path in (baseline, stage)):
        raise ValueError("Choose an output outside both inputs")
    if digest(stage / "completed.json") != config["inputs"]["completed.json"]:
        raise ValueError("Stage 1 manifest changed since baseline A")
    available = set(frozen_plan(stage))
    pairs = [tuple(p) for p in config["pairs"]]
    if not pairs or len(set(pairs)) != len(pairs) or not set(pairs) <= available:
        raise ValueError("Invalid baseline pair list")
    counts = Counter()
    selected = {}
    for key in pairs:
        name, n = key
        path = baseline / "pairs" / name / f"{n}f.json"
        row = read(path)
        if (row["case"], row["fingers"]) != key:
            raise ValueError(f"Wrong A checkpoint {path}")
        if row.get("dot_error"):
            counts["error"] += 1
        elif row["status"] != "ready":
            counts["skipped"] += 1
        elif row.get("dot_gpu") is True:
            counts["success"] += 1
        elif row.get("dot_gpu") is False:
            folder = (baseline / row["traces"] / "dot/gpu").resolve()
            if not folder.is_relative_to(baseline) or not (folder / "batch.npz").is_file():
                raise ValueError(f"Missing A trace for {key}")
            summary = folder / "summary.json"
            trials = read(summary)["trials"]
            if not trials or len(trials) != row["trials"] or any(t["success"] is not False for t in trials):
                raise ValueError(f"Not a confirmed DOT failure: {key}")
            selected[key] = {
                "case": name,
                "fingers": n,
                "trials": len(trials),
                "started": any(t["lift_command_started"] for t in trials),
                "trace": str(folder.relative_to(baseline)),
                "summary_sha256": digest(summary),
            }
            counts["failure"] += 1
        else:
            raise ValueError(f"Missing DOT verdict in {path}")
    if not selected:
        raise ValueError("No measured DOT failures")
    return stage, selected, counts


def verify_case(baseline, row, case):
    """Refuse changes to the physical model, pose, probe placement or load order."""
    src = baseline / row["trace"]
    if case is None or digest(src / "summary.json") != row["summary_sha256"]:
        raise ValueError(f"Cannot reproduce the A inputs for {src}")
    original = read(src / "summary.json")
    centers = case.demo.world(case.targets["aligned_centers_object_m"])
    with np.load(src / "batch.npz", allow_pickle=False) as z:
        if (
            case.fingerprint != original["physical_object_sha256"]
            or not np.array_equal(z["pose"], case.pose)
            or not np.array_equal(z["loads"], case.loads)
            or not np.array_equal(case.loads, [t["command_n"] for t in original["trials"]])
            or z["centers"].shape != centers.shape
            or not np.allclose(z["centers"], centers, rtol=0, atol=1e-9)
        ):
            raise ValueError(f"Different DOT inputs from A for {case.name}/{case.n}f")


def result_path(root, key, method):
    name, n = key
    return root / "pairs" / name / f"{n}f" / f"{method}.json"


def completed(root, selected, methods=METHODS):
    done = {}
    for key in selected:
        for method in methods:
            file = result_path(root, key, method)
            if not file.exists():
                continue
            row = read(file)
            if (row["case"], row["fingers"]) != key or row["method"] != method:
                raise ValueError(f"Mismatched tracking result: {file}")
            if not row.get("dot_error") and type(row.get("dot_gpu")) is bool:
                done[key, method] = row
    return done


def records(args, stage, selected, done, attempt):
    methods = timing.METHODS if args.timing else METHODS
    pending = {key for key in selected if any((key, m) not in done for m in methods)}
    names = pending_recordings(pending, by_object=True)
    stream = iter_frozen(stage, attempt, names, pending=pending, no_settle=True)
    for obj, group in groupby(stream, key=lambda item: item[0].partition("/")[0]):
        items = list(group)
        for name, n, case, _ in items:
            verify_case(args.baseline, selected[name, n], case)
        for method in methods:
            # Methods share the same cohort regardless of any previous outcomes.
            todo = [item for item in items if (item[:2], method) not in done]
            if todo:
                print(f"{method} / {obj} | {len(todo)} cases")
                options = {"tracking": method}
                if args.timing:
                    options = {
                        "tracking": None if method.startswith("A_") else "B",
                        "dwell_ms": args.dwell_ms if method.endswith("_ready") else None,
                    }
                for row in batched(todo, attempt / method, args, **options):
                    yield dict(row, method=method)


def publish(root, selected, counts, done):
    planned = sum(counts.values())
    lines = [
        "# 기존 DOT 인양 실패 사례의 위치 추적 비교",
        "",
        (
            f"A는 고정 목표로 전체 {planned}건 중 {counts['success']}건을 인양했다. "
            f"실패 {len(selected)}건만 재평가하며 GPU 오류 {counts['error']}건과 미측정 {counts['skipped']}건은 제외했다."
        ),
        "B는 압착 직후의 목표 위치에서 수직으로 올린다. C는 상승과 유지 중에도 물체의 수평 이동과 회전을 따른다.",
        "성공률 분모는 각 행에서 A가 실패한 전체 사례다. 기존 성공 사례의 유지 여부는 이 비교로 알 수 없다.",
        "",
        "| 구분 | 방식 | 판정/대상 | 성공/대상 | 상승 미개시 | 상승 후 실패 | 오류 | 대기 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    groups = [("전체", list(selected))]
    groups.extend((f"{n}지", [k for k in selected if k[1] == n]) for n in sorted({k[1] for k in selected}))
    for started, label in [(False, "A 상승 미개시"), (True, "A 상승 후 실패")]:
        groups.append((label, [k for k, v in selected.items() if v["started"] == started]))
    for label, keys in groups:
        size = len(keys)
        if not size:
            continue
        for method in METHODS:
            rows = [done[key, method] for key in keys if (key, method) in done]
            measured = [r for r in rows if not r.get("dot_error")]
            won = sum(r["dot_gpu"] for r in measured)
            gated = sum(not r["lift_started"] for r in measured)
            lines.append(
                f"| {label} | {method} | {len(measured)}/{size} | {won}/{size} ({100 * won / size:.1f}%) "
                f"| {gated} | {len(measured) - won - gated} | {len(rows) - len(measured)} | {size - len(rows)} |"
            )
    outcomes = Counter()
    table = []
    for key, a in selected.items():
        record = {"case": key[0], "fingers": key[1], "A_started": a["started"], "trials": a["trials"]}
        for method in METHODS:
            row = done.get((key, method), {})
            for field in (
                "dot_gpu",
                "lift_started",
                "outcome",
                "gpu_selected",
                "dot_gpu_hold_s",
                "max_xy_mm",
                "max_rotation_deg",
                "dot_error",
                "traces",
            ):
                record[f"{method}_{field}"] = row.get(field)
        b, c = record["B_dot_gpu"], record["C_dot_gpu"]
        if b is not None and c is not None:
            outcomes[b, c] += 1
        table.append(record)
    lines += [
        "",
        (
            f"두 방식 모두 판정한 {sum(outcomes.values())}/{len(selected)}건 중 "
            f"둘 다 성공 {outcomes[True, True]}건, B만 성공 {outcomes[True, False]}건, "
            f"C만 성공 {outcomes[False, True]}건, 둘 다 실패 {outcomes[False, False]}건이다."
        ),
        "",
        "[시연별 결과](summary.csv)에서 각 방식의 선택 하중과 최대 수평 이동량, 회전각을 확인할 수 있다.",
    ]
    _write(root, lines, table)


def _write(root, lines, table):
    with TemporaryDirectory(dir=root) as tmp:
        csv_path = Path(tmp) / "summary.csv"
        with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        report = Path(tmp) / "report.md"
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        for path in (csv_path, report):
            path.replace(root / path.name)


def run(args):
    stage, selected, counts = cohort(args)
    methods = timing.METHODS if args.timing else METHODS
    if args.timing:
        selected = timing.select(args, selected)
    root = args.output
    source = Path(__file__).resolve().parents[1]
    spec = {
        **hardware(args),
        "methods": list(methods),
        "baseline": str(args.baseline),
        "baseline_sha256": digest(args.baseline / "config.json"),
        "counts": dict(counts),
        "failures": list(selected.values()),
        "code": {str(p.relative_to(source)): digest(p) for p in sorted(source.rglob("*.py"))},
    }
    if args.timing:
        spec.update(dwell_ms=args.dwell_ms, all_gated=args.all_gated)
    done = {}
    if args.resume:
        saved = read(root / "config.json")
        prior = before_mass(spec)
        if saved not in (spec, before_mesh(spec), before_damping(spec), before_preload(spec), before_qp(spec), prior) and (
            args.timing or saved != before_timing(prior)
        ):
            raise ValueError("Different A results, code or hardware. Choose a fresh --output.")
        done = completed(root, selected, methods)
    total = len(selected) * len(methods)
    print(
        f"A: {counts['success']}/{sum(counts.values())} successes | {counts['failure']} measured failures "
        f"| {counts['error']} errors | {counts['skipped']} skipped"
    )
    print("Frozen failures per hand:", dict(sorted(Counter(n for _, n in selected).items())))
    trials = sum(x["trials"] for x in selected.values())
    print(
        f"{', '.join(methods)} | {len(selected)} cases and {trials} loads per method | {len(methods) * trials} total loads"
    )
    if args.timing:
        available = sum(v["archived_ready_s"] is not None for v in selected.values())
        print(
            f"Archived A met the {args.dwell_ms} ms condition in {available}/{len(selected)} cases (before lift)"
        )
    print(f"{len(done)}/{total} complete | {total - len(done)} remaining | {root}")
    if args.plan:
        return

    def refresh():
        if args.timing:
            _write(root, *timing.report(selected, counts, done, args.dwell_ms))
        else:
            publish(root, selected, counts, done)

    if not args.resume:
        root.mkdir(parents=True, exist_ok=False)
        checkpoint(root / "config.json", spec)
    if len(done) < total:
        attempt = Path(mkdtemp(prefix="batch_", dir=root))
        start = perf_counter()
        planned = total - len(done)
        for row in records(args, stage, selected, done, attempt):
            key = row["case"], row["fingers"]
            method = row["method"]
            path = result_path(root, key, method)
            path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint(path, row)
            done[key, method] = row
            if len(done) % 32 == 0 or row.get("dot_error"):
                refresh()
            print(
                f"[{len(done)}/{total}] {method} {key[0]} {key[1]}f {row.get('dot_error') or row['outcome']}"
            )
        checkpoint(attempt / "timing.json", {"wall_s": perf_counter() - start, "planned": planned})
    refresh()
    print(root / "report.md")
    for method in methods:
        won = sum(done.get((key, method), {}).get("dot_gpu") is True for key in selected)
        print(f"{method}: {won}/{len(selected)} recovered")
    errors = sum(bool(r.get("dot_error")) for r in done.values())
    if errors or len(done) != total:
        raise SystemExit(f"Errors: {errors}, missing: {total - len(done)}. Inspect logs and --resume.")


if __name__ == "__main__":
    run(arguments())
