"""Trigger DOT ascent after sustained contact in the original squeeze window."""

from collections import Counter

import numpy as np

from ..stage05_lift import LiftCriteria

METHODS = ("A_fixed", "A_ready", "B_fixed", "B_ready")


def intervals(dwell_ms, dt, observations):
    steps = round(dwell_ms / (1000 * dt))
    if not 0 <= steps < observations or not np.isclose(steps * dt * 1000, dwell_ms, rtol=0, atol=1e-8):
        raise ValueError("Dwell must be a whole number of steps inside the squeeze window")
    return steps


def launch_frames(matched, conditions, first, last, dwell_steps, criteria, weight):
    """Independent check of the first valid trigger, ignoring all later motion."""
    table, up, interference = np.moveaxis(conditions[:, : last + 1], 2, 0)
    supported = table >= criteria.support_threshold_n
    carry = max(weight - criteria.support_threshold_n, weight * criteria.min_upward_weight_fraction)
    ready = (
        (matched[:, : last + 1].min(axis=2) >= criteria.contact_threshold_n)
        & (interference < criteria.contact_threshold_n)
        & (supported | (np.maximum.accumulate(supported, axis=1) & (up >= carry)))
    )
    ready[:, :first] = False
    # Count consecutive observations since the last failed check in each world.
    index = np.arange(last + 1)[None, :]
    reset = np.maximum.accumulate(np.where(ready, -1, index), axis=1)
    valid = index - reset > dwell_steps
    return np.where(valid.any(axis=1), valid.argmax(axis=1), -1)


def select(args, failures):
    """Select on archived A measurements only, before evaluating either controller."""
    criteria = LiftCriteria()
    selected = {}
    for key, item in failures.items():
        if item["started"]:
            continue
        with np.load(args.baseline / item["trace"] / "batch.npz", allow_pickle=False) as z:
            phases = z["phases"]
            squeeze = np.flatnonzero(phases == "squeeze")
            time = z["time_s"]
            first, last = int(squeeze[0]), int(squeeze[-1])
            if not np.isclose(time[last], 0.75) or z["lift"].any() or len(z["lift"]) != item["trials"]:
                raise ValueError(f"Invalid A squeeze trace for {key}")
            dt = float(time[1] - time[0])
            dwell = intervals(args.dwell_ms, dt, len(squeeze))
            # A case is load-limited only if no command loads every DOT at the deadline.
            low = not (z["normal"][:, last, :].min(axis=1) >= criteria.contact_threshold_n).any()
            if not low and not args.all_gated:
                continue
            matched, conditions = z["matched"], z["conditions"]
            if (launch_frames(matched, conditions, last, last, 0, criteria, 0.12 * 9.81) >= 0).any():
                raise ValueError(f"Inconsistent A verdict for {key}")
            candidates = launch_frames(matched, conditions, first, last, dwell, criteria, 0.12 * 9.81)
            first_ready = min((int(t) for t in candidates if t >= 0), default=None)
            selected[key] = dict(
                item,
                low_load=low,
                archived_ready_s=None if first_ready is None else first_ready * dt,
            )
    if not selected:
        raise ValueError("No matching unstarted DOT cases in A")
    return selected


def report(selected, counts, done, dwell_ms):
    """Separate launch, physical success, paired changes and numerical errors."""
    total = sum(counts.values())
    low = sum(x["low_load"] for x in selected.values())
    available = sum(x["archived_ready_s"] is not None for x in selected.values())
    lines = [
        "# DOT 압착 종료 시점 비교",
        "",
        (
            f"기존 A는 {counts['success']}/{total}건 성공했고 {counts['failure']}건 실패했다. "
            f"GPU 오류 {counts['error']}건과 미측정 {counts['skipped']}건은 제외했다."
        ),
        f"이 비교는 A가 상승하지 못한 {len(selected)}건을 대상으로 하며 이 중 {low}건은 초기 법선력 부족이다.",
        (
            f"기존 기록에서 {dwell_ms} ms 연속 조건을 만족한 사례는 {available}/{len(selected)}건이다. "
            "이는 과거 궤적에서 확인한 상승 기회다."
        ),
        "",
        "A는 초기 DOT 목표를 고정한다. B는 상승 직전까지 물체 자세를 추적한다.",
        f"fixed는 0.75초에 한 번 판정한다. ready는 압착 중 조건을 {dwell_ms} ms 연속 만족하면 상승한다.",
        "네 조건을 독립적으로 다시 실행한다. 각 행의 분모는 원래 선정한 건수다.",
        "",
        "| 대상 | 조건 | 판정/대상 | 상승 개시/대상 | 인양 성공/대상 | 오류 | 대기 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    groups = [("전체", list(selected))]
    groups.extend((f"{n}지", [k for k in selected if k[1] == n]) for n in sorted({k[1] for k in selected}))
    if 0 < low < len(selected):
        groups.append(("초기 법선력 부족", [k for k, v in selected.items() if v["low_load"]]))
    for name, keys in groups:
        size = len(keys)
        for method in METHODS:
            rows = [done[k, method] for k in keys if (k, method) in done]
            good = [v for v in rows if not v.get("dot_error")]
            started = sum(v["lift_started"] for v in good)
            success = sum(v["dot_gpu"] for v in good)
            lines.append(
                f"| {name} | {method} | {len(good)}/{size} | {started}/{size} | "
                f"{success}/{size} ({100 * success / size:.1f}%) | {len(rows) - len(good)} | {size - len(rows)} |"
            )
    lines += ["", "## 동일 사례에서 시작 시점만 바꾼 결과", ""]
    for mode in ("A", "B"):
        outcomes = Counter()
        for key in selected:
            a, b = [done.get((key, mode + suffix), {}).get("dot_gpu") for suffix in ("_fixed", "_ready")]
            if a is not None and b is not None:
                outcomes[a, b] += 1
        lines.append(
            f"- {mode} 비교 가능 {sum(outcomes.values())}/{len(selected)}건 중 "
            f"ready만 성공 {outcomes[False, True]}건, fixed만 성공 {outcomes[True, False]}건, "
            f"둘 다 성공 {outcomes[True, True]}건, 둘 다 실패 {outcomes[False, False]}건이다."
        )
    lines += ["", "[시연별 결과](summary.csv)의 시작 시각은 선택된 하중의 압착 종료 시점이다."]
    table = []
    for key, item in selected.items():
        record = {k: item[k] for k in ("case", "fingers", "low_load", "trials", "archived_ready_s")}
        for method in METHODS:
            row = done.get((key, method), {})
            for field in (
                "lift_started",
                "dot_gpu",
                "launch_s",
                "outcome",
                "gpu_selected",
                "dot_gpu_hold_s",
                "dot_error",
                "traces",
            ):
                record[f"{method}_{field}"] = row.get(field)
        table.append(record)
    return lines, table
