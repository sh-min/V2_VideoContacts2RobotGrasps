"""Pair G placement, DOT lift and measured hand transfer on the planned roster."""

import csv
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

LEVELS = (3, 5, 8)
DOT_FIELDS = (
    "dot_gpu",
    "dot_gpu_s",
    "dot_gpu_hold_s",
    "lift_started",
    "height_status",
    "peak_cm",
    *(f"{metric}_{cm}" for cm in LEVELS for metric in ("reach", "hold", "strict")),
    "outcome",
)
HAND_FIELDS = (
    "hand_cpu",
    "hand_cpu_strict",
    "hand_reference",
    "hand_cpu_hold_s",
    "hand_peak_cm",
    "hand_cpu_cm",
    *(f"hand_reach_{cm}" for cm in LEVELS),
    "pre_count",
    "missing_at_lift",
    "missing_pre",
    "hand_up_ratio",
    "force_rmse_n",
    "moment_rmse_nm",
    "hand_fit_max_mm",
    "hand_trace",
    "hand_cpu_s",
)
FIELDS = (
    "case",
    "fingers",
    "mass_kg",
    "I_dot",
    "J_hand",
    "I_J_both",
    "placed",
    "balanced",
    "status",
    "stage",
    "G_dot",
    "G_both",
    *DOT_FIELDS,
    "dot_error",
    "traces",
    "hand_status",
    *HAND_FIELDS,
    "hand_error",
    "work",
)


def _row(job, dot, hand):
    # Keep cumulative outcomes distinct from individual measurements. Failed
    # placement ends the pipeline, but there is no dynamic trial in this case.
    row = {
        k: job[k] for k in ("case", "fingers", "mass_kg", "I_dot", "J_hand", "placed", "balanced", "status")
    }
    row.update(I_J_both=job["I_dot"] and job["J_hand"], G_dot=None, G_both=None)
    if dot is not None and job["placed"] is not True:
        raise ValueError("Unexpected DOT trial without verified placement")
    if hand is not None and (not dot or dot.get("dot_error") or dot.get("dot_gpu") is not True):
        raise ValueError("Unexpected hand trial without DOT success")
    if job["placed"] is None:
        return dict(row, stage="upstream_error")
    if not job["placed"]:
        return dict(row, stage="unplaced", G_dot=False, G_both=False)
    if dot is None:
        return dict(row, stage="dot_pending")
    row.update(traces=dot.get("traces"), dot_error=dot.get("dot_error"))
    if row["dot_error"]:
        return dict(row, stage="dot_error")
    if not isinstance(dot.get("dot_gpu"), bool):
        raise TypeError("Missing DOT verdict")
    row.update({k: dot.get(k) for k in DOT_FIELDS})
    row["G_dot"] = dot["dot_gpu"]
    if not row["G_dot"]:
        return dict(row, stage="dot_failed", G_both=False)
    if hand is None:
        return dict(row, stage="hand_pending")
    row.update(work=hand.get("work"), hand_error=hand.get("hand_error"), hand_status=hand.get("hand_status"))
    if row["hand_error"]:
        return dict(row, stage="hand_error")
    if not isinstance(hand.get("hand_cpu"), bool):
        raise TypeError("Missing hand verdict")
    row.update({k: hand.get(k) for k in HAND_FIELDS})
    row["G_both"] = hand["hand_cpu"]
    if row["hand_status"] == "no_clear_start":
        if row["G_both"]:
            raise ValueError("Hand success requires a clear start")
        return dict(row, stage="no_clear_start")
    return dict(row, stage="success" if row["G_both"] else "hand_failed")


def _count(rows, field):
    return sum(r.get(field) is True for r in rows)


def _rate(k, n):
    return f"{k:,}/{n:,} ({k / n:.1%})" if n else "—"


def _groups(rows):
    yield "전체", rows
    for n in sorted({r["fingers"] for r in rows}):
        yield f"{n}지", [r for r in rows if r["fingers"] == n]


def _pair(label, rows, old, new):
    values = [(r[old], r[new]) for r in rows if r.get(old) is not None and r.get(new) is not None]
    kept = values.count((True, True))
    gained = values.count((False, True))
    lost = values.count((True, False))
    n = len(values)
    if not n:
        matched = f"0/{len(rows):,}" if rows else "—"
        return f"| {label} | {matched} | — | — | — | — | — | — |"
    before = kept + lost
    return (
        f"| {label} | {n:,}/{len(rows):,} | {_rate(before, n)} | {_rate(kept + gained, n)} | "
        f"{_rate(kept, before)} | {_rate(gained, n - before)} | {_rate(lost, before)} | {gained - lost:+d} |"
    )


def _markdown(rows, stages):
    n = len(rows)
    dot, both = _count(rows, "G_dot"), _count(rows, "G_both")
    lines = [
        "# G 접촉점에서 DOT 인양과 로봇손 전이",
        "",
        (
            f"전체 {n:,}건 중 DOT 인양은 **{_rate(dot, n)}**, 두 단계 성공은 **{_rate(both, n)}**다. "
            f"배치 성공 중 DOT 인양은 **{_rate(dot, _count(rows, 'placed'))}**, "
            f"DOT 인양 성공 후 로봇손 전이율은 **{_rate(both, dot)}**다."
        ),
        (
            f"같은 대상에서 기존 I의 DOT 인양은 {_rate(_count(rows, 'I_dot'), n)}, "
            f"I·J의 두 단계 성공은 {_rate(_count(rows, 'I_J_both'), n)}다."
        ),
        "",
        (
            f"배치 오류 {stages['upstream_error']}건, DOT 오류 {stages['dot_error']}건, 손 오류 "
            f"{stages['hand_error']}건이다. DOT 대기 {stages['dot_pending']}건과 손 대기 "
            f"{stages['hand_pending']}건을 포함해 오류와 대기는 계획 분모에 남긴다."
        ),
        (
            f"배치 실패 {stages['unplaced']}건, DOT 인양 실패 {stages['dot_failed']}건, 충돌 없는 시작 자세 "
            f"미확보 {stages['no_clear_start']}건, 손 인양 실패 {stages['hand_failed']}건이다."
        ),
        "",
        "## 손별 결과와 정적 평형",
        "",
        (
            "G 배치에 성공한 사례를 정적 평형 충족 여부로 나눴다. 두 집단 모두 인양을 시도한다. "
            "손은 DOT 인양 성공 사례에서만 평가한다. 엄격 성공은 손 인양 성공에 동작 유효성과 물체 관통 검사를 추가한다."
        ),
        "",
        "| 대상 | G 배치/대상 | DOT 성공/대상 | 손 성공/DOT 성공 | 두 단계 성공/대상 | 엄격 손 성공/대상 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    groups = list(_groups(rows))
    for flag, label in ((True, "평형 충족"), (False, "평형 미충족")):
        groups.append((label, [r for r in rows if r["placed"] and r["balanced"] is flag]))
    for name, group in groups:
        size = len(group)
        passed, wins = _count(group, "G_dot"), _count(group, "G_both")
        lines.append(
            f"| {name} | {_rate(_count(group, 'placed'), size)} | {_rate(passed, size)} | "
            f"{_rate(wins, passed)} | {_rate(wins, size)} | {_rate(_count(group, 'hand_cpu_strict'), size)} |"
        )
    lines += [
        "",
        "## 기존 I·J와 동일한 시연 및 손에서 비교",
        "",
        (
            "각 단계에서 양쪽 판정이 있는 사례만 비교한다. 오류와 대기는 해당 단계의 전환 건수에서 제외한다. "
            "G 배치 실패는 누적 판정에서 실패로 센다. 손 단독 비교는 양쪽 DOT 인양이 모두 성공한 사례로 한정한다."
        ),
        "",
        "| 단계 | 공통 판정/대상 | 기존 | G | 성공 유지 | 실패 복구 | 성공 후 탈락 | 순증 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        _pair("I → G DOT 인양", rows, "I_dot", "G_dot"),
        _pair("I·J → G 두 단계", rows, "I_J_both", "G_both"),
        _pair("J → G 손 단독", [r for r in rows if r["I_dot"] and r["G_dot"]], "J_hand", "hand_cpu"),
        "",
        "## 인양 높이",
        "",
        (
            "높이 도달 건수는 누적으로 집계한다. DOT은 배치 성공, 손은 DOT 인양 성공을 분모로 사용한다. "
            "3 cm와 5 cm는 중간 지표다. 최종 성공에는 8 cm 이상에서 마지막 0.4초간 지지와 접촉 조건을 적용한다."
        ),
        "",
        "| 기준 | DOT 도달 | DOT 높이 유지 | DOT 높이 및 접촉 유지 | 손 도달 |",
        "|---|---:|---:|---:|---:|",
    ]
    placed = _count(rows, "placed")
    for cm in LEVELS:
        counts = [_rate(_count(rows, f"{metric}_{cm}"), placed) for metric in ("reach", "hold", "strict")]
        lines.append(
            f"| {cm} cm | " + " | ".join(counts) + f" | {_rate(_count(rows, f'hand_reach_{cm}'), dot)} |"
        )
    lines += [
        "",
        (
            "[시연별 판정과 진단값](comparison.csv)에서 `stage`는 처리 상태, `G_dot`과 `G_both`는 누적 판정이다. "
            "`dot_gpu`와 `hand_cpu`는 단계별 판정이며 빈칸은 판정이 없음을 뜻한다."
        ),
    ]
    return "\n".join(lines) + "\n"


def summarize(root: Path, spec: dict, dots: dict, hands: dict, *, write=False):
    """Print progress without touching files unless an explicit snapshot is requested."""
    jobs = spec["jobs"]
    keys = [(j["case"], j["fingers"]) for j in jobs]
    if len(set(keys)) != len(keys) or (dots.keys() | hands.keys()) - set(keys):
        raise ValueError("Duplicate or unexpected surface lift pair")
    for records in (dots, hands):
        for key, row in records.items():
            if (row["case"], row["fingers"]) != key:
                raise ValueError("Mismatched surface lift pair")
    rows = [_row(job, dots.get(key), hands.get(key)) for job, key in zip(jobs, keys)]
    stages = Counter(r["stage"] for r in rows)
    print("대상 | 판정/대상 | G 배치/대상 | DOT 성공/대상 | 손 성공/DOT 성공 | 두 단계 성공/대상")
    for name, group in _groups(rows):
        size = len(group)
        done = sum(r["G_both"] is not None for r in group)
        dot, both = _count(group, "G_dot"), _count(group, "G_both")
        transfer = f"{both}/{dot}" if dot else "—"
        print(
            f"{name} | {done}/{size} | {_count(group, 'placed')}/{size} | "
            f"{dot}/{size} | {transfer} | {both}/{size}"
        )
    print(
        f"오류 배치 {stages['upstream_error']} · DOT {stages['dot_error']} · 손 {stages['hand_error']} "
        f"| 대기 DOT {stages['dot_pending']} · 손 {stages['hand_pending']}"
    )
    if write:
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as tmp:
            table, report = Path(tmp) / "comparison.csv", Path(tmp) / "comparison.md"
            with table.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            report.write_text(_markdown(rows, stages), encoding="utf-8")
            for path in (table, report):
                path.replace(root / path.name)
