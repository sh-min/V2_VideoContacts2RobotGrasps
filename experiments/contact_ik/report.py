"""Paired I and J reports with fixed planned denominators."""

import csv
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from .plan import key

METRICS = (
    "success",
    "peak_cm",
    "reach_3",
    "reach_5",
    "reach_8",
    "final_hold_s",
    "fit_max_mm",
    "fit_mean_mm",
    "gap_abs_mm",
    "gap_mm",
    "penetration_mm",
    "pre_count",
    "missing_pre",
    "pre_pair",
    "weak_up",
    "up_ratio",
    "target_ratio",
    "table_ratio",
    "force_rmse_n",
    "moment_rmse_nm",
    "tip_clipped",
    "saturation_frames",
)


def rate(count, n):
    return f"{count:,}/{n:,} ({count / n:.1%})" if n else "—"


def groups(jobs):
    yield "전체", jobs
    for n in range(2, 6):
        subset = [j for j in jobs if j["fingers"] == n]
        if subset:
            yield f"{n}지", subset
    for label, test in (
        ("I 성공", lambda j: j["I_success"]),
        ("I 실패", lambda j: not j["I_success"]),
        ("G 성공 → I 실패", lambda j: j["regression"]),
    ):
        subset = [j for j in jobs if test(j)]
        if subset and len(subset) != len(jobs):
            yield label, subset


def summary(spec, records):
    jobs = spec["jobs"]
    n = len(jobs)
    paired = [r for r in records.values() if r["status"] == "evaluated"]
    errors = sum(r["status"] == "error" for r in records.values())
    blocked = sum(r["status"] == "no_clear_start" for r in records.values())
    complete = len(records) == n and not errors
    lines = [
        "# I와 J의 로봇손 인양 비교",
        "",
        (
            f"전체 {spec['planned']:,}건에서 I의 DOT 성공은 {rate(spec['dot_total'], spec['planned'])}이다. "
            f"이번에 선택한 {n:,}건 중 {len(records):,}건 처리, 오류 {errors}건, "
            f"충돌 없는 시작 자세 미확보 {blocked}건, 손 인양 판정 {len(paired):,}건이다."
        ),
        "I와 같은 DOT 측정 힘과 토크, 물체 형상, 질량, 손 제어기를 사용했다. J에서는 손목, 손가락 자세와 접근 경로를 보정했다.",
    ]
    if not complete:
        lines += ["", "**진행 중인 잠정 집계** · 미처리 및 오류 건도 계획 분모에 남는다."]
    if n == spec["dot_total"]:
        old = sum(j["I_success"] for j in jobs)
        new = sum(r["J"]["success"] for r in paired)
        lines += [
            "",
            f"**두 단계 모두 성공** · I {rate(old, spec['planned'])} → J {rate(new, spec['planned'])}",
        ]
        lines += [
            "",
            "| 손 | DOT 성공/전체 | I 두 단계 성공/전체 | J 두 단계 성공/전체 |",
            "|---|---:|---:|---:|",
        ]
        for fingers, total in spec["by_hand"].items():
            if total:
                subset = [j for j in jobs if j["fingers"] == int(fingers)]
                old = sum(j["I_success"] for j in subset)
                new = sum(r["J"]["success"] for r in paired if r["fingers"] == int(fingers))
                lines.append(
                    f"| {fingers}지 | {rate(len(subset), total)} | {rate(old, total)} | {rate(new, total)} |"
                )
    else:
        lines += ["", "선택한 부분집합의 진단 결과다. 이 수치로 전체 실험의 성공률을 추정하지 않는다."]
    lines += [
        "",
        "## DOT 성공 후 손 인양",
        "",
        (
            "유지는 I 성공 건수, 복구는 I 실패 건수를 각각 분모로 사용한다. 성공에서 실패로 바뀐 건수에는 "
            "실제로 판정된 실패만 센다. 시작 자세 미확보는 별도 열에 표시한다. 아래 세 진단 집단은 서로 겹칠 수 있다."
        ),
        "",
        "| 대상 | I 성공/대상 | J 성공/대상 | J 판정/대상 | 유지 | 복구 | 성공→실패 | 시작 자세 미확보 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, group in groups(jobs):
        done = [records[key(j)] for j in group if key(j) in records]
        valid = [r for r in done if r["status"] == "evaluated"]
        size = len(group)
        wins = [r for r in valid if r["J"]["success"]]
        old = sum(j["I_success"] for j in group)
        kept = sum(r["I_success"] for r in wins)
        lost = sum(r["I_success"] for r in valid) - kept
        missed = sum(r["status"] == "no_clear_start" for r in done)
        lines.append(
            f"| {label} | {rate(old, size)} | {rate(len(wins), size)} | {len(valid)}/{size} | "
            f"{rate(kept, old)} | {rate(len(wins) - kept, size - old)} | {lost} | {missed} |"
        )
    lines += [
        "",
        "## 같은 시연과 손에서 측정한 차이",
        "",
        (
            "아래 표는 I와 J 모두 판정된 건만 사용한다. 힘은 인양 시작 100~200 ms 동안의 평균 수직력을 물체 무게로 나눈 값이다. "
            "손끝 누락은 인양 직전까지 한 번도 0.05 N에 도달하지 못한 손끝이 하나 이상인 경우다. "
            "초기 지지 부족은 이 구간에 손의 수직력이 무게의 절반 미만인 경우다. 두 값은 진단용이다."
        ),
        "",
        "| 대상 | 조건 | 최대 IK 오차 중앙값 (mm) | 최대 절대 간격 중앙값 (mm) | 손끝 누락 | 초기 지지 부족 | 목표 수직력 중앙값 | 실제 수직력 중앙값 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, group in groups(jobs):
        valid = [records[key(j)] for j in group if records.get(key(j), {}).get("status") == "evaluated"]
        if not valid:
            continue
        for arm in ("I", "J"):
            m = [r[arm] for r in valid]
            counts = [rate(sum(d[f] for d in m), len(m)) for f in ("missing_pre", "weak_up")]
            med = [
                f"{median(d[f] for d in m):.2f}"
                for f in ("fit_max_mm", "gap_abs_mm", "target_ratio", "up_ratio")
            ]
            lines.append(f"| {label} | {arm} | " + " | ".join([*med[:2], *counts, *med[2:]]) + " |")
    lines += [
        "",
        "## 로봇손 인양 높이",
        "",
        "양쪽에서 측정한 사례의 최고 높이를 비교한다. 도달은 누적 횟수다. 최종 성공에는 8 cm 이상에서 마지막 0.4초 동안 물체 지지와 손·테이블 조건을 모두 충족해야 한다.",
        "",
        "| 조건 | 1 mm 미만 | 3 cm 미만 | 3 cm 도달 | 5 cm 도달 | 8 cm 도달 | 최종 성공 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("I", "J"):
        m = [r[arm] for r in paired]
        counts = [sum(d["peak_cm"] < h for d in m) for h in (0.1, 3.0)]
        counts += [sum(d[f] for d in m) for f in ("reach_3", "reach_5", "reach_8", "success")]
        lines.append(f"| {arm} | " + " | ".join(rate(x, len(m)) for x in counts) + " |")
    lines += ["", "[시연별 판정, 접촉과 힘 비교](comparison.csv)"]
    return "\n".join(lines) + "\n"


def publish(root, spec, records):
    with TemporaryDirectory(dir=root) as tmp:
        path, md = Path(tmp) / "comparison.csv", Path(tmp) / "comparison.md"
        with path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    "case",
                    "fingers",
                    "object_mass_kg",
                    "G_to_I_regression",
                    "status",
                    *(f"{a}_{m}" for a in ("I", "J") for m in METRICS),
                    "seconds",
                    "work",
                    "error",
                ]
            )
            for j in spec["jobs"]:
                r = records.get(key(j), {})
                old = r.get("I", {"success": j["I_success"]})
                writer.writerow(
                    [
                        *key(j),
                        j["object_mass_kg"],
                        j["regression"],
                        r.get("status", "pending"),
                        *(d.get(m) for d in (old, r.get("J", {})) for m in METRICS),
                        r.get("seconds"),
                        r.get("work"),
                        r.get("error"),
                    ]
                )
        md.write_text(summary(spec, records), encoding="utf-8")
        path.replace(root / path.name)
        md.replace(root / md.name)
