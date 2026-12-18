"""Matched recovery on archived pilot D failures, keeping unscored cases explicit."""

from collections import Counter
from math import isclose
from statistics import median

from experiments.approach_dots.cohort import key
from experiments.lift_distance.report import rate
from experiments.online_force.report import write_report

FLAGS = ("placed", "started", "reach_8", "hold_8", "strict_8")
FAILURES = ("placement", "no_start", "below_8", "lost_height", "lost_support")


def rows_for(spec, results):
    rows = []
    for arm in spec["arms"]:
        for job in spec["jobs"]:
            name = key(job)
            data = results.get((arm, name))
            row = {"arm": arm, "case": job["case"], "fingers": job["fingers"]}
            row.update({f"D_{k}": v for k, v in spec["baseline"][name].items()})
            if data is None:
                row["state"] = "error" if (arm, name) in results else "pending"
            else:
                row.update(data)
                row["state"] = "done"
                if not row["placed"] or not row["started"]:
                    row.update(dict.fromkeys(FLAGS[1:], False))
                # Retain the original placement status and path reasons for finer analysis.
                row["outcome"] = next(
                    (label for field, label in zip(FLAGS, FAILURES, strict=True) if not row[field]),
                    "success",
                )
            rows.append(row)
    return rows


def _paired(done):
    pairs = [(e, done["F"][k]) for k, e in done["E"].items() if k in done["F"]]
    wins = Counter((e["strict_8"], f["strict_8"]) for e, f in pairs)
    lines = [
        "## 같은 시연·손에서 두 조건 모두 완료한 사례",
        "",
        (
            f"엄격 8 cm 기준으로 {len(pairs)}건 중 E만 성공 {wins[True, False]}건, "
            f"F만 성공 {wins[False, True]}건, 둘 다 성공 {wins[True, True]}건, 둘 다 실패 {wins[False, False]}건이다."
        ),
    ]
    metrics = ("nominal_selected", "worst_selected")
    scored = [
        pair
        for pair in pairs
        if all(r["placed"] and all(r.get(k) is not None for k in metrics) for r in pair)
    ]
    if scored:
        values = [median(pair[i][k] for pair in scored) for i in range(2) for k in metrics]
        lines.append(
            f"두 조건의 배치와 예측값이 모두 있는 {len(scored)}건에서 최종 후보의 예측 오차 중앙값은 "
            f"기본 위치에서 E {values[0]:.4f}, F {values[2]:.4f}이고, "
            f"각 후보에 가장 불리한 위치에서 E {values[1]:.4f}, F {values[3]:.4f}이다."
        )
    return lines


def _retention(done, stage):
    pool = [r for r in done if r.get("best_pool") is not None]
    kept = sum(r.get(stage) is not None and isclose(r[stage], r["best_pool"], abs_tol=1e-10) for r in pool)
    return rate(kept, len(pool))


def summarize(spec, rows):
    group = "상승을 시작한 뒤 8 cm에 도달하지 못한" if spec["cohort"] == "under8" else "엄격 8 cm에 실패한"
    lines = [
        "# D 실패 사례의 DOT 인양 재평가",
        "",
        f"기존 D에서 {group} 사례 중 조건별 {len(spec['jobs'])}건을 골랐다. 이 표의 성공률은 D 실패 사례의 복구율이다.",
        "D는 동일한 시연·손의 이전 기록이다. 배치 실패는 완료에 포함하며 미완료와 오류는 성공률 분모에서 제외한다.",
        "후보 선별 시 E는 모델의 기본 질량중심에서 구한 힘·토크 오차를 쓴다. F는 여러 위치를 가정해 계산한 오차 중 가장 큰 값을 쓴다.",
        "Q15 인양은 두 조건 모두 모델의 기본 질량중심을 쓴다. 실물의 질량중심은 측정하지 않았다.",
        "",
        "| 조건 | 손 | 완료/대상 | 오류 | 배치 | 상승 개시 | D 8 cm 도달 | 8 cm 도달 | 8 cm 유지 | D 엄격 8 cm 성공 | 엄격 8 cm 성공 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    failures = [
        "## 실패 단계와 후보 선별",
        "",
        "실패는 처음 막힌 단계에 한 번만 센다. 최소 오차 유지율은 최초 후보가 있는 사례 중 최소 예측 오차가 해당 단계까지 남은 비율이다.",
        "",
        "| 조건 | 배치 실패 | 상승 미개시 | 8 cm 미도달 | 높이 유지 실패 | 접촉·지지 실패 | 24개 선별 후 최소 오차 유지 | 3개 선별 후 최소 오차 유지 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    done = {}
    for arm in spec["arms"]:
        cohort = [r for r in rows if r["arm"] == arm]
        done[arm] = {key(r): r for r in cohort if r["state"] == "done"}
        for n in [None, *sorted({r["fingers"] for r in cohort})]:
            selected = [r for r in cohort if n is None or r["fingers"] == n]
            completed = [r for r in selected if r["state"] == "done"]
            errors = sum(r["state"] == "error" for r in selected)
            fields = ("placed", "started", "D_reach_8", "reach_8", "hold_8", "D_strict_8", "strict_8")
            rates = [rate(sum(r[k] for r in completed), len(completed)) for k in fields]
            lines.append(
                f"| {arm} | {n or '전체'} | {len(completed)}/{len(selected)} | {errors} | "
                + " | ".join(rates)
                + " |"
            )
        group_rows = done[arm].values()
        counts = Counter(r["outcome"] for r in group_rows)
        values = [f"{counts[k]}/{len(group_rows)}" if group_rows else "—" for k in FAILURES]
        values.extend(_retention(group_rows, k) for k in ("best_24", "best_3"))
        failures.append(f"| {arm} | " + " | ".join(values) + " |")
    lines.extend(["", *failures])
    if {"E", "F"} <= done.keys():
        lines.extend(["", *_paired(done)])
    return lines


def report(root, spec, results, *, save):
    rows = rows_for(spec, results)
    lines = summarize(spec, rows)
    if save:
        write_report(root, rows, lines)
    return "\n".join(lines)
