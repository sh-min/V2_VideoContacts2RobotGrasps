"""Paired sensitivity to physical DOT-object friction with a frozen controller."""

from video_grasps.gpu_lift.force_qp import ForceSettings
from video_grasps.stage05_lift.normal_lift import Settings

from .design import XY_STUDY
from .report import write_report

REFERENCE = Settings().sliding_friction
PLANNING_MU = ForceSettings().friction
LEVELS = (0.4, 0.6, REFERENCE, 1.0, 1.2, 1.4, 1.6)


def expand(jobs):
    # Finish the reference first so even partial progress has a paired control.
    order = [REFERENCE, *(mu for mu in LEVELS if mu != REFERENCE)]
    return [dict(j, mu=mu) for mu in order for j in jobs]


def summarize(root, jobs, results, *, write=False):
    levels = sorted({j["mu"] for j in jobs})
    cases = list(dict.fromkeys((j["case"], j["fingers"]) for j in jobs))
    n = len(cases)
    tags = [a.tag for a in XY_STUDY]
    rows = []
    groups = {}
    for mu in levels:
        groups[mu] = {}
        for name, fingers in cases:
            result = results.get((name, fingers, mu), {"status": "pending"})
            rows.append(dict(mu=mu, case=name, fingers=fingers, **result))
            if result["status"] == "ok":
                groups[mu][name, fingers] = result

    total = sum(map(len, groups.values()))
    errors = sum(r["status"] == "error" for r in rows)
    print(
        f"Friction | completed {total}/{len(rows)} | errors {errors} | pending {len(rows) - total - errors}"
    )
    lines = [
        "# DOT와 물체 사이의 마찰계수에 따른 인양 결과",
        "",
        f"기존 전체 DOT 성공은 415/1,336건이다. 이번에는 이 중 8 cm 이상 도달한 뒤 낙하한 실패 사례 {n}건만 반복 평가했다.",
        f"마찰 단계별 사례 {len(rows)}건 중 완료 {total}건, 오류 {errors}건, 대기 {len(rows) - total - errors}건이다.",
        f"물체와 DOT 사이의 미끄럼 마찰만 변경했다. QP의 계획 마찰계수는 {PLANNING_MU}로 고정했다.",
        "각 단계에서 동일한 초기 배치와 명령으로 압착부터 다시 수행했다. 같은 단계의 여섯 조건은 압착 종료 상태를 공유한다.",
        "",
        "## 마지막 0.4초 동안 8 cm 이상 유지하고 지정점 접촉 등 기존 G 기준을 충족한 횟수",
        "",
        " · ".join(a.label for a in XY_STUDY),
        "",
        "| μ | 완료 | " + " | ".join(tags) + " |",
        "|---:|---:|" + "---:|" * len(tags),
    ]
    for mu, group in groups.items():
        wins = [sum(r[t + "_strict_8"] for r in group.values()) for t in tags]
        cells = [f"{x}/{n}" if group else "—" for x in wins]
        lines.append(f"| {mu:.1f} | {len(group)}/{n} | " + " | ".join(cells) + " |")
        if not write or total + errors == len(rows):
            counts = " | ".join(f"{t} {x}" for t, x in zip(tags, cells))
            print(f"mu={mu:.1f} | done {len(group)}/{n} | {counts}")
    if not write:
        return
    lines.extend(
        [
            "",
            "분모는 단계별 계획 건수다. 완료 건수가 부족하면 중간 집계이며, 오류와 대기는 성공·실패 전환에서 제외한다.",
            "",
            f"## 기준 μ={REFERENCE:.1f}와 같은 사례 비교",
            "",
            "신규 성공과 신규 실패는 같은 제어 조건에서 두 단계 모두 완료한 사례로 계산한다. 최대 수평 이동은 성공 사례 중 가장 큰 값이다.",
            "",
            "| 조건 | μ | 상승 개시 | 3 cm | 5 cm | 8 cm | 공식 성공 | 비교 가능 | 신규 성공 | 신규 실패 | 성공 시 최대 수평 이동 (cm) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    ref = groups[REFERENCE]
    for tag in tags:
        success = tag + "_strict_8"
        for mu, group in groups.items():
            matched = [(ref[k][success], group[k][success]) for k in ref.keys() & group.keys()]
            started = sum(r[tag + "_started"] for r in group.values())
            reached = [sum(r.get(tag + "_peak_cm", 0) >= cm for r in group.values()) for cm in (3, 5, 8)]
            drift = [r[tag + "_max_xy_mm"] / 10 for r in group.values() if r[success]]
            distance = f"{max(drift):.2f}" if drift else "—"
            rates = " | ".join(f"{x}/{n}" if group else "—" for x in [started, *reached, len(drift)])
            changes = (
                f"{matched.count((False, True))} | {matched.count((True, False))}" if matched else "— | —"
            )
            lines.append(f"| {tag} | {mu:.1f} | {rates} | {len(matched)}/{n} | {changes} | {distance} |")
    lines.extend(
        [
            "",
            "## 사례별로 공식 성공한 마찰계수",
            "",
            "각 칸은 완료된 단계 중 성공한 μ를 모두 표시한다. 단계가 높아져도 성공이 유지된다고 가정하지 않는다.",
            "",
            "| 사례 | 손 | 완료 | " + " | ".join(tags) + " |",
            "|---|---:|---:|" + "---|" * len(tags),
        ]
    )
    for k in cases:
        finished = [mu for mu, group in groups.items() if k in group]
        cells = [
            ", ".join(f"{mu:.1f}" for mu in finished if groups[mu][k][tag + "_strict_8"]) or "—"
            for tag in tags
        ]
        lines.append(f"| {k[0]} | {k[1]} | {len(finished)}/{len(levels)} | " + " | ".join(cells) + " |")
    write_report(root, rows, lines)
