"""Paired replay outcomes and early DOT force diagnostics on one failure cohort."""

from statistics import median

from experiments.approach_dots.cohort import key
from experiments.lift_distance.report import rate
from experiments.online_force.report import write_report

from . import PLANS, Q15


def make_rows(spec, results):
    rows = []
    for job in spec["jobs"]:
        name = key(job)
        data = results.get(name)
        state = "done" if data is not None else ("error" if name in results else "pending")
        for tag in PLANS:
            row = {
                "case": job["case"],
                "fingers": job["fingers"],
                "condition": tag,
                "state": state,
                "archived_peak_cm": job["archived_peak_cm"],
                "archived_up_ratio": job["archived_up_ratio"],
            }
            if data is not None:
                row.update(data[tag])
                row["peak_change_cm"] = row["peak_cm"] - job["archived_peak_cm"] if row["started"] else None
                row["gain_8"] = row["strict_8"] and not data["base"]["strict_8"]
                row["loss_8"] = not row["strict_8"] and data["base"]["strict_8"]
            rows.append(row)
    return rows


def _med(rows, field):
    values = [r[field] for r in rows if r[field] is not None]
    return f"{median(values):.3f}" if values else "—"


def report(root, spec, results, *, save):
    rows = make_rows(spec, results)
    jobs = spec["jobs"]
    done = [r for r in rows if r["state"] == "done"]
    base = [r for r in done if r["condition"] == "base"]
    errors = sum(v is None for v in results.values())
    lines = [
        "# E의 8 cm 미도달 사례에서 접촉력 계획 비교",
        "",
        f"네 조건을 모두 완료한 사례는 {len(base)}/{len(jobs)}건이며 오류는 {errors}건이다.",
        "성공률은 완료된 실패 표본에서의 복구율이다. 상승 미개시도 분모에 포함한다.",
        f"기존 E에서는 전부 8 cm 미도달이었다. 이번 base에서 다시 8 cm에 도달한 사례는 {sum(r['reach_8'] for r in base)}건이다.",
        "신규 성공과 손실은 같은 사례를 재실행한 base의 엄격 8 cm 판정과 비교했다.",
        "",
        "| 조건 | 손 | 완료/대상 | 개시 | 엄격 3 cm | 엄격 5 cm | 8 cm 도달 | 8 cm 유지 | 엄격 8 cm | 신규 / 손실 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    forces = [
        "",
        "## 힘과 출력 한도",
        "",
        "계획과 실측 열은 상향력/무게의 중앙값이다. 실측과 모터 한도는 상승 개시 후 100~200 ms에 측정했다.",
        "실측은 테이블 반력을 제외한 모든 DOT의 수직 접촉력을 합산했다. 모터 한도는 이 구간에 한 번이라도 5 N에 도달한 사례다.",
        "",
        "| 조건 | 계획 상한 (N) | 계획 마찰계수 | 계획 | 실측 | 계획 ≥ 무게 | 실측 ≥ 무게 | 법선력 상한 도달 | 계획 합성력 > 5 N | 모터 한도 도달 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, settings in PLANS.items():
        arm = [r for r in done if r["condition"] == tag]
        for n in [None, *sorted({j["fingers"] for j in jobs})]:
            group = [r for r in arm if n is None or r["fingers"] == n]
            count = sum(n is None or j["fingers"] == n for j in jobs)
            metrics = [
                rate(sum(r[f] for r in group), len(group))
                for f in ("started", "strict_3", "strict_5", "reach_8", "hold_8", "strict_8")
            ]
            changes = f"{sum(r['gain_8'] for r in group)} / {sum(r['loss_8'] for r in group)}"
            lines.append(
                f"| {tag} | {n or '전체'} | {len(group)}/{count} | " + " | ".join(metrics) + f" | {changes} |"
            )
        started = [r for r in arm if r["started"]]
        metrics = [
            _med(arm, "planned_up_ratio"),
            _med(started, "actual_up_ratio"),
            rate(sum(r["planned_up_ratio"] >= 1 for r in arm), len(arm)),
            rate(sum(r["actual_up_ratio"] >= 1 for r in started), len(started)),
            rate(sum(r["cap_contacts"] > 0 for r in arm), len(arm)),
            rate(sum(r["max_planned_resultant_n"] > Q15.force_limit_n + 1e-7 for r in arm), len(arm)),
            rate(sum(r["motor_saturated"] for r in started), len(started)),
        ]
        forces.append(
            f"| {tag} | {settings.max_normal_n} | {settings.friction} | " + " | ".join(metrics) + " |"
        )
    lines += forces
    if save:
        write_report(root, rows, lines)
    return "\n".join(lines)
