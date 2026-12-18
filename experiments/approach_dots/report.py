"""Keep the complete roster, including rejected and unfinished cases."""

from collections import Counter
from statistics import median

from experiments.lift_distance.report import rate
from experiments.online_force.report import write_report

from .cohort import key


def rows_for(spec, results):
    rows = []
    for arm in spec["arms"]:
        for job in spec["jobs"]:
            name = key(job)
            row = dict(arm=arm, case=job["case"], fingers=job["fingers"], **spec["baseline"][name])
            data = results.get((arm, name))
            if data is None:
                row.update(state="error" if (arm, name) in results else "pending")
            else:
                row.update(state="done", **data)
                if not data["placed"]:
                    row.update(started=False, strict_3=False, strict_5=False, strict_8=False, top8_air=False)
            rows.append(row)
    return rows


def _paired(rows, old):
    pairs = [(bool(old[key(r)]), r["strict_8"]) for r in rows if key(r) in old]
    return f"{sum(not a and b for a, b in pairs)} / {sum(a and not b for a, b in pairs)} ({len(pairs)})"


def _med(rows, field):
    vals = [r[field] for r in rows if r.get(field) is not None]
    return f"{median(vals):.3f}" if vals else "—"


def summarize(spec, rows):
    n = len(spec["jobs"])
    lines = [
        "# 손 접근 경로를 검증한 DOT과 Q15 인양",
        "",
        (
            f"조건별 {n}건을 원본 {spec['total_available']}건에서 선택했다. "
            "진행 중에는 완료된 사례만 성공률 분모에 넣는다. 배치 실패도 완료 건수에 포함한다."
        ),
        "기존 Q15는 같은 사례에서의 기록이다. 기존 손 검증에는 안착 후 닫힌 자세 검사만 포함된다.",
        "",
        "| 조건 | 손 | 완료/대상 | 오류 | 기존 Q15 8cm | 기존 손 검증+8cm | 닫힌 자세 | 경로 통과·배치 | 상승 개시 | 엄격 3cm | 엄격 5cm | 엄격 8cm | 상단 8cm·공중 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    a = {key(r): r["strict_8"] for r in rows if r["arm"] == "A" and r["state"] == "done"}
    pairs = [
        "",
        "## 엄격 8cm 성공 변화",
        "",
        "비교 열은 신규 성공 / 기존 성공 손실 (짝지은 완료 건수) 순이다.",
        "",
        "| 조건 | 기존 Q15 대비 | A 대비 | 기존 8cm 미도달 중 성공 | 기존 성공 유지 |",
        "|---|---:|---:|---:|---:|",
    ]
    diagnostics = [
        "",
        "## 진단 중앙값",
        "",
        "| 조건 | 유효 조합 수 | 상향력/무게 | 기울임 모멘트/무게 (mm) | 무게중심 거리 (mm) | 영상 비용 | 탐색 (초) | 인양 (초) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    failures = ["", "## 실패 단계", ""]
    for arm in spec["arms"]:
        selected = [r for r in rows if r["arm"] == arm]
        for hand in [*sorted({r["fingers"] for r in selected}), None]:
            cohort = [r for r in selected if not hand or hand == r["fingers"]]
            done = [r for r in cohort if r["state"] == "done"]
            counts = [
                rate(sum(r[k] for r in done), len(done))
                for k in (
                    "archived_strict_8",
                    "archived_hand_strict_8",
                    "has_pose",
                    "placed",
                    "started",
                    "strict_3",
                    "strict_5",
                    "strict_8",
                    "top8_air",
                )
            ]
            errors = sum(r["state"] == "error" for r in cohort)
            lines.append(
                f"| {arm} | {hand or '전체'} | {len(done)}/{len(cohort)} | {errors} | "
                + " | ".join(counts)
                + " |"
            )
        old = {key(r): r["archived_strict_8"] for r in done}
        changes = [_paired(done, old), _paired(done, a) if arm != "A" and a else "—"]
        for field in ("archived_below_8", "archived_strict_8"):
            group = [r for r in done if r[field]]
            changes.append(rate(sum(r["strict_8"] for r in group), len(group)))
        pairs.append(f"| {arm} | " + " | ".join(changes) + " |")
        values = [
            _med(done, k)
            for k in ("valid_sets", "up_ratio", "torque_mm", "offset_mm", "video_cost", "select_s", "lift_s")
        ]
        diagnostics.append(f"| {arm} | " + " | ".join(values) + " |")
        causes = Counter()
        for r in done:
            if not r["placed"]:
                causes[r["status"]] += 1
            elif not r["started"]:
                causes["no_start"] += 1
            elif not r["strict_8"]:
                causes["hold_or_contact" if r["reach_8"] else "below_8"] += 1
        failures.append(
            f"- {arm}  " + (", ".join(f"{k} {v}/{len(done)}" for k, v in causes.most_common()) or "—")
        )
    return lines + pairs + diagnostics + failures


def report(root, spec, results, *, save):
    rows = rows_for(spec, results)
    lines = summarize(spec, rows)
    if save:
        write_report(root, rows, lines)
    return "\n".join(lines)
