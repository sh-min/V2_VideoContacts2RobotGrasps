"""Report the M replay on the same J failures as the archived K and L runs."""

import csv
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from experiments.contact_ik.plan import key
from experiments.contact_ik.report import rate
from experiments.lift_support.report import FIELDS as L_FIELDS
from experiments.lift_support.report import _groups

ARMS = ("J", "K", "L", "M")
CENTER = ("center_end_cm", "center_error_cm", "center_rmse_cm")
PIVOT = ("pivot_end_cm", "pivot_peak_cm")
FIELDS = (*L_FIELDS, *CENTER, *PIVOT, "pivot_speed_m_s", "wrist_min_cm")


def _rows(spec, records):
    """Keep all planned denominators, with no M verdict for errors or pending trials."""
    for job in spec["jobs"]:
        if job["J"]["success"]:
            raise ValueError(f"Expected J failure for {key(job)}")
        trial = records.get(key(job), {})
        status = trial.get("status", "pending")
        yield {
            **job,
            "status": status,
            "M": trial["M"] if status == "evaluated" else None,
            **{k: trial.get(k) for k in ("seconds", "work", "error")},
        }


def _comparison(lines, rows):
    lines += [
        "",
        "## 손가락 수별 인양 성공",
        "",
        "| 손 | M 판정 | K 성공 | L 성공 | M 성공 | L 성공 유지 | L 성공 후 M 실패 | L 실패 후 M 성공 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, group in _groups(rows):
        n = len(group)
        done = [r for r in group if r["M"] is not None]
        old = sum(r["L"]["success"] for r in group)
        kept = sum(r["L"]["success"] and r["M"]["success"] for r in done)
        lost = sum(r["L"]["success"] and not r["M"]["success"] for r in done)
        wins = sum(r["M"]["success"] for r in done)
        cells = [
            f"{len(done)}/{n}",
            rate(sum(r["K"]["success"] for r in group), n),
            rate(old, n),
            rate(wins, n),
            rate(kept, old),
            str(lost),
            rate(wins - kept, n - old),
        ]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## K와 L의 판정에 따른 M 결과",
        "",
        "| 기존 판정 | M 판정 | M 성공 | M 실패 | DOT 중심 최종 상승량 L → M (cm) |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, l in ((True, False), (False, True), (True, True), (False, False)):
        group = [r for r in rows if r["K"]["success"] == k and r["L"]["success"] == l]
        if not group:
            continue
        done = [r for r in group if r["M"] is not None]
        wins = sum(r["M"]["success"] for r in done)
        label = f"K {'성공' if k else '실패'} → L {'성공' if l else '실패'}"
        centers = (
            " → ".join(f"{median(r[a]['center_end_cm'] for r in done):.2f}" for a in ("L", "M"))
            if done
            else "—"
        )
        lines.append(
            f"| {label} | {len(done)}/{len(group)} | {rate(wins, len(group))} | {len(done) - wins} | {centers} |"
        )


def _diagnostics(lines, done):
    """Every arm uses exactly the trials for which M has a physical verdict."""
    n = len(done)
    if not n:
        return
    lines += [
        "",
        f"## 동일 사례의 높이와 접촉 · 판정 완료 {n}건",
        "",
        "| 조건 | 1 mm 미만 | 3 cm 도달 | 5 cm 도달 | 8 cm 도달 | 마지막 0.4초 유지 | 최종 성공 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        group = [r[arm] for r in done]
        counts = [sum(d["peak_cm"] < 0.1 for d in group)]
        counts += [sum(d[k] for d in group) for k in ("reach_3", "reach_5", "reach_8")]
        counts += [sum(d["final_hold_s"] + 1e-9 >= 0.4 for d in group), sum(d["success"] for d in group)]
        lines.append(f"| {arm} | " + " | ".join(rate(c, n) for c in counts) + " |")
    lines += [
        "",
        "높이별 도달은 물체 최하점 기준으로 누적 집계한다. 마지막 0.4초간 8 cm 이상에서 지지 조건을 유지하고 초기 테이블 지지 기준도 충족해야 성공이다.",
        "",
        "| 조건 | 초기 접촉 누락 | 양쪽 접촉 유지 | 수직 지지 부족 | 수직력/무게 중앙값 |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        group = [r[arm] for r in done]
        cells = [rate(sum(d[k] for d in group), n) for k in ("missing_pre", "pair_full", "weak_up")]
        cells.append(f"{median(d['up_ratio'] for d in group):.2f}")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "양쪽 접촉 유지는 인양 시작 후 100~200 ms 동안 두 집게 또는 엄지와 다른 한 손끝 이상이 각각 0.05 N 이상인 경우다. 같은 구간에서 평균 수직력이 무게의 절반 미만이면 수직 지지 부족으로 집계한다.",
        "",
        "## DOT 중심 추적과 손목 높이 보정",
        "",
        "| 조건 | 중심 최종 상승량 | 최종 오차 | 궤적 RMSE | 손목 최종 보정량 | 손목 최대 절대 보정량 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ("L", "M"):
        cells = [f"{median(r[arm][k] for r in done):.2f}" for k in CENTER]
        cells += [f"{median(r[arm][k] for r in done):.2f}" for k in PIVOT] if arm == "M" else ["—", "—"]
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "DOT 중심과 손목 높이는 판정 완료 사례별 측정값의 중앙값이며 단위는 cm다. 최종 오차는 실제 상승량에서 목표 상승량을 뺀 값이다. 궤적 RMSE는 인양과 유지 구간을 포함한다. 손목 보정량이 양수이면 위쪽 보정이다.",
    ]
    heights = [r["M"]["wrist_min_cm"] for r in done if r["M"].get("wrist_min_cm") is not None]
    speeds = [r["M"]["pivot_speed_m_s"] for r in done if r["M"].get("pivot_speed_m_s") is not None]
    if heights:
        dips = rate(sum(h < -0.5 for h in heights), len(heights))
        lines += [
            "",
            (
                f"M에서 보정 후 손목 목표 높이가 인양 시작점보다 0.5 cm 넘게 낮아진 사례는 {dips}이다. "
                f"시작점 기준 최저 목표 높이는 전체 기록에서 {min(heights):.2f} cm였다."
            ),
        ]
    if speeds:
        lines += [
            "",
            f"손목 높이 보정 명령의 사례별 최대 속도는 중앙값 {median(speeds):.3f} m/s, 최댓값 {max(speeds):.3f} m/s였다.",
        ]


def summary(spec, rows):
    n = len(rows)
    done = [r for r in rows if r["M"] is not None]
    errors = sum(r["status"] == "error" for r in rows)
    old = spec["dot_total"] - spec["failed"]
    wins = sum(r["M"]["success"] for r in done)
    lines = [
        "# M · 손목 회전에 따른 DOT 중심 높이 보정",
        "",
        f"DOT 인양 성공 {rate(spec['dot_total'], spec['planned'])} · J 손 인양 성공 {rate(old, spec['dot_total'])} · J 두 단계 성공 {rate(old, spec['planned'])}",
        "",
        f"**M 복구 {rate(wins, n)}** · 판정 {len(done)}/{n}건 · 미처리 {n - len(done) - errors}건 · 오류 {errors}건",
        "",
        f"J의 손 인양 실패 {spec['failed']}건 중 {n}건을 선택했다. J 성공 사례를 재평가하지 않아 M의 전체 성공률은 계산할 수 없다.",
    ]
    if len(done) != n:
        lines += [
            "",
            "잠정 집계에서 성공률 분모는 각 집단의 계획 건수다. 미처리와 오류는 실패 건수에서 제외한다.",
        ]
    _comparison(lines, rows)
    _diagnostics(lines, done)
    lines += ["", "[사례별 비교와 보정 기록](comparison.csv)"]
    return "\n".join(lines) + "\n"


def publish(root, spec, records):
    rows = list(_rows(spec, records))
    with TemporaryDirectory(dir=root) as tmp:
        path, md = Path(tmp) / "comparison.csv", Path(tmp) / "comparison.md"
        base, extra = ("case", "fingers", "object_mass_kg", "status"), ("seconds", "work", "error")
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow([*base, *(f"{a}_{k}" for a in ARMS for k in FIELDS), *extra])
            for row in rows:
                writer.writerow(
                    [
                        *(row[k] for k in base),
                        *((row[a] or {}).get(k) for a in ARMS for k in FIELDS),
                        *(row[k] for k in extra),
                    ]
                )
        md.write_text(summary(spec, rows), encoding="utf-8")
        path.replace(root / path.name)
        md.replace(root / md.name)
