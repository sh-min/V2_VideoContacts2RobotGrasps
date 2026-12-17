"""Condition N compares actual hand forces on paired trials, including M losses."""

import csv
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from experiments.contact_ik.plan import key
from experiments.contact_ik.report import rate
from experiments.dot_pivot.report import FIELDS as PREVIOUS
from experiments.lift_support.report import _groups

FIELDS = (
    *PREVIOUS,
    "unloaded_target_share",
    "no_pad_fraction",
    "pad_up_ratio",
    "negative_up",
    "planned_up_ratio",
    "planned_force_error_n",
    "planned_moment_error_nm",
    "realized_force_error_n",
    "realized_moment_error_nm",
    "base_limited_frames",
    "max_solver_iterations",
)


def _groups_with_common(rows):
    yield from _groups(rows)
    yield "J·K·L·M 공통 1 mm 미만", [r for r in rows if r["common"]]
    yield "M 성공", [r for r in rows if r["M"]["success"]]


def _median(rows, arm, field):
    values = [r[arm][field] for r in rows if r[arm].get(field) is not None]
    return f"{median(values):.3f}" if values else "—"


def summary(spec, rows):
    n = len(rows)
    done = [r for r in rows if r["status"] == "evaluated"]
    errors = sum(r["status"] == "error" for r in rows)
    wins = sum(r["N"]["success"] for r in done)
    lines = [
        "# N · 실제 접촉에 따른 DOT 힘 재분배",
        "",
        f"DOT 인양 성공 {rate(spec['dot_total'], spec['planned'])} · J 손 인양 성공 {rate(spec['dot_total'] - spec['failed'], spec['dot_total'])}",
        "",
        f"**N 성공 {rate(wins, n)}** · 판정 {len(done)}/{n}건 · 미처리 {n - len(done) - errors}건 · 오류 {errors}건",
        "",
        "J의 손 인양 실패 사례만 평가했다. 미처리와 오류도 계획 분모에 남겨 둔다. 전체 N 성공률은 이 실험으로 계산할 수 없다.",
        "",
        "## 인양 결과",
        "",
        "| 집단 | N 판정 | M 성공 | N 성공 | M 성공 유지 | M 성공 후 실패 | M 실패 후 성공 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, group in _groups_with_common(rows):
        if not group:
            continue
        matched = [r for r in group if r["status"] == "evaluated"]
        old = sum(r["M"]["success"] for r in group)
        kept = sum(r["M"]["success"] and r["N"]["success"] for r in matched)
        lost = sum(r["M"]["success"] and not r["N"]["success"] for r in matched)
        new = sum(r["N"]["success"] for r in matched)
        count = len(group)
        lines.append(
            f"| {name} | {len(matched)}/{count} | {rate(old, count)} | {rate(new, count)} | "
            f"{rate(kept, old)} | {lost} | {rate(new - kept, count - old)} |"
        )
    if not done:
        return "\n".join(lines) + "\n"
    lines += [
        "",
        "## 인양 시작 100~200 ms의 힘 전달",
        "",
        "각 사례의 구간 평균을 물체 무게로 나눈 뒤 집단 중앙값을 표시한다. 배분은 실제 접촉한 패드에 요청한 힘이고, 손끝과 손 전체는 물체에 전달한 실측 힘이다. 음수는 아래 방향이다.",
        "",
        "| 집단 | 조건 | 목표 수직력 | 배분 수직력 | 손끝 수직력 | 손 전체 수직력 | 테이블 지지력 | 양쪽 접촉 유지 | 수직 지지 부족 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, group in _groups_with_common(done):
        if not group:
            continue
        for arm in ("M", "N"):
            cells = [
                _median(group, arm, k)
                for k in ("target_ratio", "planned_up_ratio", "pad_up_ratio", "up_ratio", "table_ratio")
            ]
            cells.extend(rate(sum(r[arm][k] for r in group), len(group)) for k in ("pair_full", "weak_up"))
            lines.append(f"| {name} | {arm} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "양쪽 접촉은 두 집게 또는 엄지와 다른 손끝 하나 이상이 구간 내내 각각 0.05 N 이상인 경우다. 수직 지지 부족은 손 전체의 평균 수직력이 물체 무게의 절반 미만인 경우다.",
        "",
        "## N에서 남은 힘과 모멘트 오차",
        "",
        "같은 구간에서 목표와의 벡터 차이 크기를 시간 평균하고, 집단 중앙값을 계산했다. 배분 오차에는 마찰과 출력 제한이 반영된다. 실측 오차에는 손끝 외의 손 부위가 물체에 가한 힘도 포함된다.",
        "",
        "| 집단 | 접촉 패드가 없는 시간 비율 | 배분 합력 오차 (N) | 실측 합력 오차 (N) | 배분 토크 오차 (N·m) | 실측 토크 오차 (N·m) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, group in _groups_with_common(done):
        if group:
            fields = (
                "no_pad_fraction",
                "planned_force_error_n",
                "realized_force_error_n",
                "planned_moment_error_nm",
                "realized_moment_error_nm",
            )
            lines.append(f"| {name} | " + " | ".join(_median(group, "N", k) for k in fields) + " |")
    lines += [
        "",
        "## 같은 사례의 물체 최하점 상승량",
        "",
        "| 조건 | 1 mm 미만 | 3 cm 도달 | 5 cm 도달 | 8 cm 도달 | 마지막 0.4초 유지 | 최종 성공 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in "JKLMN":
        values = [r[arm] for r in done]
        counts = [sum(d["peak_cm"] < 0.1 for d in values)]
        counts.extend(sum(d[k] for d in values) for k in ("reach_3", "reach_5", "reach_8"))
        counts.extend(
            (sum(d["final_hold_s"] + 1e-9 >= 0.4 for d in values), sum(d["success"] for d in values))
        )
        lines.append(f"| {arm} | " + " | ".join(rate(c, len(values)) for c in counts) + " |")
    lines += ["", "[사례별 비교표](comparison.csv)"]
    return "\n".join(lines) + "\n"


def publish(root, spec, records):
    rows = [{"status": "pending", **job, **records.get(key(job), {})} for job in spec["jobs"]]
    with TemporaryDirectory(dir=root) as tmp:
        path, md = Path(tmp) / "comparison.csv", Path(tmp) / "comparison.md"
        base = ("case", "fingers", "object_mass_kg", "common", "status")
        extra = ("seconds", "work", "error")
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([*base, *(f"{a}_{k}" for a in "JKLMN" for k in FIELDS), *extra])
            for row in rows:
                writer.writerow(
                    [
                        *(row[k] for k in base),
                        *(row.get(a, {}).get(k) for a in "JKLMN" for k in FIELDS),
                        *(row.get(k) for k in extra),
                    ]
                )
        md.write_text(summary(spec, rows), encoding="utf-8")
        path.replace(root / path.name)
        md.replace(root / md.name)
