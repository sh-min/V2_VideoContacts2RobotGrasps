"""Paired L comparisons, with K denominators restricted to the K recordings."""

import csv
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from experiments.contact_ik.plan import key
from experiments.contact_ik.report import rate
from experiments.contact_tracking.report import METRICS

FIELDS = (*METRICS, "pair_fraction", "pair_full", "pair_none", "support_mean_n")


def _groups(rows):
    yield "전체", rows
    for n in range(2, 6):
        hand = [r for r in rows if r["fingers"] == n]
        if hand:
            yield f"{n}지", hand


def _win(row):
    return row.get("L", {}).get("success", False)


def _comparison(lines, rows, arm):
    paired = [r for r in rows if r[arm] is not None]
    if not paired:
        return
    lines.extend(
        [
            "",
            f"## {arm}와 동일 사례에서 비교",
            "",
            f"| 손 | {arm} 성공 | L 판정 | L 성공 | {arm} 성공 유지 | {arm} 성공 후 L 실패 | {arm} 실패 후 L 성공 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for label, group in _groups(paired):
        done = [r for r in group if r["status"] == "evaluated"]
        wins = [r for r in group if r[arm]["success"]]
        losses = [r for r in group if not r[arm]["success"]]
        lost = sum(r[arm]["success"] and not _win(r) for r in done)
        cells = [
            rate(len(wins), len(group)),
            f"{len(done)}/{len(group)}",
            rate(sum(map(_win, done)), len(group)),
            rate(sum(map(_win, wins)), len(wins)),
            str(lost),
            rate(sum(map(_win, losses)), len(losses)),
        ]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")


def _diagnostics(lines, rows, arms, title):
    if not rows:
        return
    lines.extend(
        [
            "",
            f"## {title} · {len(rows)}건",
            "",
            "| 조건 | 초기 접촉 누락 | 양쪽 접촉 유지 | 양쪽 접촉 없음 | 수직 지지 부족 | 순수직력 음수 | 수직력/무게 중앙값 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in arms:
        items = [r[arm] for r in rows]
        cells = [
            rate(sum(d[k] for d in items), len(items))
            for k in ("missing_pre", "pair_full", "pair_none", "weak_up")
        ]
        cells += [
            rate(sum(d["up_ratio"] < 0 for d in items), len(items)),
            f"{median(d['up_ratio'] for d in items):.2f}",
        ]
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "| 조건 | 1 mm 미만 | 3 cm 미만 | 3 cm 도달 | 5 cm 도달 | 8 cm 도달 | 최종 성공 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in arms:
        items = [r[arm] for r in rows]
        counts = [sum(d["peak_cm"] < x for d in items) for x in (0.1, 3.0)]
        counts += [sum(d[k] for d in items) for k in ("reach_3", "reach_5", "reach_8", "success")]
        lines.append(f"| {arm} | " + " | ".join(rate(c, len(items)) for c in counts) + " |")


def summary(spec, rows):
    n = len(rows)
    paired = [r for r in rows if r["status"] == "evaluated"]
    wins = sum(map(_win, paired))
    errors = sum(r["status"] == "error" for r in rows)
    old = spec["dot_total"] - spec["failed"]
    lines = [
        "# L · 인양 중 접촉 유지와 수직력 보정",
        "",
        f"전체 DOT 인양 성공 {rate(spec['dot_total'], spec['planned'])} · J 손 인양 성공 {rate(old, spec['dot_total'])}",
        "",
        f"**L 성공 {rate(wins, n)}** · 판정 {len(paired)}/{n}건 · 미처리 {n - len(paired) - errors}건 · 오류 {errors}건",
    ]
    if n == spec["dot_total"] and n == len(paired):
        lines.extend(
            ["", f"전체 두 단계 성공은 J {rate(old, spec['planned'])}, L {rate(wins, spec['planned'])}이다."]
        )
    else:
        lines.extend(
            [
                "",
                "선택한 계획 건수를 분모로 쓴다. 전체 성능은 DOT 성공 전수의 L 판정이 끝나야 계산할 수 있다.",
            ]
        )
    lines.extend(
        [
            "",
            "K 비교는 K 기록이 있는 사례로 한정한다. 기존 성공을 유지했는지와 실패를 복구했는지 따로 집계한다.",
        ]
    )
    _comparison(lines, rows, "J")
    _comparison(lines, rows, "K")
    lines += [
        "",
        "## 지표 해석",
        "",
        (
            "초기 접촉 누락은 인양 전 한 번도 0.05 N에 도달하지 않은 손끝이 있는 경우다. "
            "양쪽 접촉은 두 집게 또는 엄지와 다른 손끝 하나 이상이 각각 0.05 N 이상인 상태다. "
            "인양 개시 100~200 ms의 50개 표본 전체에서 이를 만족하면 유지, 한 번도 만족하지 않으면 없음으로 표시한다. "
            "수직 지지 부족은 같은 구간에서 물체에 전달한 평균 수직력이 무게의 절반 미만인 경우다. "
            "접촉 유지 여부는 성공 판정에 사용하지 않는다. 높이별 도달은 누적이다."
        ),
    ]
    common = [r for r in paired if r["K"] is not None]
    if len(common) != len(paired):
        _diagnostics(lines, paired, ("J", "L"), "J와 L 판정 완료")
    _diagnostics(lines, common, ("J", "K", "L"), "J와 K와 L 판정 완료")
    if paired:
        lines.extend(
            ["", "## L 인양 초기 접촉과 최종 성공", "", "| 양쪽 접촉 | L 성공/해당 사례 |", "|---|---:|"]
        )
        for label, test in [
            ("유지", lambda x: x == 1),
            ("간헐적", lambda x: 0 < x < 1),
            ("없음", lambda x: x == 0),
        ]:
            group = [r for r in paired if test(r["L"]["pair_fraction"])]
            lines.append(f"| {label} | {rate(sum(map(_win, group)), len(group))} |")
    lines += ["", "[사례별 비교 및 보정력 기록](comparison.csv)"]
    return "\n".join(lines) + "\n"


def publish(root, spec, records):
    rows = [{"status": "pending", **j, **records.get(key(j), {})} for j in spec["jobs"]]
    with TemporaryDirectory(dir=root) as tmp:
        path, md = Path(tmp) / "comparison.csv", Path(tmp) / "comparison.md"
        arms = ("J", "K", "L")
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "case",
                    "fingers",
                    "object_mass_kg",
                    "status",
                    *(f"{a}_{m}" for a in arms for m in FIELDS),
                    "seconds",
                    "work",
                    "error",
                ]
            )
            for row in rows:
                writer.writerow(
                    [
                        row["case"],
                        row["fingers"],
                        row["object_mass_kg"],
                        row["status"],
                        *((row.get(a) or {}).get(m) for a in arms for m in FIELDS),
                        row.get("seconds"),
                        row.get("work"),
                        row.get("error"),
                    ]
                )
        md.write_text(summary(spec, rows), encoding="utf-8")
        path.replace(root / path.name)
        md.replace(root / md.name)
