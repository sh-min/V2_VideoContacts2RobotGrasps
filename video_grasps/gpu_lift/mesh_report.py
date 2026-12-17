"""Keep every G demonstration/hand in the denominator of the integrated study."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from .heights import LEVELS


def rate(n, total):
    return f"{n}/{total} ({n / total:.1%})" if total else "—"


def is_small(row):
    return row.get("height_status") == "below_3" and row["peak_cm"] < 0.1


def groups(base):
    yield "전체", list(base)
    for n in sorted({k[1] for k in base}):
        yield f"{n}지", [k for k in base if k[1] == n]
    for name, condition in (
        ("G 1 mm 미만", lambda r: bool(r.get("under1_group"))),
        ("G 접촉 방향", lambda r: r.get("under1_group") == "direction"),
    ):
        keys = [k for k in base if condition(base[k])]
        if keys:
            yield name, keys


def summary(base, sites, results):
    total = len(base)
    errors = sum(bool(r.get("dot_error") or r.get("hand_error")) for r in results.values())
    lines = [
        "# G와 정밀 CoACD 통합 조건 I",
        "",
        (
            f"I의 전체 {total:,}건 중 {len(results):,}건을 처리했다. 오류는 {errors}건이다. "
            "각 집단의 전체 계획 건수를 분모로 사용한다. 진행 중인 행에는 미처리 건도 포함한다."
        ),
        (
            "G는 단일 Hull에서 얻은 기존 결과다. I는 원본 메시 투영과 법선, 정밀 CoACD, KP와 Position을 사용한다. "
            "두 조건 모두 물체별 질량, QP와 압착력 기준 1 N, 목표 인양 속도 기준 감쇠를 사용한다."
        ),
        "로봇손 성공에는 DOT 실패 후 진단 실행이 포함된다. 두 단계 성공은 같은 시연과 손에서 모두 성공한 경우다.",
        (
            "G의 접촉 방향 집단은 G에서 인양 개시 후 1 mm 미만인 집단의 일부다. "
            "높이 구간은 인양을 개시한 뒤 높이를 측정한 건만 집계한다."
        ),
        "",
        "| 대상 | 조건 | 처리/전체 | 인양 개시 | 1 mm 미만 | 1 mm 이상 | DOT 성공 | 손 성공 | 두 단계 성공 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, keys in groups(base):
        for tag, records in (("G", base), ("I", results)):
            rows = [records[k] for k in keys if k in records]
            n = len(keys)
            launched, dot, hand = (
                sum(r.get(m) is True for r in rows) for m in ("lift_started", "dot_gpu", "hand_cpu")
            )
            both = sum(r.get("dot_gpu") is True and r.get("hand_cpu") is True for r in rows)
            raised = sum(r.get("peak_cm") is not None and r["peak_cm"] >= 0.1 for r in rows)
            counts = [launched, sum(map(is_small, rows)), raised, dot, hand, both]
            lines.append(
                f"| {name} | {tag} | {len(rows)}/{n} | " + " | ".join(rate(c, n) for c in counts) + " |"
            )
    lines += [
        "",
        "## 접촉 방향과 정적 지지",
        "",
        (
            "위치 보정 전후의 합력 방향은 법선력 상한과 토크 제약을 제외하고 중력에 대항할 수 있는지 검사한다. "
            "G의 진단 집단은 마찰 원뿔을 외접 24면으로, I의 위치 보정은 내접 8방향으로 근사한다. "
            "앞 두 평형 검사는 Position의 120 g 기준이다. I의 물체별 질량 평형은 인양 직전의 재검사다. "
            "정적 검사 실패만으로 인양을 중단하지 않는다."
        ),
        "",
        "| 대상 | 배치 | 보정 전 합력 가능 | 보정 후 합력 가능 | 보정 전 평형 | 보정 후 평형 | I 물체별 질량 평형 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    fields = [
        "after_placed",
        "before_force_possible",
        "after_force_possible",
        "before_balanced",
        "after_balanced",
    ]
    for name, keys in groups(base):
        counts = [sum(sites.get(k, {}).get(f) is True for k in keys) for f in fields]
        counts.append(sum(results.get(k, {}).get("initial_balanced") is True for k in keys))
        lines.append(f"| {name} | " + " | ".join(rate(c, len(keys)) for c in counts) + " |")
    lines += [
        "",
        "## G에서 I로 바뀐 판정",
        "",
        (
            "성공 유지는 G의 전체 성공 건수, 실패 복구는 G의 전체 실패 건수를 분모로 쓴다. "
            "성공에서 실패로 바뀐 건수에는 양쪽 판정이 있는 경우만 포함한다. 배치 실패와 오류는 전체 성공률 분모에 남는다."
        ),
        "",
        "| 대상 | 단계 | 양쪽 판정/전체 | 성공 유지 | 실패 복구 | 성공→실패 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, keys in groups(base):
        for metric, title in (("dot_gpu", "DOT"), ("hand_cpu", "손")):
            paired = [(base[k].get(metric), results.get(k, {}).get(metric)) for k in keys]
            valid = sum(a is not None and b is not None for a, b in paired)
            rates = [rate(paired.count((a, True)), sum(x is a for x, _ in paired)) for a in (True, False)]
            lines.append(
                f"| {name} | {title} | {valid}/{len(keys)} | {rates[0]} | {rates[1]} | "
                f"{paired.count((True, False))} |"
            )
    lines += [
        "",
        "## DOT 높이",
        "",
        "3 cm 미만은 실패다. 높이별 수치는 누적이며 마지막 0.4초 동안 8 cm 높이와 접촉·지지를 유지해야 최종 성공이다.",
        "",
        "| 조건 | 기준 | 도달 | 높이 유지 | 접촉·지지까지 유지 |",
        "|---|---:|---:|---:|---:|",
    ]
    for tag, records in (("G", base), ("I", results)):
        for cm in LEVELS:
            counts = [
                sum(r.get(f"{k}_{cm}") is True for r in records.values()) for k in ("reach", "hold", "strict")
            ]
            lines.append(f"| {tag} | ≥ {cm} cm | " + " | ".join(rate(c, total) for c in counts) + " |")
    lines += ["", "[사례별 비교](comparison.csv) · [접촉점 보정](sites/report.md) · [인양 상세](I/report.md)"]
    return "\n".join(lines) + "\n"


def publish(root, base, sites, results):
    fields = (
        "initial_balanced",
        "lift_started",
        "dot_gpu",
        "hand_cpu",
        "height_status",
        "peak_cm",
        *(f"{k}_{cm}" for cm in LEVELS for k in ("reach", "hold", "strict")),
    )
    site_fields = (
        "before_placed",
        "after_placed",
        "before_group",
        "after_group",
        "before_force_possible",
        "after_force_possible",
        "before_balanced",
        "after_balanced",
        "max_move_mm",
        "parts",
    )
    details = (
        "status",
        "table_shift_m",
        "normal_loads_n",
        "normal_damping",
        "hand_status",
        "hand_reference",
        "dot_error",
        "hand_error",
        "traces",
    )
    with TemporaryDirectory(dir=root) as tmp:
        table, md = Path(tmp) / "comparison.csv", Path(tmp) / "comparison.md"
        with table.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "case",
                    "fingers",
                    "object_mass_kg",
                    "G_under1_group",
                    *("G_" + field for field in fields),
                    *site_fields,
                    *("I_" + field for field in (*fields, *details)),
                ]
            )
            for key, g in base.items():
                site, trial = sites.get(key, {}), results.get(key, {})
                writer.writerow(
                    [
                        *key,
                        g["object_mass_kg"],
                        g["under1_group"],
                        *(g.get(k) for k in fields),
                        *(site.get(k) for k in site_fields),
                        *(trial.get(k) for k in (*fields, *details)),
                    ]
                )
        md.write_text(summary(base, sites, results), encoding="utf-8")
        for path in (table, md):
            path.replace(root / path.name)
