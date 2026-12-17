"""K recovery and paired contact diagnostics, restricted to J hand failures."""

import csv
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from experiments.contact_ik.report import METRICS as IK_METRICS
from experiments.contact_ik.report import rate

METRICS = (*IK_METRICS, "started_on_support")


def _rows(spec, records):
    """Retain the planned denominator and the original J row for pending jobs."""
    for job in spec["jobs"]:
        key = (job["case"], job["fingers"])
        row = {"status": "pending", **job, **records.get(key, {})}
        if row["J"]["success"]:
            raise ValueError(f"Expected a J hand failure for {key}")
        yield row


def _groups(rows):
    yield "전체", rows
    for n in range(2, 6):
        hand = [r for r in rows if r["fingers"] == n]
        if hand:
            yield f"{n}지", hand
    for name, check in (
        ("J 손끝 누락", lambda j: j["missing_pre"]),
        ("J 누락 없음", lambda j: not j["missing_pre"]),
        ("J 1 mm 미만", lambda j: j["peak_cm"] < 0.1),
        ("J 초기 지지 부족", lambda j: j["weak_up"]),
    ):
        subset = [r for r in rows if check(r["J"])]
        if subset and len(subset) < len(rows):
            yield name, subset


def _median(rows, field):
    return f"{median(d[field] for d in rows):.2f}" if rows else "—"


def _changed(pairs, field, before):
    eligible = [r for r in pairs if r["J"][field] == before]
    return rate(sum(r["K"][field] != before for r in eligible), len(eligible))


def summary(spec, records):
    rows = list(_rows(spec, records))
    n = len(rows)
    paired = [r for r in rows if r["status"] == "evaluated"]
    recovered = sum(r["K"]["success"] for r in paired)
    errors = sum(r["status"] == "error" for r in rows)
    pending = n - len(paired) - errors
    scope = "J의 손끝 누락 사례" if spec["scope"] == "missing" else "J의 로봇손 실패 사례"
    lines = [
        "# J에서 로봇손 인양에 실패한 사례의 K 재평가",
        "",
        (
            f"전체 실험에서 DOT 성공은 {rate(spec['dot_total'], spec['planned'])}, "
            f"그중 J의 로봇손 실패는 {rate(spec['failed'], spec['dot_total'])}이다. "
            f"{scope} 중 {n:,}건을 선택했다."
        ),
        "",
        f"**K 인양 복구 {rate(recovered, n)}** · 판정 {len(paired):,}/{n:,}건 · 미처리 {pending}건 · 오류 {errors}건",
        "",
        (
            "J의 IK 자세와 DOT 궤적을 고정했다. 기존 성공 사례는 재평가하지 않아 K의 전체 성공률과 성공 유지율은 알 수 없다. "
            "복구율은 선택한 대상 수를 분모로 사용한다."
        ),
    ]
    if errors or pending:
        lines += ["", "**잠정 결과** · 미처리와 오류도 복구율 분모에 포함했다."]
    lines += [
        "",
        "## 로봇손 인양 복구",
        "",
        "진단 집단은 J의 기록으로 구분했다. 높이와 지지력으로 나눈 집단은 다른 집단과 겹칠 수 있다.",
        "",
        "| 대상 | K 판정/대상 | K 복구/대상 | 판정 후 실패 | 오류 |",
        "|---|---:|---:|---:|---:|",
    ]
    matched = []
    for label, group in _groups(rows):
        done = [r for r in group if r["status"] == "evaluated"]
        wins = sum(r["K"]["success"] for r in done)
        failed = len(done) - wins
        err = sum(r["status"] == "error" for r in group)
        lines.append(f"| {label} | {len(done)}/{len(group)} | {rate(wins, len(group))} | {failed} | {err} |")
        if done:
            matched.append((label, done))
    lines += [
        "",
        "## 같은 사례에서 초기 접촉과 지지력의 변화",
        "",
        (
            "이하 표는 J와 K 모두 판정된 사례를 비교한다. 손끝 누락은 인양 전까지 한 번도 0.05 N에 도달하지 못한 패드가 "
            "하나 이상인 경우다. 초기 지지 부족은 인양 시작 100~200 ms 동안 손의 평균 수직력이 물체 무게의 절반 미만인 경우다. "
            "두 지표는 진단에만 사용한다."
        ),
        "",
        "해소율은 J에서 해당 문제가 있었던 사례, 신규 발생률은 문제가 없었던 사례를 분모로 쓴다. 분모가 0이면 —로 표시한다.",
        "",
        "| 대상 | 손끝 누락 해소 | 손끝 누락 신규 | 지지 부족 해소 | 지지 부족 신규 |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, pairs in matched:
        changes = [_changed(pairs, f, old) for f in ("missing_pre", "weak_up") for old in (True, False)]
        lines.append(f"| {label} | " + " | ".join(changes) + " |")
    lines += [
        "",
        "목표와 실제 수직력은 같은 초기 구간의 평균을 물체 무게로 나눈 뒤 사례별 값의 중앙값을 표시했다. 음수는 아래 방향이다.",
        "",
        "| 대상 | 조건 | 손끝 누락 | 초기 지지 부족 | 목표 수직력/무게 | 실제 수직력/무게 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for label, pairs in matched:
        for arm in ("J", "K"):
            values = [r[arm] for r in pairs]
            cells = [rate(sum(d[f] for d in values), len(values)) for f in ("missing_pre", "weak_up")]
            cells += [_median(values, f) for f in ("target_ratio", "up_ratio")]
            lines.append(f"| {label} | {arm} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## 로봇손 인양 높이",
        "",
        (
            "도달 횟수는 누적이다. 최종 성공에는 초기 테이블 지지력 0.1 N 이상과 마지막 0.4초 동안 8 cm 높이, "
            "물체 지지 및 손과 테이블의 접촉 제한 조건이 필요하다."
        ),
        "",
        "| 조건 | 1 mm 미만 | 3 cm 미만 | 3 cm 도달 | 5 cm 도달 | 8 cm 도달 | 최종 성공 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("J", "K"):
        values = [r[arm] for r in paired]
        counts = [sum(d["peak_cm"] < h for d in values) for h in (0.1, 3.0)]
        counts += [sum(d[f] for d in values) for f in ("reach_3", "reach_5", "reach_8", "success")]
        lines.append(f"| {arm} | " + " | ".join(rate(x, len(values)) for x in counts) + " |")
    for arm in ("J", "K"):
        unsupported = [r[arm] for r in paired if r[arm].get("started_on_support") is False]
        if unsupported:
            held = sum(d["final_hold_s"] + 1e-9 >= 0.4 for d in unsupported)
            lines += [
                "",
                f"{arm}에서 초기 테이블 지지 기준 미달은 {len(unsupported)}건이다. 이 중 {held}건은 마지막 유지 조건을 충족했으나 실패에 포함했다.",
            ]
    lines += ["", "[시연별 결과와 진단 지표](comparison.csv)"]
    return "\n".join(lines) + "\n"


def publish(root, spec, records):
    with TemporaryDirectory(dir=root) as tmp:
        path, md = Path(tmp) / "comparison.csv", Path(tmp) / "comparison.md"
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "case",
                    "fingers",
                    "object_mass_kg",
                    "status",
                    *(f"{a}_{m}" for a in ("J", "K") for m in METRICS),
                    "seconds",
                    "work",
                    "error",
                ]
            )
            for r in _rows(spec, records):
                new = r["K"] if r["status"] == "evaluated" else {}
                writer.writerow(
                    [
                        r["case"],
                        r["fingers"],
                        r["object_mass_kg"],
                        r["status"],
                        *(d.get(m) for d in (r["J"], new) for m in METRICS),
                        r.get("seconds"),
                        r.get("work"),
                        r.get("error"),
                    ]
                )
        md.write_text(summary(spec, records), encoding="utf-8")
        path.replace(root / path.name)
        md.replace(root / md.name)
