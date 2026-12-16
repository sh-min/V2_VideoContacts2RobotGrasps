"""Full denominators and case-matched changes. Never discard placement failures."""

from collections import Counter
from itertools import combinations

from ..compare.full import checkpoint
from ..compare.study import write_csv
from ..files import digest

METRICS = ("placed", "opposed", "force_possible", "wrench_possible", "balanced")
GROUPS = (
    "missing_evidence",
    "missing_site",
    "overlap",
    "force_direction",
    "torque",
    "load_limits",
    "balanced",
)


def rate(num, total):
    return f"{num:,}/{total:,} ({num / total:.1%})" if total else "—"


def aggregate(config, rows):
    table = {(r["arm"], r["case"], r["fingers"]): r for r in rows}
    cohort = [(j["item"]["case"], n) for j in config["jobs"] for n in j["hands"]]
    methods = config["methods"]
    if (
        len(table) != len(rows)
        or len(cohort) != len(set(cohort))
        or set(table) != {(a, case, n) for case, n in cohort for a in methods}
    ):
        raise ValueError("Incomplete or duplicated paired results")

    totals, paired = [], []
    for n in ["all", *sorted({k[1] for k in cohort})]:
        keys = [k for k in cohort if n == "all" or k[1] == n]
        for arm in methods:
            group = [table[(arm, *k)] for k in keys]
            kinds = Counter(r["group"] for r in group)
            if kinds.keys() - set(GROUPS):
                raise ValueError("Unrecognized placement or equilibrium outcome")
            total = {
                "arm": arm,
                "fingers": n,
                "planned": len(keys),
                "observed": sum(bool(r["matched_frames"]) for r in group),
                "mesh_opposition": sum(
                    2 * r["mesh_opposed_frames"] > r["matched_frames"] for r in group
                ),
                "observed_opposition": sum(
                    bool(r["observed_opposition"]) for r in group
                ),
                "collision_opposition": sum(
                    2 * r["collision_opposed_frames"] > r["matched_frames"]
                    for r in group
                ),
            }
            total.update({q: sum(bool(r.get(q)) for r in group) for q in METRICS})
            total.update({q: kinds[q] for q in GROUPS if q != "balanced"})
            totals.append(total)
        for left, right in combinations(methods, 2):
            pairs = [(table[(left, *k)], table[(right, *k)]) for k in keys]
            common = [(a, b) for a, b in pairs if a["placed"] and b["placed"]]
            for metric in METRICS:
                transitions = Counter(
                    (bool(a.get(metric)), bool(b.get(metric))) for a, b in pairs
                )
                paired.append(
                    {
                        "left": left,
                        "right": right,
                        "fingers": n,
                        "metric": metric,
                        "planned": len(keys),
                        "retained": transitions[True, True],
                        "gained": transitions[False, True],
                        "lost": transitions[True, False],
                        "neither": transitions[False, False],
                        "both_placed": len(common),
                        "left_common": sum(bool(a[metric]) for a, _ in common),
                        "right_common": sum(bool(b[metric]) for _, b in common),
                    }
                )
    return totals, paired


def publish(root, config, rows):
    totals, paired = aggregate(config, rows)
    rows.sort(key=lambda r: (r["case"], r["fingers"], r["arm"]))
    write_csv(root / "summary.csv", rows)
    write_csv(root / "by_hand.csv", totals)
    if paired:
        write_csv(root / "paired.csv", paired)
    lines = [
        "# 초기 DOT과 충돌 형상 비교",
        "",
        f"범위 `{config['scope']}` · 시연 {len(config['jobs']):,}개 · 방법별 {totals[0]['planned']:,}건",
        "",
        "영상 자세에서 높이만 맞췄다. 위치 보정, 물체 정착과 인양을 생략했다. 평형 판정은 선정 후에만 수행했다.",
        "손가락별 관측 프레임은 달라도 된다. 엄지 대향은 다른 손가락과 법선 각도가 90°를 초과한 경우다.",
        "",
        "| 방법 | 손 | DOT 생성 | 엄지 대향 | 합력 방향 가능 | 토크까지 가능 | 정적 평형 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for t in totals:
        rates = " | ".join(rate(t[m], t["planned"]) for m in METRICS)
        lines.append(f"| {t['arm']} | {t['fingers']} | {rates} |")
    lines += [
        "",
        "## 동일한 사람 접촉 관측의 대향 방향",
        "",
        "유효 프레임 과반에서 대향이 있는 사례를 센다. 마지막 세 열의 분모는 관측이 가능한 건수다.",
        "",
        "| 방법 | 관측 가능 | 원본 메시 | 선정에 쓰는 법선 방식 | 충돌 형상 |",
        "|---|---:|---:|---:|---:|",
    ]
    for t in totals:
        if t["fingers"] == "all":
            values = " | ".join(
                rate(t[k], t["observed"])
                for k in (
                    "mesh_opposition",
                    "observed_opposition",
                    "collision_opposition",
                )
            )
            lines.append(
                f"| {t['arm']} | {rate(t['observed'], t['planned'])} | {values} |"
            )
    lines += [
        "",
        "## 실패 원인",
        "",
        "| 방법 | 배치 전 실패 | 합력 방향 | 회전 상쇄 | 법선력 범위 |",
        "|---|---:|---:|---:|---:|",
    ]
    for t in totals:
        if t["fingers"] == "all":
            losses = (
                t["planned"] - t["placed"],
                t["force_direction"],
                t["torque"],
                t["load_limits"],
            )
            lines.append(
                f"| {t['arm']} | "
                + " | ".join(rate(v, t["planned"]) for v in losses)
                + " |"
            )
    if paired:
        lines += [
            "",
            "## 동일 사례의 변화",
            "",
            "양쪽 배치 성공 사례의 지표는 마지막 두 열에 별도로 표시한다.",
            "",
            "| 비교 | 지표 | 유지 | 추가 | 손실 | 앞 방법 | 뒤 방법 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for t in paired:
            if t["fingers"] == "all":
                changes = [
                    rate(t[q], t["planned"]) for q in ("retained", "gained", "lost")
                ]
                changes += [
                    rate(t[q], t["both_placed"])
                    for q in ("left_common", "right_common")
                ]
                lines.append(
                    f"| {t['left']} → {t['right']} | {t['metric']} | "
                    + " | ".join(changes)
                    + " |"
                )
    affected = Counter(
        (r["arm"], r["object"], r["excluded_fragments"])
        for r in rows
        if r.get("excluded_fragments")
    )
    if affected:
        lines += [
            "",
            "## 충돌 형상에서 제외한 조각",
            "",
            "꼭짓점 4개 미만인 CoACD 조각은 제외했다. 해당 물체의 모든 사례는 분모에 유지했다.",
            "",
            "| 방법 | 물체 | 형상당 제외 조각 | 해당 사례 |",
            "|---|---|---:|---:|",
        ]
        for (arm, obj, fragments), cases in sorted(affected.items()):
            lines.append(f"| {arm} | {obj} | {fragments} | {cases} |")
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    results = {
        f"{r['arm']}/{r['case']}/{r['fingers']}f": digest(
            root / r["arm"] / r["case"] / f"{r['fingers']}f/result.json"
        )
        for r in rows
    }
    checkpoint(
        root / "completed.json",
        {"config": digest(root / "config.json"), "results": results},
    )
