"""One denominator for each matched before/after comparison."""

from collections import Counter
from statistics import mean

from ..compare.full import checkpoint
from ..compare.study import write_csv
from ..files import digest
from ..hull_abcd.report import rate
from .worker import folder


def aggregate(cfg, rows, errors):
    roster = {(j["item"]["case"], n) for j in cfg["jobs"] for n in j["hands"]}
    keys = [(r["case"], r["fingers"]) for r in rows + errors]
    if set(keys) != roster or len(keys) != len(roster):
        raise ValueError("Missing or duplicated position pair")
    stats = []
    for label in ["all", "3-5", *sorted({k[1] for k in roster})]:
        chosen = {
            k
            for k in roster
            if label == "all" or label == k[1] or (label == "3-5" and k[1] >= 3)
        }
        if not chosen:
            continue
        pairs = [r for r in rows if (r["case"], r["fingers"]) in chosen]
        entry = {
            "hand": label,
            "planned": len(chosen),
            "evaluated": len(pairs),
            "errors": len(chosen) - len(pairs),
        }
        transition = Counter(
            (bool(r.get("before_balanced")), bool(r.get("after_balanced")))
            for r in pairs
        )
        entry.update(
            retained=transition[True, True],
            gained=transition[False, True],
            lost=transition[True, False],
            neither=transition[False, False],
        )
        for condition in ("before_", "after_"):
            for metric in (
                "placed",
                "force_possible",
                "wrench_possible",
                "balanced",
                "opposite_part",
            ):
                entry[condition + metric] = sum(
                    bool(r.get(condition + metric)) for r in pairs
                )
            for kind in ("force_direction", "torque", "load_limits"):
                entry[condition + kind] = sum(
                    r[condition + "group"] == kind for r in pairs
                )
            entry[condition + "normal_warning_balanced"] = sum(
                bool(
                    r.get(condition + "opposite_part") and r.get(condition + "balanced")
                )
                for r in pairs
            )
        moves = [r["mean_move_mm"] for r in pairs if r["before_placed"]]
        entry["mean_move_mm"] = mean(moves) if moves else None
        stats.append(entry)
    return stats


def publish(root, cfg, rows, errors):
    rows.sort(key=lambda r: (r["case"], r["fingers"]))
    errors.sort(key=lambda r: (r["case"], r["fingers"]))
    stats = aggregate(cfg, rows, errors)
    write_csv(root / "summary.csv", rows, None if rows else ["case", "fingers"])
    write_csv(root / "by_hand.csv", stats)
    write_csv(
        root / "errors.csv", errors, ["case", "fingers", "stage", "error", "traceback"]
    )
    lines = [
        "# D 접촉점 위치 보정 전후",
        "",
        f"계획 {stats[0]['planned']:,}쌍 중 {len(rows):,}쌍 평가, 실행 오류 {len(errors):,}쌍. 성공률은 평가한 쌍을 분모로 계산했다. 배치 실패도 포함한다.",
        f"같은 영상 자세와 정밀 CoACD 충돌 형상에서 각 접촉점을 최대 {cfg['radius_m'] * 1000:g} mm 이동했다. 인양은 평가하지 않았다.",
        "",
        "| 손 | 평가 / 계획 | 배치 | 보정 전 평형 | 보정 후 평형 | 유지 | 추가 | 손실 | 평균 이동 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in stats:
        n = s["evaluated"]
        dist = "—" if s["mean_move_mm"] is None else f"{s['mean_move_mm']:.2f} mm"
        lines.append(
            f"| {s['hand']} | {n}/{s['planned']} | {rate(s['before_placed'], n)} | {rate(s['before_balanced'], n)} | {rate(s['after_balanced'], n)} | {s['retained']} | {s['gained']} | {s['lost']} | {dist} |"
        )
    lines += [
        "",
        "## 최초 실패 단계별 건수와 법선 진단",
        "",
        "| 손 | 조건 | 배치 실패 | 합력 방향 | 토크 | 법선력 제한 | 평형 성공 중 법선 경고 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for s in stats:
        for key, name in (("before_", "보정 전"), ("after_", "보정 후")):
            lines.append(
                f"| {s['hand']} | {name} | {s['evaluated'] - s[key + 'placed']} | {s[key + 'force_direction']} | {s[key + 'torque']} | {s[key + 'load_limits']} | {rate(s[key + 'normal_warning_balanced'], s[key + 'balanced'])} |"
            )
    lines += [
        "",
        "법선 경고는 원본 메시와 가장 가까운 충돌 조각 면의 법선 각도가 90°를 넘는 DOT이 한 개 이상 있는 경우다. 해당 사례를 성공률에서 빼지 않았다.",
    ]
    affected = {r["object"]: r["omitted_parts"] for r in rows if r["omitted_parts"]}
    if affected:
        lines += ["", "## 입체를 만들 수 없어 제외한 형상 조각", ""]
        lines += [
            f"- {obj}에서 {count}개 제외" for obj, count in sorted(affected.items())
        ]
    if errors:
        lines += [
            "",
            "실행 오류 내역은 `errors.csv`에 기록했다. 같은 설정에 `--resume`을 붙이면 미완료 사례를 다시 계산한다.",
        ]
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not errors:
        checkpoint(
            root / "completed.json",
            {
                "config": digest(root / "config.json"),
                "pairs": {
                    f"{r['case']}/{r['fingers']}f": digest(
                        folder(root, r["case"], r["fingers"]) / "result.json"
                    )
                    for r in rows
                },
            },
        )
