"""One-shot report. Without a complete, verified run, leave the output untouched."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median


def rate(count, total):
    return f"{count}/{total} ({100 * count / total:.1f}%)" if total else "—"


def yes(row, field):
    return row[field] == "True"


def render(rows):
    def passed(group, arm):
        available = [r for r in group if r[arm + "_passed"]]
        return rate(sum(yes(r, arm + "_passed") for r in available), len(available))

    dot = [r for r in rows if yes(r, "dot")]
    hard = [r for r in dot if yes(r, "hard")]
    held = [r for r in dot if yes(r, "J_success")]
    failed = [r for r in dot if not yes(r, "J_success")]
    missing = [r for r in rows if not yes(r, "I_fit")]
    groups = [("전체", rows)] + [(f"{n}지", [r for r in rows if r["fingers"] == str(n)]) for n in range(2, 6)]
    groups += [("기존 시작 자세 미확보", missing), ("DOT 인양 성공", dot),
               ("J 인양 성공", held), ("J 인양 실패", failed), ("J·K·L·M 모두 1mm 미만", hard)]
    lines = [
        "# 실험 A | 고정 DOT의 정적 도달 가능성",
        "",
        f"기존 DOT 인양 성공은 {rate(len(dot), len(rows))}, 그중 J 로봇손 인양 성공은 "
        f"{rate(len(held), len(dot))}였다. 이번 실험은 고정 물체에서 손목과 관절 자세만 계산했다.",
        "",
        "## 동일한 패드 기준으로 다시 측정한 통과 건수",
        "",
        "| 대상 | 기존 I 자세 | 기존 J 자세 | 새 IK 첫 자세 | 새 IK 7개 중 한 자세 이상 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, group in groups:
        lines.append("| " + name + " | " + " | ".join(passed(group, a) for a in ("I", "J", "single", "multi")) + " |")
    lines.extend([
        "",
        "각 열은 해당 자세가 저장된 사례만 분모로 삼았다. 동일한 손목과 관절 자세에서 모든 손가락이 "
        "각자의 DOT로부터 패드 앞면 8mm 이내, 해당 지점과 물체 표면 거리 1mm 이내, 패드 전체의 최소 "
        "유격 또는 관통 1mm 이내, 법선 오차 60도 이내를 만족해야 한다. 손 자체, 테이블, 패드 외 부분의 "
        "간섭 허용치는 0.1mm이며 관절과 연동 제약도 확인했다.",
        "",
        "## 같은 사례에서의 변화",
        "",
        "| 대상 | 기존 J와 새 IK 모두 통과 | J만 통과 | 새 IK만 통과 | 양쪽 모두 미통과 |",
        "|---|---:|---:|---:|---:|",
    ])
    for label, group in (("DOT 인양 성공", dot), ("J 인양 실패", failed), ("반복 실패", hard)):
        cells = Counter((yes(r, "J_passed"), yes(r, "multi_passed")) for r in group)
        lines.append("| " + label + " | " + " | ".join(rate(cells[p], len(group))
                     for p in [(True, True), (True, False), (False, True), (False, False)]) + " |")
    gains = sum(yes(r, "multi_passed") and not yes(r, "single_passed") for r in rows)
    old_j_fail = [r for r in hard if not yes(r, "J_passed")]
    new_ok = sum(yes(r, "multi_passed") for r in old_j_fail)
    rejected = sum(not yes(r, "multi_passed") for r in held)
    lines += [
        "",
        f"- 첫 자세에서 통과하지 못했지만 나머지 초기 자세로 확보한 경우는 전체 중 {rate(gains, len(rows))}였다.",
        f"- 반복 실패 중 기존 J 자세도 정적 검사를 통과하지 못한 사례에서 새 자세를 찾은 비율은 "
        f"{rate(new_ok, len(old_j_fail))}였다. 이 사례들은 DOT을 옮기지 않고도 자세를 개선할 여지가 있다.",
        f"- 실제 J 인양 성공 중 새 검사에서 통과 자세를 못 찾은 비율은 {rate(rejected, len(held))}였다. "
        "생성 단계에서 이 기준을 강제로 적용할 때 제외될 수 있는 성공 사례다.",
        "",
        "## 반복 실패 그룹의 위치 오차와 남은 제약",
        "",
    ]
    if hard:
        for arm, name in (("J", "기존 J"), ("multi", "새 IK")):
            values = [median(float(r[f"{arm}_max_{k}_mm"]) for r in hard) for k in ("marker", "pad", "local_gap")]
            lines.append(f"- {name}에서 사례별 최악 손가락의 오차 중앙값은 기준점 {values[0]:.2f}mm, "
                         f"패드 앞면 {values[1]:.2f}mm, 해당 앞면과 물체 표면 사이 {values[2]:.2f}mm였다.")
    labels = dict(target="목표까지 거리", normal="법선 각도", local_gap="목표 부근 패드와 물체 사이 거리",
                  gap="패드 유격", penetration="패드 관통", joint="관절 범위", coupling="관절 연동",
                  table="테이블 간섭", self_collision="손 자체 간섭", nonpad="패드 외 부위와 물체 간섭")
    lines += ["", "| 대표 자세에서 위반한 제약 (중복 허용) | 전체 미통과 중 | 반복 실패 그룹 미통과 중 |",
              "|---|---:|---:|"]
    counts = []
    for group in (rows, hard):
        unresolved = [r for r in group if not yes(r, "multi_passed")]
        counts.append((Counter(k for r in unresolved for k in r["multi_failed"].split("|")), len(unresolved)))
    for k, _ in counts[0][0].most_common():
        lines.append(f"| {labels[k]} | " + " | ".join(rate(c[k], n) for c, n in counts) + " |")
    if counts[1][0]:
        first, count = counts[1][0].most_common(1)[0]
        lines += ["", f"반복 실패 그룹에서 남은 대표 자세의 가장 흔한 제약 위반은 {labels[first]} "
                  f"{rate(count, counts[1][1])}였다. 여러 위반이 동시에 나타날 수 있다."]
    lines += ["", "## 해석 범위", "",
              "통과는 정적으로 맞는 자세를 하나 이상 찾았다는 뜻이다. 접근 경로, 접촉력과 실제 인양 성공은 "
              "추가 검증이 필요하다. 미통과는 이번 일곱 초기 자세와 탐색 예산 안에서 해를 찾지 못했다는 뜻이다. "
              "기존 J와 새 IK는 목적함수도 달라 초기 자세만의 효과는 새 IK의 첫 자세와 일곱 자세를 비교해야 한다.",
              "", "사례별 수치는 comparison.csv에, 모든 자세와 손가락별 수치는 pairs/에 저장했다."]
    return "\n".join(lines) + "\n"


def analyze(root, deadline):
    flag = root / "completed.json"
    if not flag.is_file() or flag.stat().st_mtime > deadline:
        return
    meta = json.loads(flag.read_text())
    if meta["completed_at"] > deadline:
        return
    config, table = root / "config.json", root / "comparison.csv"
    if any(hashlib.sha256(path.read_bytes()).hexdigest() != meta[key]
           for path, key in ((config, "config"), (table, "csv"))):
        return
    spec = json.loads(config.read_text())
    with table.open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    ids = [(r["case"], int(r["fingers"])) for r in rows]
    if (spec["scope"] != "all" or len(rows) != spec["total"] or len(rows) != meta["count"]
            or len(set(ids)) != len(rows) or ids != [(j["case"], j["fingers"]) for j in spec["jobs"]]):
        return
    tmp = root / "analysis.md.tmp"
    tmp.write_text(render(rows), encoding="utf-8")
    tmp.replace(root / "analysis.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--deadline", required=True, type=datetime.fromisoformat)
    args = parser.parse_args()
    analyze(args.root, args.deadline.timestamp())
