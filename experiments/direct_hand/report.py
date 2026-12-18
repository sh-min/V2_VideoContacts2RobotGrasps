"""Report direct hand results against a fixed, optional comparison snapshot."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.contact_ik.plan import key


def rate(a, b):
    return f"{a:,}/{b:,} ({100 * a / b:.1f}%)" if b else "—"


def records(spec, done):
    for j in spec["jobs"]:
        name, n = key(j)
        r = {k: j[k] for k in ("case", "fingers", "mass_kg", "placed", "balanced", "status")}
        r.update(spec["previous"].get(f"{name}/{n}f", {}))
        if j["placed"] is None:
            r["stage"] = "upstream_error"
        elif not j["placed"]:
            r["stage"] = "unplaced"
        elif key(j) not in done:
            r["stage"] = "pending"
        else:
            r.update(done[key(j)])
            r["stage"] = r["hand_status"]
        yield r


def groups(rows):
    for n in sorted({r["fingers"] for r in rows}):
        yield f"{n}지", [r for r in rows if r["fingers"] == n]
    for name, code in (("기존 DOT 실패", "failed"), ("기존 DOT 성공", "success"), ("기존 DOT 오류", "error")):
        group = [r for r in rows if r.get("prior_dot") == code]
        if group:
            yield name, group
    for flag, label in ((True, "평형 충족"), (False, "평형 미충족")):
        yield label, [r for r in rows if r["balanced"] is flag]


def summary(group):
    wins = sum(r.get("hand_cpu") is True for r in group)
    eligible = sum(r["placed"] is True for r in group)
    verdicts = sum(r.get("hand_cpu") is not None for r in group)
    return wins, eligible, verdicts


def summarize(root, spec, done, *, write=False):
    rows = list(records(spec, done))
    wins, eligible, count = summary(rows)
    print(
        f"Hand verdicts {count}/{eligible} | success {wins}/{len(rows)} | "
        f"errors {sum(r['stage'] == 'error' for r in rows)}"
    )
    lines = [
        "# G 배치에서 로봇손 직접 인양",
        "",
        f"전체 성공 **{rate(wins, len(rows))}** · 배치 성공 중 손 인양 **{rate(wins, eligible)}**",
        "",
        "모든 배치에 3차원 QP 목표 힘과 동일한 손 제어를 적용한다. 기존 DOT 판정은 그룹 비교에만 쓴다.",
        "평가 대기와 오류도 계획 분모에 포함한다. 접근 자세를 확보하지 못한 경우 손 인양 실패로 센다.",
        "",
        "| 대상 | 손 판정/배치 | 성공/대상 | 성공/배치 | 3 cm 도달/배치 | 5 cm 도달/배치 | 8 cm 도달/배치 | 엄격 성공/배치 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, group in [("전체", rows), *groups(rows)]:
        success, n, known = summary(group)
        values = [rate(known, n), rate(success, len(group)), rate(success, n)]
        for field in ("hand_reach_3", "hand_reach_5", "hand_reach_8", "hand_cpu_strict"):
            values.append(rate(sum(r.get(field) is True for r in group), n))
        lines.append("| " + label + " | " + " | ".join(values) + " |")
        if label != "전체":
            print(f"{label} | {success}/{len(group)} | 판정 {known}/{n}")
    matched = [r for r in rows if r.get("prior_hand") is not None and r.get("hand_cpu") is not None]
    if matched:
        old = sum(r["prior_hand"] for r in matched)
        new = sum(r["hand_cpu"] for r in matched)
        retained = sum(r["hand_cpu"] and r["prior_hand"] for r in matched)
        lines.extend(
            [
                "",
                "## 기존 DOT 성공 후 손 인양과의 공통 판정",
                "",
                (
                    f"기존 {rate(old, len(matched))} · 직접 인양 {rate(new, len(matched))} · "
                    f"유지 {rate(retained, old)} · 신규 성공 {new - retained}건 · 탈락 {old - retained}건"
                ),
            ]
        )
    lines.extend(["", "## 처리 상태", ""])
    for status, label in [
        ("unplaced", "배치 실패"),
        ("upstream_error", "배치 오류"),
        ("no_clear_start", "접근 자세 미확보"),
        ("evaluated", "동적 인양 시도"),
        ("pending", "평가 대기"),
        ("error", "실행 오류"),
    ]:
        lines.append(f"- {label} {sum(r['stage'] == status for r in rows):,}/{len(rows):,}건")
    if write:
        with TemporaryDirectory(dir=root) as tmp:
            folder = Path(tmp)
            with (folder / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
                writer.writeheader()
                writer.writerows(rows)
            (folder / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
            for file in folder.iterdir():
                file.replace(root / file.name)
