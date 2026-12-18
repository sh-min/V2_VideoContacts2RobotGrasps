"""Matched vertical DOT lifts for the complete G population, including placement failures."""

from collections import Counter
from pathlib import Path

from experiments.contact_ik.plan import key

from .design import VERTICAL_AC
from .friction import PLANNING_MU, REFERENCE
from .report import write_report

LEVELS = (REFERENCE, 1.0, 1.2, 1.4)


def validate_source(config, jobs):
    names = {name for name, _ in jobs}
    if (
        len(names) != 334
        or jobs.keys() != {(name, n) for name in names for n in range(2, 6)}
        or any(
            Path(name).is_absolute() or len(Path(name).parts) != 2 or ".." in Path(name).parts
            for name in names
        )
        or config["force_qp"]["friction"] != PLANNING_MU
    ):
        raise ValueError("Expected all 334 G recordings with four hands and the original QP settings")
    for j in jobs.values():
        if j["placed"] is None:
            if j["status"] != "upstream_error" or not j.get("upstream_log"):
                raise ValueError(f"Missing G placement without an upstream error for {key(j)}")
        elif type(j["placed"]) is not bool or (j["placed"] and type(j["balanced"]) is not bool):
            raise ValueError(f"Invalid G placement for {key(j)}")


def expand(placed):
    # Complete all four levels for a case before moving to the next case.
    return [dict(j, mu=mu) for j in placed for mu in LEVELS]


def describe(cfg, root):
    pop = cfg["population"]
    placed = Counter(j["placed"] for j in pop)
    previous = sum(j["G_dot"] is True for j in pop)
    retry = sum(bool(j.get("G_error")) for j in pop)
    print(f"G population {len(pop)} | original DOT {previous}/{len(pop)} | placed {placed[True]}/{len(pop)}")
    print(f"Unplaced {placed[False]} | placement errors {placed[None]} | prior DOT errors to retry {retry}")
    print(
        f"DOT-object mu {LEVELS} | QP mu {cfg['planning_mu']} | {len(cfg['jobs'])} pairs | {len(cfg['jobs']) * 2} trials"
    )
    print(root)


def rate(num, den):
    return f"{num:,}/{den:,} ({100 * num / den:.1f}%)" if den else "—"


def collect(population, results):
    """One row per recording, finger count and mu, including cases with no DOT input."""
    for j in population:
        for mu in LEVELS:
            if j["placed"]:
                rec = results.get((*key(j), mu), {"status": "pending"})
            else:
                rec = {"status": "unplaced" if j["placed"] is False else "placement_error"}
            row = dict(j, mu=mu, **rec)
            for arm in VERTICAL_AC:
                outcome = False if rec["status"] == "unplaced" else None
                if rec["status"] == "ok":
                    outcome = rec[arm.tag + "_strict_8"]
                row[arm.tag + "_success"] = outcome
            yield row


def transitions(before, after):
    """Only compare known paired verdicts. Missing results are never new failures."""
    pairs = [(v, after[k]) for k, v in before.items() if v is not None and after.get(k) is not None]
    return len(pairs), pairs.count((True, True)), pairs.count((False, True)), pairs.count((True, False))


def summarize(root, cfg, results, *, write=False):
    pop = cfg["population"]
    n = len(pop)
    counts = Counter(j["placed"] for j in pop)
    placed = counts[True]
    prior = {key(j): j["G_dot"] for j in pop if j["placed"]}
    wins = sum(v is True for v in prior.values())
    rows = list(collect(pop, results))
    groups = {mu: [r for r in rows if r["mu"] == mu and r["status"] == "ok"] for mu in LEVELS}
    errors = Counter(r["mu"] for r in rows if r["status"] == "error")
    completed = sum(map(len, groups.values()))
    total = len(cfg["jobs"])
    pending = total - completed - sum(errors.values())
    print(f"Completed {completed}/{total} pairs | errors {sum(errors.values())} | pending {pending}")
    lines = [
        "# G 전체 사례의 DOT 인양과 마찰계수",
        "",
        f"기존 G 성공은 {rate(wins, n)}이다. 배치 성공 {placed:,}건에 A와 C를 적용했다. 배치 실패 {counts[False]}건과 배치 오류 {counts[None]}건도 전체 분모에 포함했다.",
        f"사례와 마찰계수 조합 {total:,}건 중 완료 {completed:,}건, 인양 오류 {sum(errors.values())}건, 대기 {pending:,}건이다. 완료 전 성공률은 중간 집계다.",
        f"A는 초기 압착력 목표를 고정하고 C는 목표 총합을 보존하며 재분배한다. 두 방식 모두 수직으로 상승한다. DOT와 물체의 미끄럼 마찰만 바꾸고 QP의 계획 마찰계수는 {cfg['planning_mu']}로 유지했다.",
        "",
        "## 마찰계수별 결과",
        "",
        "높이는 최고 도달 건수다. 공식 성공은 마지막 0.4초 내내 8 cm 이상 높이와 G의 접촉 및 지지 조건을 만족해야 한다.",
        "",
        "| μ | 방식 | 완료/배치 | 오류 | 상승 개시 | 3 cm | 5 cm | 8 cm | 성공/배치 | 성공/전체 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    current = {}
    for mu, group in groups.items():
        status = [f"mu={mu:.1f}", f"done {len(group)}/{placed}", f"errors {errors[mu]}"]
        for arm in VERTICAL_AC:
            t = arm.tag
            scores = current[mu, t] = {key(r): r[t + "_strict_8"] for r in group}
            success = sum(scores.values())
            status.append(f"{t} {success}/{n}" if group else f"{t} —")
            started = sum(r[t + "_started"] for r in group)
            reached = [sum(r.get(t + "_peak_cm", 0) >= h for r in group) for h in (3, 5, 8)]
            cells = [str(x) for x in (started, *reached)] + [rate(success, placed), rate(success, n)]
            if not group:
                cells = ["—"] * len(cells)
            lines.append(
                f"| {mu:.1f} | {t} | {len(group)}/{placed} | {errors[mu]} | " + " | ".join(cells) + " |"
            )
        print(" | ".join(status), flush=True)
    if not write:
        return
    lines.extend(
        [
            "",
            "## 같은 배치에서 성공이 바뀐 사례",
            "",
            "두 결과가 모두 있는 배치만 비교했다. 기존 G와 재실행한 A의 차이도 별도로 확인할 수 있다. 입력 누락, 오류, 대기 건은 전환에서 제외했다.",
            "",
            "| 기준 | 비교 대상 | 공통 판정/배치 | 성공 유지 | 신규 성공 | 신규 실패 | 순증 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )

    def compare(label, target, before, after):
        common, keep, new, lost = transitions(before, after)
        changes = f"{keep} | {new} | {lost} | {new - lost:+d}" if common else "— | — | — | —"
        lines.append(f"| {label} | {target} | {common}/{placed} | {changes} |")

    for mu in LEVELS:
        for t in ("A", "C"):
            compare("기존 G", f"{t} {mu:.1f}", prior, current[mu, t])
            if mu != REFERENCE:
                compare(f"{t} {REFERENCE:.1f}", f"{t} {mu:.1f}", current[REFERENCE, t], current[mu, t])
        compare(f"A {mu:.1f}", f"C {mu:.1f}", current[mu, "A"], current[mu, "C"])
    lines.extend(
        [
            "",
            "## 손가락 수별 성공 건수",
            "",
            "| μ | 손 | 완료/배치 | G 성공/전체 | A 성공/전체 | C 성공/전체 |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for mu, group in groups.items():
        for fingers in sorted({j["fingers"] for j in pop}):
            hand = [j for j in pop if j["fingers"] == fingers]
            trials = [r for r in group if r["fingers"] == fingers]
            hand_placed = sum(j["placed"] is True for j in hand)
            old = rate(sum(j["G_dot"] is True for j in hand), len(hand))
            cells = [
                rate(sum(r[t + "_strict_8"] for r in trials), len(hand)) if trials else "—"
                for t in ("A", "C")
            ]
            lines.append(
                f"| {mu:.1f} | {fingers}지 | {len(trials)}/{hand_placed} | {old} | "
                + " | ".join(cells)
                + " |"
            )
    write_report(root, rows, lines)
