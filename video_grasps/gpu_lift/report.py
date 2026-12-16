"""GPU lift reports, independent of the simulation packages."""

import csv
import math
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory


def _rate(n, total):
    return f"{n}/{total} ({100 * n / total:.1f}%)" if total else "—"


def _timed(seconds):
    return seconds is not None and math.isfinite(seconds) and seconds > 0


def _no_start(row):
    return row.get("hand_status") == "no_clear_start"


def _reference_counts(valid, backends):
    if not any(row.get("hand_reference") for row in valid):
        return []
    labels = {
        "dot_success": "DOT 성공 후 측정 힘",
        "failed_dot_diagnostic": "DOT 인양 개시 후 실패한 궤적의 측정 힘",
        "command_only_diagnostic": "DOT 인양 미개시로 명령만 사용",
    }
    header = " | ".join(f"{b.upper()} 성공" for b in backends)
    lines = ["", f"| 로봇손 입력 | {header} |", "|---|" + "---:|" * len(backends)]
    for code, label in labels.items():
        group = [r for r in valid if r.get("hand_reference") == code]
        scores = [_rate(sum(r[f"hand_{b}"] for r in group), len(group)) for b in backends]
        lines.append("| " + " | ".join([label, *scores]) + " |")
    if any(r.get("hand_reference") == "command_only_diagnostic" for r in valid):
        lines += [
            "",
            "명령만 사용한 경우에는 측정한 DOT 접촉력의 전달 성능을 평가할 수 없다.",
        ]
    return lines


def _summary(stage, label, rows, planned, backends):
    keys = [f"{stage}_{b}" for b in backends]
    valid = [
        r
        for r in rows
        if r.get("status", "ready") == "ready"
        and (stage != "hand" or not _no_start(r))
        and not r.get(f"{stage}_error")
        and all(r.get(key) is not None for key in keys)
    ]
    errors = sum(bool(r.get(f"{stage}_error")) for r in rows if stage != "hand" or not _no_start(r))
    n = len(valid)
    fields = [
        label,
        f"{n}/{planned}" if planned is not None else f"{n}/—",
        str(errors),
        str(len(rows) - n - errors),
    ]
    successes = [sum(r[key] for r in valid) for key in keys]
    fields.extend(_rate(k, n) for k in successes)
    if len(keys) == 2:
        fields.append(_rate(sum(r[keys[0]] == r[keys[1]] for r in valid), n))
        if stage == "dot":
            trials = [r for r in valid if r.get("trial_agreement") is not None]
            fields.append(
                _rate(
                    sum(r["trial_agreement"] for r in trials),
                    sum(r["trials"] for r in trials),
                )
            )
    timed = [r for r in valid if all(_timed(r.get(f"{k}_s")) for k in keys)]
    fields.append(f"{len(timed)}/{n}" if n else "—")
    seconds = [sum(r[f"{key}_s"] for r in timed) for key in keys]
    fields.extend(f"{s:.3f}" if timed else "—" for s in seconds)
    if len(keys) == 2:
        fields.append(f"{seconds[0] / seconds[1]:.2f}×" if timed else "—")
    line = "| " + " | ".join(fields) + " |"
    return line, successes, valid


def _groups(rows, planned, hands):
    if len(rows) > planned or len({(r["case"], r["fingers"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate or excess pilot cases")
    observed = Counter(r["fingers"] for r in rows)
    if isinstance(hands, Mapping):
        counts = dict(hands)
        if sum(counts.values()) != planned or any(n < 0 for n in counts.values()):
            raise ValueError("Inconsistent case counts by hand")
    elif hands is not None:
        fingers = set(hands)
        if not fingers or planned % len(fingers):
            raise ValueError("Expected a Cartesian selection of cases and hands")
        counts = dict.fromkeys(fingers, planned // len(fingers))
    else:
        counts = observed if len(rows) == planned else dict.fromkeys(observed)
    for hand, count in observed.items():
        if hand not in counts or (counts[hand] is not None and count > counts[hand]):
            raise ValueError("More results than planned for a hand")
    yield "전체", rows, planned
    for hand, count in sorted(counts.items()):
        yield f"{hand}지", [r for r in rows if r["fingers"] == hand], count


def write_report(
    out: Path,
    rows: list[dict],
    *,
    planned: int,
    hands=None,
    gpu_only=False,
    frozen=False,
    hybrid=False,
    no_settle=False,
):
    """Refresh both artifacts after a case. Publish only fully written files."""
    groups = list(_groups(rows, planned, hands))
    if hybrid and not frozen:
        raise ValueError("Hybrid execution requires frozen DOTs")
    paired = not (hybrid or gpu_only)
    lines = [
        "# GPU DOT 인양과 CPU 로봇손 인양"
        if hybrid
        else "# GPU 인양 결과"
        if gpu_only
        else "# CPU와 GPU 인양 비교",
        "",
        f"계획한 {planned}건 중 {len(rows)}건의 처리 결과를 저장했다. 물체와 손 조합별 기록은 [summary.csv](summary.csv)에 있다.",
        "",
        "성공률은 각 단계에서 판정한 건수로 계산했다."
        if not paired
        else "성공률과 일치율은 두 환경에서 모두 판정한 사례로 계산했다.",
        "오류와 미측정은 성공률에서 제외했다. 미측정은 저장된 사례 중 필요한 판정이 없고 오류도 없는 건수다.",
        "",
        "시간은 판정과 측정값이 모두 있는 사례의 초 단위 합계다. 첫 실행의 초기화와 컴파일이 포함될 수 있다.",
    ]
    if paired:
        lines.append("시간비는 같은 사례의 CPU 시간을 GPU 시간으로 나눈 값으로 1보다 크면 GPU 쪽이 빠르다.")
    if hybrid:
        lines.append(
            "GPU에서 하중 후보를 동시에 시험하고 CPU에서 로봇손을 병렬로 실행한다. 작업별 시간의 합계는 병렬 실행의 경과 시간과 다를 수 있다."
        )
    if frozen:
        counts = Counter(r.get("status") for r in rows)
        lines.append("")
        if no_settle:
            lines.append(
                "물체가 정지할 때까지 기다리지 않고 1단계 영상 자세에서 시작했다. "
                "탁자 높이만 보정한 자세에서 DOT 충돌을 다시 검사했다. "
                f"초기 DOT 없음 {counts['no_stage1_targets']}건, 초기 충돌 {counts['initial_collision']}건은 미측정에 포함했다."
            )
        else:
            lines.append(
                "저장된 1단계 DOT을 물체 정착 후 다시 검사했다. "
                f"초기 DOT 없음 {counts['no_stage1_targets']}건, 정착 실패 {counts['unsettled']}건, "
                f"정착 후 충돌 {counts['resting_collision']}건은 미측정에 포함했다."
            )
    reference = "기존에 저장한 DOT 궤적"
    if frozen:
        start = "1단계 영상 자세에서" if no_settle else "정착 후"
        reference = (
            f"{start} GPU가 선택한 DOT 궤적" if not paired else f"{start} CPU가 선택한 공통 DOT 궤적"
        )
    for stage, title in (("dot", "DOT 인양"), ("hand", "로봇손 인양")):
        backend = "cpu" if hybrid and stage == "hand" else "gpu"
        backends = ("cpu", "gpu") if paired else (backend,)
        lines += ["", f"## {title}", ""]
        if stage == "hand":
            missing = sum(_no_start(r) for r in rows)
            if missing:
                lines.append(
                    f"충돌 없는 로봇손 초기 자세를 찾지 못한 {missing}건은 로봇손 미측정으로 집계했다."
                )
        if not any(
            r.get(f"{stage}_error")
            or (stage == "hand" and _no_start(r))
            or any(r.get(f"{stage}_{b}") is not None for b in backends)
            for r in rows
        ):
            lines.append("이 단계의 측정 기록이 없다.")
            continue
        if stage == "dot":
            lines.append("하중 후보가 하나라도 성공하면 해당 사례가 성공이다.")
            if paired:
                lines.append("두 환경에서 같은 하중 후보를 시험했다. 후보 일치는 하중별 판정의 일치율이다.")
        else:
            lines.append(
                f"{reference}을 기준으로 로봇손의 물리적 인양 성공을 평가한다. DOT 인양 실패 사례도 평가 대상이다."
            )
            if not hybrid:
                lines.append("GPU 실행에도 CPU 관측과 제어가 포함된다.")
        if not paired:
            label = backend.upper()
            header = f"| 손 | 판정/계획 | 오류 | 미측정 | {label} 성공 | 시간 측정/판정 | {label}(초) |"
        else:
            header = "| 손 | 판정 쌍/계획 | 오류 | 미측정 | CPU 성공 | GPU 성공 | 판정 일치 |"
            if stage == "dot":
                header += " 후보 일치 |"
            header += " 시간 쌍/판정 쌍 | CPU(초) | GPU(초) | 시간비 |"
        summaries = [_summary(stage, *group, backends) for group in groups]
        _, successes, valid = summaries[0]
        coverage = ", ".join(
            f"{b.upper()} {k}/{planned}건" for b, k in zip(backends, successes, strict=True)
        )
        lines += [
            "",
            f"전체 계획 대비 현재까지 확인한 성공은 {coverage}이다.",
            "",
            header,
            "|---|" + "---:|" * (header.count("|") - 2),
            *(line for line, _, _ in summaries),
        ]
        if stage == "dot":
            times = [r["dot_rollout_s"] for r in valid if _timed(r.get("dot_rollout_s"))]
            if times:
                lines += [
                    "",
                    f"CUDA 그래프 실행만 측정한 시간은 {len(times)}건 합계 {sum(times):.3f}초다.",
                ]

        else:
            lines.extend(_reference_counts(valid, backends))

    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        csv_path, md_path = Path(tmp) / "summary.csv", Path(tmp) / "report.md"
        fields = dict.fromkeys(["case", "fingers", *(key for row in rows for key in row)])
        with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(fields))
            writer.writeheader()
            writer.writerows(rows)
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        for path in (csv_path, md_path):
            path.replace(out / path.name)
