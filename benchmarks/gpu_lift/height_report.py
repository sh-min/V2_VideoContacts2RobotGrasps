"""Re-score saved GPU DOT traces without running or changing any rollout.

Usage: .venv/bin/python -B benchmarks/gpu_lift/height_report.py runs/gpu_force_qp_preload/E
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from video_grasps.gpu_lift.heights import LEVELS, measure  # noqa: E402


def score(root, row):
    case = dict(case=row["case"], fingers=row["fingers"], selected=row["gpu_selected"])
    if row.get("dot_error"):
        return dict(case, status="error")
    if row["dot_gpu"] not in ("True", "False"):
        return dict(case, status="unmeasured")
    with np.load(root / row["traces"] / "dot/gpu/batch.npz", allow_pickle=False) as data:
        case.update(measure(data, int(row["gpu_selected"]), float(row["weight_n"])))
    if case.get("strict_8", False) != (row["dot_gpu"] == "True"):
        raise ValueError(f"Original 8 cm verdict differs for {case['case']} {case['fingers']}f")
    return case


def report(rows):
    total = len(rows)
    lines = [
        "# DOT 인양 높이와 접촉 유지", "",
        f"저장된 {total:,}건에서 각 사례에 원래 선택된 하중을 사용했다. "
        "물체 최저점의 초기 대비 상승량과 탁자에서 떨어진 거리 중 작은 값을 썼다.",
        "3 cm 미만은 실패로 분류했다. 높이 유지와 접촉·지지 유지는 마지막 0.4초 전체를 검사했다. "
        "3·5 cm는 중간 지표이며 8 cm의 최종 판정은 원본과 대조했다.", "",
        "| 기준 | 도달 | 높이 유지 | 높이·접촉·지지 유지 |",
        "|---|---:|---:|---:|",
    ]
    for cm in LEVELS:
        counts = [sum(bool(r.get(f"{k}_{cm}")) for r in rows) for k in ("reach", "hold", "strict")]
        cells = [f"{v:,}/{total:,} ({v / total:.1%})" for v in counts]
        lines.append(f"| ≥ {cm} cm | " + " | ".join(cells) + " |")
    low = [r for r in rows if r["status"] == "below_3"]
    short = [r for r in low if r["peak_cm"] >= 0.1]
    lines += ["", "높이별 집계는 누적이며 아래 분류는 서로 겹치지 않는다.", ""]
    for key, label in [
        ("error", "오류"), ("unmeasured", "미측정"), ("no_start", "인양 미개시"),
        ("below_3", "인양 개시 후 3 cm 미만"), ("failed_hold_or_contact", "3 cm 도달 후 유지 조건 미충족"),
        ("strict_3", "3 cm 이상 5 cm 미만 유지"), ("strict_5", "5 cm 이상 8 cm 미만 유지"),
        ("strict_8", "8 cm 이상 유지"),
    ]:
        lines.append(f"- {label} {sum(r['status'] == key for r in rows):,}건")
    lines += ["", f"3 cm 미만 {len(low)}건 중 {len(low) - len(short)}건은 1 mm 미만이었다. "
              f"1 mm 이상인 {len(short)}건 중 {sum(r['table_return'] for r in short)}건은 "
              "최고점에서 탁자 반력이 0이었고 이후 다시 반력이 발생했다.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Run directory with summary.csv and saved GPU traces")
    parser.add_argument("--out", type=Path, help="Directory for height_report.md and height_cases.csv")
    args = parser.parse_args()
    out = args.out or args.root / "height_analysis"
    with (args.root / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [score(args.root, row) for row in csv.DictReader(stream)]
    if not rows or len({(r["case"], r["fingers"]) for r in rows}) != len(rows):
        raise ValueError("Expected one row per demonstration and hand")
    text = report(rows)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "height_cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    (out / "height_report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
