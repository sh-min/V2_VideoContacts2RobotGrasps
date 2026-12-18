"""Keep the original contact verdict distinct from physical support and cohort selection."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from video_grasps.gpu_lift.heights import measure

from .design import design


def first_run(mask, start):
    # At 2 ms per sample 11 consecutive observations span 20 ms.
    ok = np.flatnonzero(np.convolve(mask[start:].astype(int), np.ones(11, dtype=int), "valid") == 11)
    return int(start + ok[0]) if len(ok) else None


def metrics(batch, index, weight, *, early_motion=False):
    base = measure(batch, index, weight)
    if not batch["lift"][index]:
        return {"started": False, "strict_8": False, "physical": False, "drop": False}
    phases = batch["phases"]
    times = batch["time_s"]
    if not np.allclose(np.diff(times), 0.002):
        raise ValueError("Expected G sampling at 2 ms")
    gate = int(np.flatnonzero(phases == "squeeze")[-1])
    hold = int(np.flatnonzero(phases == "hold")[0]) - 1
    final = times >= times[-1] - 0.4 - 1.0e-9
    bottom = batch["bottom"][index].astype(float)
    h = 100 * np.minimum(bottom, bottom - bottom[0])
    peak = gate + int(np.argmax(h[gate:]))
    table, _, overlap = batch["conditions"][index].T
    up = batch["forces"][index, :, :, 2].sum(axis=1) / weight
    match = (batch["matched"][index] >= 0.05).all(axis=1)
    loss = first_run(~match, gate + 1)
    back = first_run(table >= 0.1, peak) if h[peak] >= 3 else None
    physical = (
        h[final].min() >= 8
        and table[final].max() < 0.1
        and overlap[final].max() < 0.05
        and up[final].min() >= 0.5
    )
    fn = batch["normal"][index]
    force_norm = np.linalg.norm(batch["forces"][index], axis=2)
    # Keep the historical 0.79 threshold at mu=0.8, scale proportionally at other levels.
    mu = float(batch["dot_object_mu"]) if "dot_object_mu" in batch else 0.8
    near = (fn >= 0.05) & (force_norm >= fn * np.sqrt(1.0 + (mu * (0.79 / 0.8)) ** 2))

    def ms(t):
        return round((times[t] - times[gate]) * 1000) if t is not None else None

    result = {
        "started": True,
        "strict_8": bool(base["strict_8"]),
        "physical": bool(physical),
        "drop": bool(back is not None and h[-1] < 1),
        "peak_cm": float(h[peak]),
        "hold_start_cm": float(h[hold]),
        "final_cm": float(h[-1]),
        "final_min_cm": float(h[final].min()),
        "loss_ms": ms(loss),
        "return_ms": ms(back),
        "min_end_up_ratio": float(up[final].min()),
        "mean_hold_normal_n": float(fn[hold:].sum(axis=1).mean()),
        "near_friction_at_hold": int((near[hold - 25 : hold - 5].mean(axis=0) >= 0.5).sum()),
    }
    if "dot_object_mu" in batch:
        result["near_friction_before_loss"] = (
            int((near[loss - 50 : loss].mean(axis=0) >= 0.5).sum())
            if loss is not None and loss - gate >= 50
            else None
        )
    if "position" in batch and "rotation" in batch:
        window = slice(gate, back + 1 if back is not None else None)
        position = batch["position"][index, window].astype(float)
        rotation = batch["rotation"][index, window].astype(float)
        cosine = ((rotation @ rotation[0].T).trace(axis1=1, axis2=2) - 1) / 2
        result["max_xy_mm"] = float(1000 * np.linalg.norm(position[:, :2] - position[0, :2], axis=1).max())
        result["max_rotation_deg"] = float(np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0))).max())
        if early_motion:
            # Evaluate the same physical time in both arms, irrespective of when the peak occurs.
            sample = gate + 100
            xy = batch["position"][index, sample, :2] - position[0, :2]
            relative = batch["rotation"][index, sample] @ rotation[0].T
            result["xy_200ms_mm"] = float(1000 * np.linalg.norm(xy))
            result["rotation_200ms_deg"] = float(
                np.rad2deg(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
            )
    return result


def early_comparison(done, contrasts):
    lines = [
        "",
        "### 상승 200 ms 시점의 움직임",
        "",
        "각 비교에서 두 조건 모두 상승을 시작하고 200 ms까지 지속 이탈이 시작되지 않은 사례만 모았다. 비교별 대상 수와 수평 이동량, 회전각의 중앙값을 표시한다.",
        "",
        "| 비교 | 포함/완료 | 수평 이동 (mm) | 회전각 (°) |",
        "|---|---:|---:|---:|",
    ]
    for a, b, label in contrasts:
        paired = [
            r
            for r in done
            if all(
                r[t + "_started"] and (r[t + "_loss_ms"] is None or r[t + "_loss_ms"] > 200) for t in (a, b)
            )
        ]
        cells = []
        for field in ("_xy_200ms_mm", "_rotation_200ms_deg"):
            cells.append(
                " → ".join(f"{np.median([r[t + field] for r in paired]):.2f}" for t in (a, b))
                if paired
                else "—"
            )
        lines.append(f"| {a} → {b} {label} | {len(paired)}/{len(done)} | {cells[0]} | {cells[1]} |")
    return lines


def factorial_report(done, *, xy_only=False):
    tags = "ABCDEF" if xy_only else "ABCD"
    if xy_only:
        contrasts = [
            ("A", "E", "수평 추종 추가"),
            ("C", "F", "수평 추종 추가"),
            ("E", "B", "회전 추종 추가"),
            ("F", "D", "회전 추종 추가"),
            ("A", "C", "힘 재분배"),
            ("E", "F", "힘 재분배"),
            ("B", "D", "힘 재분배"),
        ]
    else:
        contrasts = [
            ("A", "B", "위치 추종"),
            ("C", "D", "위치 추종"),
            ("A", "C", "힘 재분배"),
            ("B", "D", "힘 재분배"),
        ]
    lines = [
        "",
        "## 같은 사례에서 한 조건씩 변경한 결과",
        "",
        "전환 수는 모든 조건을 평가한 사례에서 계산한다. 8 cm 도달과 마지막 0.4초의 공식 성공을 구분한다.",
        "",
        "| 비교 | 8 cm 회복 | 8 cm 탈락 | 공식 성공 유지 | 신규 성공 | 신규 실패 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a, b, change in contrasts:
        reach = sum(r.get(a + "_peak_cm", 0) < 8 <= r.get(b + "_peak_cm", 0) for r in done)
        miss = sum(r.get(b + "_peak_cm", 0) < 8 <= r.get(a + "_peak_cm", 0) for r in done)
        pairs = [(r[a + "_strict_8"], r[b + "_strict_8"]) for r in done]
        kept = pairs.count((True, True))
        won = pairs.count((False, True))
        lost = pairs.count((True, False))
        lines.append(f"| {a} → {b} {change} | {reach} | {miss} | {kept} | {won} | {lost} |")
    if xy_only:
        lines.extend(early_comparison(done, contrasts))
    lines.extend(
        [
            "",
            "### 전체 구간에서 관측한 최대 이동과 회전",
            "",
            "각 사례에서 상승 시작부터 첫 탁자 복귀까지 물체 좌표계 원점의 최대 수평 이동과 최대 회전각을 측정했다. 탁자 복귀가 없으면 마지막 프레임까지 측정한다.",
            "",
            "| 조건 | 상승 개시 | 최대 수평 이동 중앙값 (mm) | 가장 큰 수평 이동 (mm) | 최대 회전각 중앙값 (°) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for tag in tags:
        started = [r for r in done if r[tag + "_started"]]
        if started:
            xy = [r[tag + "_max_xy_mm"] for r in started]
            angles = [r[tag + "_max_rotation_deg"] for r in started]
            lines.append(
                f"| {tag} | {len(started)} | {np.median(xy):.2f} | {max(xy):.2f} | {np.median(angles):.2f} |"
            )
    lines.append("")
    for hand in sorted({r["fingers"] for r in done}):
        group = [r for r in done if r["fingers"] == hand]
        results = " · ".join(f"{t} {sum(r[t + '_strict_8'] for r in group)}/{len(group)}" for t in tags)
        lines.append(f"- {hand}지 비교 완료 사례의 공식 성공　{results}")
    return lines


def summarize(root, jobs, results, write=False, *, conserve=False, abcd=False, xy=False):
    arms = {a.tag: a.label for a in design(conserve=conserve, abcd=abcd, xy=xy)}
    rows = [
        dict(case=j["case"], fingers=j["fingers"], **results.get((j["case"], j["fingers"]), {})) for j in jobs
    ]
    done = [r for r in rows if r.get("status") == "ok"]
    errors = sum(r.get("status") == "error" for r in rows)
    n = len(rows)

    def count(label):
        return sum(r.get(label, False) for r in done)

    def wins(before, after):
        return sum(not r[before] and r[after] for r in done)

    rates = " | ".join(f"{tag} {count(tag + '_strict_8')}/{n}" for tag in arms)
    print(f"Paired {len(done)}/{n} | errors {errors} | {rates}")
    if not write:
        return
    lines = [
        "# G 유지 중 낙하 사례의 위치 추종과 힘 재분배"
        if abcd or xy
        else "# G 유지 중 낙하 사례의 온라인 힘 재분배",
        "",
        f"기존 전체 DOT 성공 415/1,336건. 사전 선정한 낙하 {n}건 중 비교 완료 {len(done)}/{n}건, 오류 {errors}건, 대기 {n - len(done) - errors}건.",
        "대기와 오류도 계획 분모에 남긴다. 실패 사례만 선정했으므로 이 결과로 전체 성공률을 갱신하지 않는다.",
        "",
        "| 방식 | 3 cm 도달 | 5 cm 도달 | 8 cm 도달 | 상승 중 이탈 | 공식 성공 | 물리적 유지 | 탁자 복귀 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, title in arms.items():
        reached = [sum(r.get(tag + "_peak_cm", 0) >= cm for r in done) for cm in (3, 5, 8)]
        early = sum((r.get(tag + "_loss_ms") or np.inf) <= 1000 for r in done)
        heights = " | ".join(f"{a}/{n}" for a in reached)
        lines.append(
            f"| {title} | {heights} | {early}/{n} | {count(tag + '_strict_8')}/{n} | {count(tag + '_physical')}/{n} | {count(tag + '_drop')}/{n} |"
        )
    if abcd or xy:
        lines.extend(factorial_report(done, xy_only=xy))
    if conserve:
        recovered = sum(r.get("online_peak_cm", 0) < 8 <= r.get("conserved_peak_cm", 0) for r in done)
        regressed = sum(r.get("conserved_peak_cm", 0) < 8 <= r.get("online_peak_cm", 0) for r in done)
        retained = sum(r["online_strict_8"] and r["conserved_strict_8"] for r in done)
        errors_n = [r["conserved_max_total_deviation_n"] for r in done if r["qp_count"]]
        lines.extend(
            [
                "",
                "총합 보존 QP를 같은 실행의 상한 QP와 비교했다.",
                f"- 8 cm 도달을 회복한 사례 {recovered}건, 새로 도달에 실패한 사례 {regressed}건",
                f"- 공식 성공을 유지한 사례 {retained}건, 새로 성공한 사례 {wins('online_strict_8', 'conserved_strict_8')}건, 새로 실패한 사례 {wins('conserved_strict_8', 'online_strict_8')}건",
            ]
        )
        if errors_n:
            lines.append(
                f"- 총합 보존 조건에서 GPU에 전달한 목표 법선력 합과 초기 합의 최대 차이는 {max(errors_n):.3g} N이다. 실제 접촉력은 달라질 수 있다."
            )
    lines.extend(
        [
            "",
            "상승 중 이탈은 상승 명령 후 1초 이내에 시작해 20 ms 이상 지속된 첫 지정점 접촉 조건 위반이다.",
            "공식 성공은 기존 G 판정이다. 물리적 유지는 마지막 0.4초 동안 높이 8 cm 이상, 탁자 지지 0.1 N 미만, 간섭 0.05 N 미만, 전체 DOT 수직력 0.5mg 이상을 요구한다.",
            "탁자 복귀는 3 cm 이상 도달 후 최고점부터 탁자 지지 0.1 N 이상이 20 ms 이상 이어지고 최종 높이가 1 cm 미만인 경우다.",
            "",
            "각 셀의 값은 " + " → ".join(arms if abcd or xy else arms.values()) + " 순서다.",
            "",
            "| 사례 | 손 | 공식 성공 | 최고 높이 (cm) | 마지막 0.4초 최저 높이 (cm) | 첫 지속 이탈 (ms) |",
            "|---|---:|---|---|---|---|",
        ]
    )
    for r in rows:

        def compare(metric, r=r):
            def value(tag):
                x = r.get(tag + "_" + metric)
                if x is None:
                    return "—"
                if isinstance(x, bool):
                    return "성공" if x else "실패"
                return f"{x:.2f}" if isinstance(x, float) else str(x)

            return " → ".join(value(tag) for tag in arms)

        status = compare("strict_8") if r.get("status") == "ok" else r.get("status", "대기")
        lines.append(
            f"| {r['case']} | {r['fingers']} | {status} | {compare('peak_cm')} | {compare('final_min_cm')} | {compare('loss_ms')} |"
        )
    write_report(root, rows, lines)


def write_report(root, rows, lines):
    with TemporaryDirectory(dir=root) as temp:
        folder = Path(temp)
        with (folder / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)
        (folder / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        for p in folder.iterdir():
            p.replace(root / p.name)
