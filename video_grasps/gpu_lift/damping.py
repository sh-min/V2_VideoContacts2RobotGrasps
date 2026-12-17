"""Paired post-launch damping changes. Read the E baseline without rerunning it."""

import hashlib
import json

import numpy as np

from ..compare.full import read
from ..files import digest
from . import mass
from .force_qp import DAMPING_ARMS, check_preload
from .heights import LEVELS, score_trace
from .qp_study import ForceStudy, _rate


class DampingStudy(ForceStudy):
    extra_fields = (
        "normal_damping", "height_status", "peak_cm", "final_min_cm", "peak_ms", "table_return",
        *(f"{kind}_{cm}" for cm in LEVELS for kind in ("reach", "hold", "strict")),
    )

    def __init__(self, args, requested):
        stage_hash = self._prepare(args, requested)
        self.baseline = args.preload_baseline
        if self.root.is_relative_to(self.baseline) or self.baseline.is_relative_to(self.root):
            raise ValueError("Keep damping outputs separate from the E baseline")
        path = self.baseline / "config.json"
        cfg = read(path)
        plan = cfg.get("force_qp", {})
        expected = dict(self.settings, arms={"E": "HRDexDB"})
        if (
            any(plan.get(k) != v for k, v in expected.items())
            or "preload_n" not in plan
            or cfg.get("initial_pose") != "stage1_reference"
            or cfg.get("inputs", {}).get("completed.json") != stage_hash
            or cfg.get("mass_source", {}).get("sha256") != mass.SHA256
            or cfg.get("alpha") != 0.25
            or cfg.get("hand_substeps") != 8
            or not cfg.get("hybrid")
            or cfg.get("stage") != "both"
            or not set(self.pairs) <= {tuple(key) for key in cfg["pairs"]}
        ):
            raise ValueError("Expected an E baseline with matching stage, mass, QP and hand settings")
        check_preload(plan["preload_n"])
        self.run_arms = tuple(args.arms)
        self.qp_arms = ("E", *self.run_arms)
        self.data = {arm: {} for arm in self.qp_arms}
        self.settings.update(
            arms={a: "HRDexDB" for a in self.run_arms},
            damping={a: DAMPING_ARMS[a] for a in self.run_arms},
            preload_n=plan["preload_n"],
            baseline=str(self.baseline),
            baseline_config_sha256=digest(path),
        )
        # Fingerprint only the requested cohort. Include E errors in the denominator.
        fingerprint = hashlib.sha256()
        for key in self.pairs:
            name, n = key
            source = self.baseline / "E" / "pairs" / name / f"{n}f.json"
            raw = source.read_bytes()
            row = json.loads(raw)
            self.validate("E", key, row)
            self.data["E"][key] = row
            fingerprint.update(hashlib.sha256(raw).digest())
            heights = [row.get(k) for k in self.extra_fields]
            fingerprint.update(json.dumps(heights, allow_nan=False).encode())
        self.settings["baseline_pairs_sha256"] = fingerprint.hexdigest()
        count = len(self.pairs)
        held = sum(r.get("dot_gpu") is True for r in self.data["E"].values())
        print(
            f"E (read only) {held}/{count} DOT held | {count}/{len(requested)} cases with mass | "
            f"{' '.join(self.run_arms)} | {count * len(self.run_arms)} planned"
        )

    def validate(self, arm, key, row):
        if (row["case"], row["fingers"]) != key:
            raise ValueError(f"Wrong damping case for {arm} {key}")
        if row["status"] != "ready":
            row["height_status"] = "error" if row.get("dot_error") else "unmeasured"
            return
        mode = "absolute" if arm == "E" else DAMPING_ARMS[arm]
        if (
            row.get("arm") != arm
            or row.get("normal_damping", "absolute") != mode
            or row.get("object_mass_kg") != self.kg(key)
            or row.get("planner_mass_kg") != self.kg(key)
            or row.get("preload_n") != self.settings["preload_n"]
            or row.get("trials") != 1
            or not row.get("stage1_sha256")
            or not row.get("physical_sha256")
            or len(row.get("normal_loads_n", [])) != key[1]
        ):
            raise ValueError(f"Invalid damping checkpoint for {arm} {key}")
        row["normal_damping"] = mode
        if arm != "E":
            other = self.data["E"][key]
            if other["status"] == "ready" and (
                any(row[k] != other[k] for k in ("stage1_sha256", "physical_sha256", "initial_balanced"))
                or not np.allclose(row["normal_loads_n"], other["normal_loads_n"], rtol=0, atol=1e-8)
            ):
                raise ValueError(f"Changed E sites, physics or force plan for {arm} {key}")
        if row.get("dot_error"):
            row["height_status"] = "error"
            return
        score_trace(self.baseline if arm == "E" else self.root, arm, key, row, mode)

    def report(self):
        total = len(self.pairs)
        lines = [
            "# DOT 인양 중 법선 감쇠 비교", "",
            f"요청 {self.metadata['original_count']}건 중 질량이 있는 {total}건이 각 조건의 분모다. "
            f"E의 손끝별 압착력 기준은 {self.settings['preload_n']:g} N이다.",
            "E는 기존 절대속도 감쇠, G는 목표 인양 속도 기준, F는 법선 감쇠 제거, H는 물체에 고정된 접촉점 속도 기준이다.",
            "인양 개시 전에는 모든 조건이 E와 같다. 각 조건은 독립적으로 실행한다. 미처리와 오류도 전체 분모에 포함한다.",
            "로봇손 성공에는 DOT 실패 후 진단도 포함한다. 두 단계가 모두 성공한 경우는 별도로 센다.", "",
            "| 조건 | 처리/전체 | 오류 | 개시/전체 | DOT 성공/전체 | 손 성공/전체 | 두 단계 성공/전체 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for arm, records in self.data.items():
            rows = list(records.values())
            errors = sum(bool(r.get("dot_error") or r.get("hand_error")) for r in rows)
            scores = [sum(r.get(k) is True for r in rows) for k in ("lift_started", "dot_gpu", "hand_cpu")]
            scores.append(sum(r.get("dot_gpu") is True and r.get("hand_cpu") is True for r in rows))
            lines.append(f"| {arm} | {len(rows)}/{total} | {errors} | " +
                         " | ".join(_rate(s, total) for s in scores) + " |")
        lines += [
            "", "## 물체 최저점 높이", "",
            "3 cm 미만은 실패다. 각 기준은 누적이며 유지는 마지막 0.4초 전체를 검사한다. "
            "8 cm에서 접촉과 지지까지 유지해야 기존 DOT 성공으로 센다.", "",
            "| 조건 | 높이 | 도달/전체 | 높이 유지/전체 | 높이·접촉·지지 유지/전체 |",
            "|---|---:|---:|---:|---:|",
        ]
        for arm, records in self.data.items():
            for cm in LEVELS:
                counts = [sum(bool(r.get(f"{k}_{cm}")) for r in records.values())
                          for k in ("reach", "hold", "strict")]
                lines.append(f"| {arm} | ≥ {cm} cm | " + " | ".join(_rate(s, total) for s in counts) + " |")
        base = self.data["E"]
        lines += [
            "", "## 인양 개시 판정 점검", "",
            "감쇠 변경은 인양 개시 후에만 적용한다. 개시 판정이 달라진 사례는 따로 센다. "
            "양쪽 모두 개시한 사례에서는 DOT 성공 변화만 비교한다.", "",
            "| 조건 | 공통 판정/전체 | E만 개시 | 해당 조건만 개시 | 양쪽 개시 | E 성공/양쪽 개시 | 해당 조건 성공/양쪽 개시 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for arm in self.run_arms:
            valid = [(base[k], r) for k, r in self.data[arm].items()
                     if base[k].get("lift_started") is not None and r.get("lift_started") is not None]
            left = sum(e["lift_started"] and not r["lift_started"] for e, r in valid)
            right = sum(r["lift_started"] and not e["lift_started"] for e, r in valid)
            both = [(e, r) for e, r in valid if e["lift_started"] and r["lift_started"]]
            rates = [_rate(sum(pair[i]["dot_gpu"] is True for pair in both), len(both)) for i in (0, 1)]
            lines.append(
                f"| {arm} | {len(valid)}/{total} | {left} | {right} | {len(both)} | {rates[0]} | {rates[1]} |"
            )
        lines += [
            "", "## E와 같은 사례에서의 변화", "",
            "유지율과 복구율의 분모는 각각 E에서 성공한 전체 사례와 실패한 전체 사례다. "
            "성공에서 실패로 바뀐 건수는 양쪽 모두 판정된 경우에만 센다. "
            "단거리 낙하는 E에서 1 mm 이상 3 cm 미만까지 들고 탁자에 다시 닿은 사례다.", "",
            "| 대상 | 조건 | 지표 | 성공/전체 | 공통 판정/전체 | 성공 유지 | 실패 복구 | 성공→실패 |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
        short = [k for k, r in base.items() if r["height_status"] == "below_3"
                 and r["peak_cm"] >= 0.1 and r["table_return"]]
        for label, keys in [*self.groups(), ("단거리 낙하", short)]:
            if not keys:
                continue
            for arm in self.run_arms:
                for field, title in (("dot_gpu", "DOT"), ("hand_cpu", "손")):
                    pairs = [(base[k].get(field), self.data[arm].get(k, {}).get(field)) for k in keys]
                    valid = sum(a is not None and b is not None for a, b in pairs)
                    success = sum(b is True for a, b in pairs)
                    rates = [_rate(pairs.count((a, True)), sum(x is a for x, _ in pairs)) for a in (True, False)]
                    lines.append(
                        f"| {label} | {arm} | {title} | {_rate(success, len(keys))} | {valid}/{len(keys)} | "
                        f"{rates[0]} | {rates[1]} | {pairs.count((True, False))} |"
                    )
        lines += ["", "[사례별 비교](comparison.csv)"]
        return "\n".join(lines) + "\n"
