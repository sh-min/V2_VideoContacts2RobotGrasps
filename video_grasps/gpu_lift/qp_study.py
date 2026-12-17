"""Frozen mass and normal preload comparisons with a common case denominator."""

import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from ..compare.full import read
from ..files import digest
from . import mass
from .force_qp import ForceSettings, planning_mass

SNAPSHOT = Path("benchmarks/gpu_lift/frozen.csv")
STAGE1 = Path("benchmarks/dot_stage1_v1/config.json")
ARMS = ("C", "D")
METRICS = {"lift_started": "DOT 상승 개시", "dot_gpu": "DOT 인양", "hand_cpu": "로봇손 인양"}


def _archive(data, prefix):
    dot, hand = data[prefix + "_dot"], data[prefix + "_hand"]
    return {
        "lift_started": {"held": True, "lost": True, "no_start": False, "error": None}[dot],
        "dot_gpu": {"held": True, "lost": False, "no_start": False, "error": None}[dot],
        "hand_cpu": {"held": True, "failed": False, "no_clear_start": None, "error": None}[hand],
    }


def _rate(num, den):
    return f"{num}/{den} ({100 * num / den:.1f}%)" if den else "—"


def _group_lines(label, keys, data):
    labels = "ABCDE" if "E" in data else "ABCD"
    for field, title in METRICS.items():
        columns = [[data[arm].get(k, {}).get(field) for k in keys] for arm in labels]
        common = Counter((a, b) for a, b in zip(*columns[-2:]) if a is not None and b is not None)
        scores = [_rate(v.count(True), len(keys)) if v.count(None) < len(keys) else "—" for v in columns]
        yield (
            f"| {label} | {title} | "
            + " | ".join(scores)
            + f" | {sum(common.values())}/{len(keys)} | {common[False, True]} | {common[True, False]} |"
        )


class ForceStudy:
    """The simulation mass, sites and reference pose are independent of the planner input."""

    def __init__(self, args, requested):
        stage_hash = self._prepare(args, requested)
        self.run_arms = ARMS
        self.qp_arms = ARMS
        if args.preload:
            self._load_controls(args.qp_baseline, stage_hash, args.preload_n)
            self.run_arms = ("E",)
            self.qp_arms = (*ARMS, "E")
        print(
            f"QP | {len(self.masses)} objects | {len(self.pairs)}/{len(requested)} per arm | "
            f"{sum(self.metadata['missing_cases_by_object'].values())} missing mass | "
            f"{len(self.run_arms) * len(self.pairs)} planned"
        )
        if args.preload:
            print(
                f"E only | HRDexDB | normal target {args.preload_n:g} N per DOT | C/D read from {args.qp_baseline}"
            )
        else:
            print("Simulation: HRDexDB in both arms. Planner C: 120 g, D: HRDexDB.")

    def _prepare(self, args, requested):
        self.root = args.output
        for archive in (mass.BASELINE, Path(str(mass.BASELINE) + "_hrdex_mass")):
            if self.root.is_relative_to(archive.resolve()):
                raise ValueError("Keep QP outputs outside the archived A/B runs")
        stage_hash = read(STAGE1)["original_sha256"]["completed.json"]
        if digest(args.input / "completed.json") != stage_hash:
            raise ValueError("QP comparison requires the same frozen Stage 1 manifest as A/B")
        with SNAPSHOT.open(encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        archived = {(r["case"], int(r["fingers"])): r for r in rows}
        if len(archived) != len(rows) or not set(requested) <= archived.keys():
            raise ValueError("Missing or repeated cases in the A/B benchmark")
        labels = mass.load_masses(mass.CATALOG)
        self.masses, self.pairs = {}, []
        self.data = {k: {} for k in "ABCD"}
        missing = Counter()
        for key in requested:
            obj = key[0].partition("/")[0]
            entry = archived[key]
            if obj not in labels or (labels[obj] is None) != (entry["hrdex_dot"] == "no_mass"):
                raise ValueError(f"Mass catalog and archive disagree for {key}")
            if labels[obj] is None:
                missing[obj] += 1
                continue
            self.masses[obj] = labels[obj]
            self.pairs.append(key)
            self.data["A"][key] = _archive(entry, "fixed120")
            self.data["B"][key] = _archive(entry, "hrdex")
        if not self.pairs:
            raise ValueError("All requested objects lack HRDexDB mass labels")
        self.metadata = {
            "revision": mass.REVISION,
            "sha256": mass.SHA256,
            "mass_kg": self.masses,
            "original_count": len(requested),
            "missing_cases_by_object": dict(missing),
        }
        self.settings = dict(
            **asdict(ForceSettings()),
            arms={"C": "120g", "D": "HRDexDB"},
            trials=1,
            archive_sha256=digest(SNAPSHOT),
        )
        return stage_hash

    def _load_controls(self, root, stage_hash, preload_n):
        """Read every paired C/D result, including recorded errors, without filtering E."""
        if self.root.is_relative_to(root) or root.is_relative_to(self.root):
            raise ValueError("Keep E outputs separate from the C/D baseline")
        path = root / "config.json"
        cfg = read(path)
        if (
            cfg.get("force_qp") != self.settings
            or cfg.get("initial_pose") != "stage1_reference"
            or cfg.get("inputs", {}).get("completed.json") != stage_hash
            or cfg.get("mass_source", {}).get("sha256") != mass.SHA256
            or cfg.get("alpha") != 0.25
            or cfg.get("hand_substeps") != 8
            or not cfg.get("hybrid")
            or cfg.get("stage") != "both"
            or not set(self.pairs) <= {tuple(key) for key in cfg["pairs"]}
        ):
            raise ValueError(
                "E requires paired C/D runs with the same sites, mass catalog and QP settings"
            )
        fingerprint = hashlib.sha256()
        for arm in ARMS:
            records = {}
            for key in self.pairs:
                name, n = key
                file = root / arm / "pairs" / name / f"{n}f.json"
                if not file.is_file():
                    raise ValueError(f"Missing archived result: {file}")
                raw = file.read_bytes()
                row = json.loads(raw)
                if (row["case"], row["fingers"]) != key:
                    raise ValueError(f"Wrong archived case in {file}")
                fingerprint.update(hashlib.sha256(raw).digest())
                records[key] = row
            self.register(arm, records)
        self.data["E"] = {}
        self.settings.update(
            arms={"E": "HRDexDB"},
            preload_n=preload_n,
            baseline=str(root),
            baseline_config_sha256=digest(path),
            baseline_pairs_sha256=fingerprint.hexdigest(),
        )

    def kg(self, key):
        return self.masses[key[0].partition("/")[0]]

    def register(self, arm, records):
        self.data[arm] = records
        for key, row in records.items():
            self.validate(arm, key, row)

    def validate(self, arm, key, row):
        if row["status"] != "ready":
            return
        if (
            row.get("arm") != arm
            or row.get("object_mass_kg") != self.kg(key)
            or row.get("planner_mass_kg") != planning_mass(arm, self.kg(key))
            or row.get("preload_n") != (self.settings["preload_n"] if arm == "E" else None)
            or row.get("trials") != 1
            or not row.get("stage1_sha256")
            or not row.get("physical_sha256")
        ):
            raise ValueError(f"Invalid QP checkpoint for {arm} {key}")
        other = self.data["C" if arm == "D" else "D"].get(key, {})
        if other.get("status") == "ready" and any(
            row[k] != other[k] for k in ("stage1_sha256", "physical_sha256", "initial_balanced")
        ):
            raise ValueError(f"Unpaired frozen contacts or simulation for {key}")

    def groups(self):
        yield "전체", self.pairs
        for n in sorted({k[1] for k in self.pairs}):
            yield f"{n}지", [k for k in self.pairs if k[1] == n]
        yield from self.mass_groups()

    def mass_groups(self):
        for label, test in (
            ("120 g 미만", lambda x: x < 0.12),
            ("120 g", lambda x: x == 0.12),
            ("120 g 초과", lambda x: x > 0.12),
        ):
            keys = [k for k in self.pairs if test(self.kg(k))]
            if keys:
                yield label, keys

    def recovery_lines(self):
        """Track the original regression and gain sets without selecting which cases to run."""
        yield ""
        yield "## C에서 D로 바뀐 사례의 E 결과"
        yield ""
        yield "| 대상 | 항목 | C·D 결과 | E 성공/대상 | E 판정/대상 |"
        yield "|---|---|---|---:|---:|"
        for group, cohort in [("전체", self.pairs), *self.mass_groups()]:
            for field in ("dot_gpu", "hand_cpu"):
                for label, source in (("C 성공 → D 실패", True), ("C 실패 → D 성공", False)):
                    results = [
                        self.data["E"].get(k, {}).get(field)
                        for k in cohort
                        if self.data["C"][k].get(field) is source
                        and self.data["D"][k].get(field) is (not source)
                    ]
                    if not results:
                        continue
                    measured = len(results) - results.count(None)
                    rate = _rate(results.count(True), len(results)) if measured else "—"
                    yield f"| {group} | {METRICS[field]} | {label} | {rate} | {measured}/{len(results)} |"

    def report(self):
        total = len(self.pairs)
        original = self.metadata["original_count"]
        preload = self.settings.get("preload_n")
        pair = "D·E" if preload is not None else "C·D"
        lines = [
            "# 손끝 압착력 기준값 비교" if preload is not None else "# 질량 입력과 접촉력 최적화",
            "",
            f"요청한 {original}건 중 질량이 있는 {total}건을 각 조건에서 평가한다. 질량 미제공 {original - total}건은 모두 제외했다.",
            "A는 120 g, B는 물체별 질량을 사용한 기존 다중 후보 실험이다. C와 D는 모두 물체별 질량으로 시뮬레이션한다.",
            "C는 120 g, D는 물체별 질량을 QP에 입력한다. 각 사례에서 한 번씩 인양한다.",
            (
                f"E는 D와 같은 물체별 질량을 쓰고 모든 DOT에 {preload:g} N의 법선력 기준값을 둔다. A~D는 기존 기록이다."
                if preload is not None
                else "질량 입력의 효과는 C와 D로 비교한다."
            ),
            f"성공률의 분모는 각 그룹의 전체 계획 건수다. {pair} 양쪽에서 판정된 사례만 성공 변화에 포함한다.",
            "판정된 사례가 없으면 —로 표시한다. 실행 중인 조건에는 아직 처리하지 않은 사례도 분모에 포함된다.",
            "로봇손은 DOT 인양 실패 후의 진단 실행도 포함한다. 두 단계가 모두 성공한 건수는 아래에 따로 표시한다.",
            "",
            "| 대상 | 항목 | "
            + " | ".join(self.data)
            + f" | {pair} 공통 판정 | 실패→성공 | 성공→실패 |",
            "|---|---|" + "---:|" * (len(self.data) + 3),
        ]
        for label, keys in self.groups():
            lines.extend(_group_lines(label, keys, self.data))
        lines += [
            "",
            "## 처리 상태와 제어 한계",
            "",
            "| 조건 | 처리/계획 | 오류 | DOT 판정/계획 | 손 판정/계획 | 두 단계 성공/계획 | 손 성공/DOT 성공 | 2.5 N 초과 명령/손끝 명령 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for arm in self.qp_arms:
            rows = list(self.data[arm].values())
            errors = sum(bool(r.get("dot_error") or r.get("hand_error")) for r in rows)
            measured = [sum(r.get(k) is not None for r in rows) for k in ("dot_gpu", "hand_cpu")]
            lifted = [r for r in rows if r.get("dot_gpu")]
            both = sum(r.get("hand_cpu") is True for r in lifted)
            clipped = _rate(
                sum(r.get("tip_clipped", 0) for r in rows), sum(r.get("tip_commands", 0) for r in rows)
            )
            lines.append(
                f"| {arm} | {len(rows)}/{total} | {errors} | {measured[0]}/{total} | {measured[1]}/{total} | "
                f"{_rate(both, total)} | {_rate(both, len(lifted))} | {clipped} |"
            )
        lines += [
            "",
            "손끝 명령은 압착·상승·유지 중 PI 보정 직후의 힘 벡터를 손가락별로 센다. 관절 구동기 포화는 별도로 기록한다.",
            "",
            "[사례별 비교](comparison.csv)"
            + "".join(f" · [{a} 상세]({a}/report.md)" for a in self.run_arms),
        ]
        if preload is not None:
            lines.extend(self.recovery_lines())
        return "\n".join(lines) + "\n"

    def publish(self, folder, records):
        if folder.parent != self.root or records is not self.data[folder.name]:
            raise ValueError("QP output and registered records differ")
        fields = [
            "status",
            "planner_mass_kg",
            "required_up_n",
            "normal_loads_n",
            "normal_at_cap",
            "force_residual_n",
            "torque_residual_nm",
            "hand_reference",
            "hand_status",
            "tip_commands",
            "tip_clipped",
            "tip_clipped_by_finger",
            "tip_clipped_excess_n",
            "tip_peak_request_n",
            "saturation_frames",
            "dot_error",
            "hand_error",
        ]
        names = [(arm, k) for arm in self.data for k in METRICS]
        names.extend((arm, k) for arm in self.qp_arms for k in fields)
        if "E" in self.data:
            names.extend([("E", "preload_n"), ("E", "normal_at_floor")])
        names.extend((arm, key) for arm in self.data for key in getattr(self, "extra_fields", ()))
        with TemporaryDirectory(dir=self.root) as tmp:
            table, md = Path(tmp) / "comparison.csv", Path(tmp) / "comparison.md"
            with table.open("w", encoding="utf-8-sig", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(
                    ["case", "fingers", "object_mass_kg", *(f"{arm}_{k}" for arm, k in names)]
                )
                for key in self.pairs:
                    writer.writerow(
                        [*key, self.kg(key), *(self.data[a].get(key, {}).get(k) for a, k in names)]
                    )
            md.write_text(self.report(), encoding="utf-8")
            for path in table, md:
                path.replace(self.root / path.name)
