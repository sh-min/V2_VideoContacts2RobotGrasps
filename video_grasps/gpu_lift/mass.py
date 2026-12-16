"""Compare the pinned HRDexDB masses with archived 120 g no-settle trials."""

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from ..compare.full import read
from ..files import digest

REVISION = "cf972925eab6645202b53e79385ea5ce84c787a6"
CATALOG = Path("data/hrdexdb/object_masses.json")
SHA256 = "44440c9a89c54e6821b49db4a86f9d85534622b7527c691016fc911072130a28"
BASELINE = Path("runs/gpu_frozen_both_hybrid_no_settle")
METRICS = {
    "initial_balanced": "정적 평형",
    "lift_started": "DOT 상승 개시",
    "dot_gpu": "DOT 인양",
    "hand_cpu": "로봇손 인양",
}


def load_masses(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Unexpected HRDexDB mass file. See GPU_LIFT.md for the pinned revision.")
    values = {}
    for row in json.loads(raw):
        name, kg = row["object_id"], row["mass_kg"]
        if (
            not isinstance(name, str)
            or not name
            or name in values
            or (kg is not None and (type(kg) not in (int, float) or not math.isfinite(kg) or kg <= 0))
        ):
            raise ValueError(f"Invalid HRDexDB mass record for {name}")
        values[name] = kg
    return values


def _archived(key):
    name, n = key
    row = read(BASELINE / "pairs" / name / f"{n}f.json")
    if (row["case"], row["fingers"]) != key or row.get("object_mass_kg", 0.12) != 0.12:
        raise ValueError(f"Invalid 120 g reference for {key}")
    summary = {metric: row.get(metric) for metric in METRICS}
    if row.get("dot_error"):
        summary.update(dot_gpu=None, hand_cpu=None, lift_started=None)
    elif row.get("dot_gpu") is not None:
        # Some old records have no hand replay. Use the actual DOT commands.
        folder = BASELINE / row["traces"] / "dot/gpu"
        trials = read(folder / "summary.json")["trials"]
        if len(trials) != row["trials"] or any(t["success"] for t in trials) != row["dot_gpu"]:
            raise ValueError(f"Invalid 120 g trial log for {key}")
        summary["lift_started"] = any(t["lift_command_started"] for t in trials)
    if row.get("hand_error"):
        summary["hand_cpu"] = None
    return summary


def _name(key):
    return key[0].partition("/")[0]


class MassComparison:
    """Keep every known-mass case, regardless of the archived success or error."""

    def __init__(self, args, requested):
        if args.output.is_relative_to(BASELINE.resolve()):
            raise ValueError("Mass outputs must be outside the archived 120 g run")
        path = BASELINE / "config.json"
        cfg = read(path)
        available = {tuple(key) for key in cfg["pairs"]}
        if (
            cfg["mode"] != "frozen"
            or cfg["stage"] != "both"
            or not cfg["hybrid"]
            or cfg.get("initial_pose") != "stage1_reference"
            or "mass_source" in cfg
            or cfg["alpha"] != 0.25
            or cfg["hand_substeps"] != 8
            or cfg["gpu_only"]
            or Path(cfg["input"]).resolve() != args.input
            or cfg["inputs"]["completed.json"] != digest(args.input / "completed.json")
            or not set(requested) <= available
        ):
            raise ValueError("Expected the paired 120 g no-settle baseline with the same Stage 1 inputs")
        values = load_masses(CATALOG)
        objects = Counter(map(_name, requested))
        unknown = objects.keys() - values.keys()
        if unknown:
            raise ValueError(f"Unmatched HRDexDB object IDs: {sorted(unknown)}")
        self.masses = {name: values[name] for name in objects if values[name] is not None}
        self.missing = {name: objects[name] for name in sorted(objects) if values[name] is None}
        self.pairs = [key for key in requested if _name(key) in self.masses]
        if not self.pairs:
            raise ValueError("All requested objects lack HRDexDB mass labels")
        self.control = {key: _archived(key) for key in self.pairs}
        self.metadata = {
            "revision": REVISION,
            "sha256": SHA256,
            "source": "HRDexDB/HRDexDB/metadata/object_masses.json",
            "mass_kg": self.masses,
            "missing_cases_by_object": self.missing,
            "original_count": len(requested),
            "control": str(BASELINE.resolve()),
            "control_config_sha256": digest(path),
            "control_metrics_sha256": hashlib.sha256(
                json.dumps(list(self.control.values()), sort_keys=True).encode()
            ).hexdigest(),
        }
        print(
            f"HRDexDB mass | {len(self.masses)}/{len(objects)} objects | {len(self.pairs)}/{len(requested)} cases | missing {sum(self.missing.values())}"
        )
        print(
            "120 g control on this subset:",
            {field: sum(r[field] is True for r in self.control.values()) for field in METRICS},
        )

    def validate_resume(self, done):
        for key, row in done.items():
            if row["status"] == "ready" and row.get("object_mass_kg") != self.masses[_name(key)]:
                raise ValueError(f"Wrong mass checkpoint for {key}")

    def publish(self, root, done):
        total = len(self.pairs)
        full = self.metadata["original_count"]
        lines = [
            "# HRDexDB 물체별 질량과 120 g 고정 질량 비교",
            "",
            f"대상 {total}/{full}건 중 {len(done)}건 처리. 질량이 없는 {len(self.missing)}종 {full - total}건은 두 조건에서 제외했다.",
            "두 조건은 같은 1단계 DOT과 초기 자세를 사용한다. 물체별 질량은 물리 계산과 하중 후보 선정에 모두 제공했다.",
            "120 g 열은 기존 실행의 기록이다. 각 성공률의 분모는 해당 그룹의 전체 대상 수다.",
            "공통 판정과 성공 변화는 두 조건 모두 측정된 사례만 센다. 오류와 미측정은 실패로 간주하지 않는다.",
            "",
            "| 대상 | 단계 | 120 g 성공/대상 | HRDexDB 성공/대상 | 공통 판정/대상 | 실패→성공 | 성공→실패 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        groups = [("전체", self.pairs)]
        groups.extend(
            (f"{n}지", [k for k in self.pairs if k[1] == n]) for n in sorted({k[1] for k in self.pairs})
        )
        for label, keys in groups:
            size = len(keys)
            for field, title in METRICS.items():
                vals = [(self.control[key][field], done.get(key, {}).get(field)) for key in keys]
                a, b = (sum(x[i] is True for x in vals) for i in (0, 1))
                common = Counter((x, y) for x, y in vals if x is not None and y is not None)
                lines.append(
                    f"| {label} | {title} | {a}/{size} ({100 * a / size:.1f}%) | {b}/{size} ({100 * b / size:.1f}%) | {sum(common.values())}/{size} | {common[False, True]} | {common[True, False]} |"
                )
        lines += ["", "[대상별 비교](mass_comparison.csv) · [측정 수와 오류](report.md)"]
        if self.missing:
            lines += ["", "## 질량 미제공 물체와 제외 건수", ""]
            lines.extend(f"- {name} {count}건" for name, count in self.missing.items())
        with TemporaryDirectory(dir=root) as tmp:
            folder = Path(tmp)
            md = folder / "mass_comparison.md"
            md.write_text("\n".join(lines) + "\n", encoding="utf-8")
            table = folder / "mass_comparison.csv"
            with table.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "case",
                        "fingers",
                        "mass_kg",
                        "status",
                        *[f"{m}_{k}" for m in ("fixed120", "hrdex") for k in METRICS],
                        "dot_error",
                        "hand_error",
                        "hand_status",
                    ]
                )
                for key, base in self.control.items():
                    row = done.get(key, {})
                    writer.writerow(
                        [
                            *key,
                            self.masses[_name(key)],
                            row.get("status", "pending"),
                            *[r.get(k) for r in (base, row) for k in METRICS],
                            row.get("dot_error"),
                            row.get("hand_error"),
                            row.get("hand_status"),
                        ]
                    )
            for file in (table, md):
                file.replace(root / file.name)
