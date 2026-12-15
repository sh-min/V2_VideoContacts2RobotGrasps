"""Audit the published DOT benchmark or its original files. No model or simulation runs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "d_surface_v1" / "summary.csv"


def check(condition, context):
    if not condition:
        raise ValueError(f"Benchmark mismatch: {context}")


def verify_file(path, expected):
    check(hashlib.sha256(path.read_bytes()).hexdigest() == expected, path)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def indexed(records):
    table = {(r["case"], int(r["fingers"])): r for r in records}
    check(len(table) == len(records), "duplicate recording/hand")
    return table


def published(config):
    for name, expected in config["published_sha256"].items():
        verify_file(HERE / name, expected)
    verify_file(PREVIOUS, config["previous_summary_sha256"])
    previous = indexed([r for r in rows(PREVIOUS) if r["method"] == "D_surface"])
    current = indexed(rows(HERE / "summary.csv"))
    cases = {case for case, _ in current}
    check(
        len(cases) == 406 and len({r["object"] for r in current.values()}) == 94,
        "cohort",
    )
    check(
        current.keys()
        == previous.keys()
        == {(c, n) for c in cases for n in range(2, 6)},
        "coverage",
    )
    for key, row in current.items():
        check(row["previous_placed"] == previous[key]["placed"], key)
        check(
            row["candidates"] == row["placed"] == "True"
            and row["placement"] == "placed",
            key,
        )
        check(
            row["balanced"] in ("True", "False")
            and 0 <= float(row["max_move_mm"]) <= 10.00001,
            key,
        )
    for total in rows(HERE / "by_hand.csv"):
        group = [
            r for r in current.values() if total["fingers"] in ("all", r["fingers"])
        ]
        check(len(group) == int(total["planned"]), total)
        for field in ("previous_placed", "candidates", "placed", "balanced"):
            check(sum(r[field] == "True" for r in group) == int(total[field]), total)
    return current


def original(root, config, current):
    import numpy as np

    for name, expected in config["original_sha256"].items():
        verify_file(root / name, expected)
    for name in config["published_sha256"]:
        check(rows(root / name) == rows(HERE / name), name)
    results = json.loads((root / "completed.json").read_text())["results"]
    check(
        set(results) == {f"{case}/{n}f" for case, n in current}, "completion manifest"
    )
    for (case, n), row in current.items():
        key = f"{case}/{n}f"
        path = root / "dots" / key
        verify_file(path / "result.json", results[key])
        result = json.loads((path / "result.json").read_text())
        verify_file(path.parent / "source.json", result["source_sha256"])
        source = json.loads((path.parent / "source.json").read_text())
        pose_file = path.parent / "reference_pose.npy"
        verify_file(pose_file, source["files"]["reference_pose.npy"])
        pose = np.load(pose_file, allow_pickle=False)
        verify_file(path / "selection.json", result["selection_sha256"])
        verify_file(path / "targets.npz", result["targets_sha256"])
        check(
            result["case"] == case
            and result["fingers"] == n
            and result["selection"]["placed"],
            key,
        )
        check(str(result["selection"]["balanced"]) == row["balanced"], key)
        with np.load(path / "targets.npz", allow_pickle=False) as data:
            check(str(data["selection_sha256"]) == result["selection_sha256"], key)
            check(
                str(data["hand"]) == row["hand"]
                and len(set(data["finger_names"])) == n,
                key,
            )
            points, normals, centers = (
                data[k]
                for k in ("point_object", "normal_object", "aligned_centers_object_m")
            )
            check(
                all(
                    a.shape == (n, 3) and np.isfinite(a).all()
                    for a in (points, normals, centers)
                ),
                key,
            )
            i, j = np.triu_indices(n, 1)
            check(np.linalg.norm(centers[i] - centers[j], axis=1).min() >= 0.008, key)
            check((centers @ pose[2, :3] + pose[2, 3]).min() >= 0.004 - 1e-5, key)
    print(f"Verified {len(results)} original sets, {sum(n for _, n in current)} DOTs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--original", type=Path, help="Exact archived run folder, requires NumPy"
    )
    args = parser.parse_args()
    spec = json.loads((HERE / "config.json").read_text())
    records = published(spec)
    print(
        f"Published sets {len(records)}, balanced {sum(r['balanced'] == 'True' for r in records.values())}."
    )
    if args.original:
        original(args.original, spec, records)
