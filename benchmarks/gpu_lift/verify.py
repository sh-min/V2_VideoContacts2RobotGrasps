"""Verify published trial counts without the datasets, simulator or weights."""

import csv
import hashlib
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
HASHES = {
    "g_baseline.csv": "55735b755eedf49ac0a40e188c43ecb0b84f3313ce7af8bb57cba0dd2e5a1cc3",
    "frozen.csv": "9b364903e6507b54448a9a4a44ca7bfadbc6c8f449e96d683d8acb9145423fd4",
    "diagnostics.csv": "df1f40d7fc2bec922a857d7db5019c9ba5342a1e48e11ab4ee6e433bab81af3c",
}


def check(ok, context):
    if not ok:
        raise ValueError(f"Snapshot mismatch for {context}")


def read(name):
    path = HERE / name
    if name in HASHES:
        check(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == HASHES[name], name)
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def index(name):
    rows = read(name)
    result = {(r["case"], int(r["fingers"])): r for r in rows}
    check(len(rows) == len(result), name)
    return result


def summarize(rows, label, expected):
    counts = Counter(r[label] for r in rows)
    result = (counts["held"], sum(counts[k] for k in ("held", "lost", "failed", "no_start")), len(rows))
    check(result == expected, label)
    print(f"{label:18} held {result[0]}/{result[2]}  measured {result[1]}/{result[2]}")


def main():
    full = index("frozen.csv")
    diag = index("diagnostics.csv")
    stage = index("../dot_stage1_v1/summary.csv")
    check(full.keys() == stage.keys(), "Stage 1 cohort")
    check(
        all((r["fixed120_balanced"] == "yes") == (stage[k]["balanced"] == "True") for k, r in full.items()),
        "Stage 1 equilibrium",
    )
    check(Counter(n for _, n in full) == {n: 406 for n in range(2, 6)}, "hand counts")
    check(
        set(diag) == {k for k, r in full.items() if r["fixed120_dot"] in ("lost", "no_start")},
        "tracking cohort",
    )
    excluded = Counter(k[0].split("/")[0] for k, r in full.items() if r["hrdex_dot"] == "no_mass")
    missing = {r["object_id"]: int(r["all_hand_cases"]) for r in read("../hrdexdb_mass/missing.csv")}
    check(excluded == missing and sum(excluded.values()) == 288, "missing mass")
    known = [r for r in full.values() if r["hrdex_dot"] != "no_mass"]
    g = index("g_baseline.csv")
    check(set(g) == {k for k, r in full.items() if r["hrdex_dot"] != "no_mass"}, "G cohort")
    check(
        all(
            bool(r["under1_group"]) == (r["height_status"] == "below_3" and float(r["peak_cm"]) < 0.1)
            for r in g.values()
        ),
        "G submillimeter cohort",
    )
    for field, expected in [("dot_gpu", 477), ("hand_cpu", 342)]:
        check(sum(r[field] == "True" for r in g.values()) == expected, "G " + field)
    check(sum(r["dot_gpu"] == r["hand_cpu"] == "True" for r in g.values()) == 281, "G both")
    counts = Counter(r["under1_group"] for r in g.values())
    check(len(g) - counts[""] == 399 and counts["direction"] == 114, "G direction cohort")
    print(f"G DOT 477/{len(g)}  hand 342/{len(g)}  both 281/{len(g)}  direction 114/399")
    timing = [r for k, r in diag.items() if r["A_fixed"]]
    check(
        all(full[k]["fixed120_dot"] == "no_start" for k, r in diag.items() if r["A_fixed"]), "timing cohort"
    )
    for prefix, dot, hand in [
        ("settled", (437, 972, 1624), (267, 963, 1624)),
        ("fixed120", (502, 1618, 1624), (374, 1599, 1624)),
        ("hrdex", (398, 1335, 1336), (299, 1318, 1336)),
    ]:
        rows = known if prefix == "hrdex" else full.values()
        summarize(rows, prefix + "_dot", dot)
        summarize(rows, prefix + "_hand", hand)
    for label, result in [("tracking_B", (170, 1115, 1116)), ("tracking_C", (0, 1116, 1116))]:
        summarize(diag.values(), label, result)
    for label, start, held, valid in [
        ("A_fixed", 1, 0, 131),
        ("A_ready", 54, 0, 131),
        ("B_fixed", 83, 17, 130),
        ("B_ready", 115, 3, 131),
    ]:
        summarize(timing, label, (held, valid, 131))
        check(sum(r[label] in ("held", "lost") for r in timing) == start, label + " start")
    for stage_name, reference, paired, gains, losses in [
        ("dot", 431, 1331, 52, 85),
        ("hand", 311, 1314, 66, 78),
    ]:
        left, right = "fixed120_" + stage_name, "hrdex_" + stage_name
        valid = {"held", "lost", "failed", "no_start"}
        changes = Counter(
            (r[left] == "held", r[right] == "held") for r in known if r[left] in valid and r[right] in valid
        )
        check(sum(r[left] == "held" for r in known) == reference, left)
        check(
            (sum(changes.values()), changes[False, True], changes[True, False]) == (paired, gains, losses),
            right + " transitions",
        )
        print(f"{stage_name:18} matched {paired}/{len(known)}  gained {gains}  lost {losses}")


if __name__ == "__main__":
    main()
