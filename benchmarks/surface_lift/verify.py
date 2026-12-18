"""Recount published results and check that each replay uses the intended cases."""

import csv
import hashlib
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def check(ok, label):
    if not ok:
        raise ValueError(f"Unexpected benchmark data for {label}")


def read(name, *extra):
    rows = {}
    with (HERE / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["case"], int(row["fingers"]), *(row[k] for k in extra))
            check(key not in rows, (name, key))
            rows[key] = row
    return rows


def group(rows, *suffix):
    return {k[:2]: r for k, r in rows.items() if k[2:] == suffix}


def passing(rows, field, value="True"):
    return {k for k, r in rows.items() if r[field] == value}


def counts(rows, fields, expected):
    totals = tuple(len(passing(rows, f)) for f in fields.split())
    check(totals == expected, (fields, totals, expected))


def under8(rows, prefix=""):
    return passing(rows, prefix + "started") & passing(rows, prefix + "reach_8", "False")


def main():
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        content = (HERE / name).read_bytes().replace(b"\r\n", b"\n")
        check(hashlib.sha256(content).hexdigest() == digest, name)

    ref = read("../contact_studies/placement")
    surface = read("surface")
    cases = {case for case, _ in ref}
    check(len(cases) == 334 and ref.keys() == surface.keys(), "shared demonstrations")
    check(set(ref) == {(c, n) for c in cases for n in range(2, 6)}, "four hands")
    counts(surface, "F_placed F_balanced placed balanced G_dot G_both hand_cpu_strict",
           (1081, 631, 1281, 743, 415, 352, 0))
    check(passing(surface, "G_both") <= passing(surface, "G_dot") <= passing(surface, "placed"), "G")
    failed = passing(ref, "B_placed", "False")
    check(len(failed & passing(surface, "placed")) == 318, "B to G")
    check(passing(ref, "F_placed") == failed & passing(surface, "F_placed"), "B to F")
    print("Surface G   placed 1281/1336   DOT 415/1336   hand 352/415   both 352/1336")

    friction = read("friction", "mu")
    levels = {"0.8": (412, 428), "1.0": (488, 490), "1.2": (532, 522), "1.4": (554, 546)}
    check(len(friction) == len(ref) * len(levels), "friction levels")
    settle = read("settle")
    for mu, expected in levels.items():
        rows = group(friction, mu)
        check(rows.keys() == ref.keys() and passing(rows, "status", "ok") == set(settle), mu)
        counts(rows, "A_strict_8 C_strict_8", expected)
    check(passing(group(friction, "1.4"), "A_strict_8") == passing(settle, "old_success"), "frozen A")
    check(len(settle) == 1280, "settling sample")
    counts(settle, "A_strict_8 P_strict_8 Q_strict_8 Q_started Q_hand_and_strict_8", (553, 658, 664, 1239, 599))

    diag = read("diagnostics", "run", "mu", "arm")
    check(len(diag) == 3521 and all(k[:2] in ref for k in diag), "diagnostics")
    missing = {k for k, r in settle.items() if int(r["missing"]) > 0}
    for run, arm, n in [("dot_seating_G_zero86", "both", 21), ("settle_first_G_zero86", "Q", 25)]:
        sample = group(diag, run, "", arm)
        check(set(sample) == missing and len(sample) == 86, run)
        counts(sample, "strict_8", (n,))
    low = {k for k, r in settle.items() if r["Q_started"] == "True" and float(r["Q_peak_cm"]) < 1}
    priority = group(diag, "priority_lift_Q_under1cm", "", "H1")
    check(len(low) == 195 and set(priority) == low, "under 1 cm")
    counts(priority, "reach_8 strict_8", (5, 0))

    distance = read("distance")
    check(distance.keys() == ref.keys(), "distance population")
    check(passing(distance, "status", "ok") == passing(settle, "Q_started"), "distance replays")
    check(passing(distance, "archived10_strict_8") == passing(settle, "Q_strict_8"), "archived Q")
    counts(distance, "Q10_strict_8 Q15_strict_8 Q20_strict_8", (662, 734, 727))
    counts(distance, "Q15_started Q15_reach_8 Q15_hold_8 Q15_strict_3 Q15_strict_5", (1237, 983, 856, 759, 757))
    q15 = passing(distance, "Q15_strict_8")
    check(len(q15 & passing(settle, "hand_ok")) == 663, "closed pose and Q15")
    print("Strict 8 cm   Q10 662/1336   Q15 734/1336   Q20 727/1336")

    approach = read("approach", "arm")
    arms = {a: group(approach, a) for a in "ABCDEF"}
    pilot = set(arms["A"])
    short = under8(arms["D"])
    check(len(approach) == 1856 and len(pilot) == 383 and len(short) == 162, "sample sizes")
    check(pilot - q15 == under8(distance, "Q15_") and len(pilot & q15) == 129, "pilot selection")
    for a, expected in zip("ABCDEF", [(334, 106), (334, 106), (330, 106), (330, 116), (154, 17), (154, 16)]):
        check(set(arms[a]) == (pilot if a in "ABCD" else short), a)
        counts(arms[a], "placed strict_8", expected)
        print(f"Approach {a}   strict 8 cm {expected[1]}/{len(arms[a])}")

    limits = read("limits", "condition")
    sample = under8(arms["E"])
    check(len(limits) == 476 and len(sample) == 119, "limits population")
    outcomes = {}
    for name, expected in [
        ("base", (119, 0, 0, 0)), ("cap", (116, 31, 15, 10)),
        ("mu", (117, 3, 0, 0)), ("both", (114, 25, 13, 11)),
    ]:
        rows = group(limits, name)
        check(set(rows) == sample == passing(rows, "state", "done"), name)
        counts(rows, "started reach_8 hold_8 strict_8", expected)
        outcomes[name] = passing(rows, "strict_8")
        check(outcomes[name] <= passing(rows, "hold_8") <= passing(rows, "reach_8") <= passing(rows, "started"), name)
        plan = median(float(r["planned_up_ratio"]) for r in rows.values())
        actual = median(float(rows[k]["actual_up_ratio"]) for k in passing(rows, "started"))
        print(f"{name:5}   strict 8 cm {len(outcomes[name])}/119   upward/weight {plan:.3f} planned {actual:.3f} measured")
    check(len(outcomes["cap"] & outcomes["both"]) == 9, "paired recoveries")


if __name__ == "__main__":
    main()
