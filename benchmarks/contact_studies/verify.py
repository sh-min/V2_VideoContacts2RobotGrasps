"""Check the completed lift and static placement cohorts with the standard library."""

import csv
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check(ok, label):
    if not ok:
        raise ValueError(f"Unexpected benchmark data for {label}")


def read(name, digest=None):
    path = HERE / name
    if digest:
        data = path.read_bytes().replace(b"\r\n", b"\n")
        check(hashlib.sha256(data).hexdigest() == digest, name)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    pairs = {(r["case"], int(r["fingers"])): r for r in rows}
    check(len(rows) == len(pairs) == 1336, name)
    return pairs


def keys(rows, field, value="True"):
    return {k for k, row in rows.items() if row[field] == value}


def measured(rows, field):
    return keys(rows, field) | keys(rows, field, "False")


def main():
    lift = read("lift.csv", "26f4f555dfc0344001fa6c535ec6feaea789f715e77e4703764e24f9edfef1c8")
    pose = read("placement.csv", "6e657f8caa4a052138bfe89222d43156f8672c76556255d0574902809a20482d")
    baseline = read("../gpu_lift/g_baseline.csv")
    cohort = set(lift)
    cases = {case for case, _ in cohort}
    check(cohort == set(pose) == set(baseline), "shared cohort")
    check(cohort == {(case, n) for case in cases for n in range(2, 6)}, "four hands per demonstration")
    for field in ("dot_gpu", "hand_cpu"):
        check(all(r["G_" + field] == baseline[k][field] for k, r in lift.items()), field)

    expected = {
        "C": (301, 186), "D": (237, 116), "E": (379, 242), "F": (452, 272),
        "G": (477, 281), "H": (441, 268), "I": (569, 240),
    }
    for arm, counts in expected.items():
        dot = keys(lift, arm + "_dot_gpu")
        both = dot & keys(lift, arm + "_hand_cpu")
        check((len(dot), len(both)) == counts, arm)
        print(f"Lift {arm}  DOT {len(dot)}/{len(cohort)}  both {len(both)}/{len(cohort)}")

    i_dot = keys(lift, "I_dot_gpu")
    i = i_dot & keys(lift, "I_hand_cpu")
    j = keys(lift, "J_success")
    check(measured(lift, "J_success") == i_dot, "J cohort")
    check((len(i & j), len(j - i), len(i - j)) == (225, 102, 15), "I to J")
    print(f"Hand J  {len(j)}/{len(i_dot)}  both {len(j)}/{len(cohort)}")
    common = i_dot - j
    for arm, count in zip("KLM", (20, 17, 20)):
        field = arm + "_success"
        check(measured(lift, field) == i_dot - j, arm)
        passed = keys(lift, field)
        check(len(passed) == count, arm)
        common -= passed
        print(f"Hand {arm}  {len(passed)}/{len(i_dot - j)}")
    n = measured(lift, "N_success")
    check(n <= common and len(n) == 140 and not keys(lift, "N_success"), "N subset")
    print(f"Hand N  0/{len(n)}")

    single, multi = keys(pose, "A_single"), keys(pose, "A_multi")
    check(single <= multi and (len(single), len(multi), len(j - multi)) == (291, 449, 186), "A")
    print(f"Static A  first {len(single)}/{len(cohort)}  any {len(multi)}/{len(cohort)}")
    failed = keys(pose, "B_placed", "False")
    for arm, counts in zip("BCDEF", ((972, 626), (38, 18), (96, 59), (83, 52), (116, 77))):
        scope = cohort if arm == "B" else failed
        placed = keys(pose, arm + "_placed")
        balanced = keys(pose, arm + "_balanced")
        check(measured(pose, arm + "_placed") == scope, arm + " scope")
        check(measured(pose, arm + "_balanced") == placed, arm + " balance scope")
        check((len(placed), len(balanced)) == counts, arm + " placement")
        print(f"Static {arm}  placed {len(placed)}/{len(scope)}  balanced {len(balanced)}/{len(scope)}")
    d, f = keys(pose, "D_placed"), keys(pose, "F_placed")
    check((len(f - d), len(d - f)) == (26, 6), "D to F")


if __name__ == "__main__":
    main()
