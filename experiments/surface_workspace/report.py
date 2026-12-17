"""Paired placement and equilibrium results for B, F and the surface search G."""

from itertools import combinations

from experiments.workspace_dots import report as previous


def metrics(selection):
    result = previous.metrics(selection)
    candidates = selection.get("candidates", {})
    for name in ("wrist_count", "eligible_wrists", "valid_sets", "kp_scored"):
        if name in candidates:
            result[name] = candidates[name]
    return result


def _with_baseline(spec, records):
    baseline = {
        (job["case"], job["fingers"], "B"): {k.removeprefix("b_"): v for k, v in job["baseline"].items()}
        for job in spec["jobs"]
    }
    return {**records, **baseline}


def _comparisons(spec, results, arms):
    for hand, keys in previous._groups(spec):
        for a, b in combinations(arms, 2):
            pairs = [
                (results[(*k, a)], results[(*k, b)])
                for k in keys
                if (*k, a) in results and (*k, b) in results
            ]
            before = sum(x["placed"] for x, _ in pairs)
            after = sum(y["placed"] for _, y in pairs)
            kept = sum(x["placed"] and y["placed"] for x, y in pairs)
            yield {
                "hand": hand,
                "from_arm": a,
                "to_arm": b,
                "matched": len(pairs),
                "selected": len(keys),
                "from_placed": before,
                "to_placed": after,
                "from_failures": len(pairs) - before,
                "gained": after - kept,
                "lost": before - kept,
                "retained": kept,
                "net": after - before,
                "from_balanced": sum(bool(x.get("balanced")) for x, _ in pairs),
                "to_balanced": sum(bool(y.get("balanced")) for _, y in pairs),
                "to_no_workspace_set": sum(y.get("status") == "no_workspace_set" for _, y in pairs),
                "to_no_verified_pose": sum(y.get("status") == "no_verified_pose" for _, y in pairs),
            }


def summarize(root, spec, records, errors, *, f_only=False):
    """Use all completed rows for arm totals and only matched IDs for differences."""
    arms = "BF" if f_only else "BFG"
    results = _with_baseline(spec, records)
    rate = previous._rate
    print(f"B full {spec['baseline_placed']}/{spec['total_available']} | errors {len(errors)}")
    print("Hand | Arm | Done/selected | Placed/done | Placed and balanced/done | SQP limit/starts")
    for hand, keys in previous._groups(spec):
        for arm in arms:
            rows = [results[(*k, arm)] for k in keys if (*k, arm) in results]
            placed = rate(sum(r["placed"] for r in rows), len(rows))
            balanced = rate(sum(bool(r.get("balanced")) for r in rows), len(rows))
            limits = rate(sum(r.get("limit_count", 0) for r in rows), sum(r.get("fits", 0) for r in rows))
            print(f"{hand} | {arm} | {len(rows)}/{len(keys)} | {placed} | {balanced} | {limits}")
    print("All hands | Matched/selected | Gained/from failures | Lost/from successes | Net")
    for r in _comparisons(spec, results, arms):
        if r["hand"] == "All":
            print(
                f"{r['from_arm']} -> {r['to_arm']} | {r['matched']}/{r['selected']} | "
                f"{rate(r['gained'], r['from_failures'])} | {rate(r['lost'], r['from_placed'])} | "
                f"{r['net']:+d}"
            )
    if errors:
        print(f"Error logs under {root / 'errors'}")


def write_summary(root, spec, records, errors, *, f_only=False):
    arms = "BF" if f_only else "BFG"
    jobs = spec["jobs"]
    expected = {(j["case"], j["fingers"], a) for j in jobs for a in arms[1:]}
    present = {k for k in records if not (f_only and k[2] == "G")}
    if errors or not jobs or expected != present or len(expected) != len(jobs) * (len(arms) - 1):
        raise ValueError("Cannot publish incomplete or unmatched surface results")
    rows = []
    for job in jobs:
        case, n = job["case"], job["fingers"]
        row = {"case": case, "fingers": n, **job["baseline"]}
        for arm in arms[1:]:
            arm_row = records[case, n, arm]
            row.update({f"{arm}_{k}": v for k, v in arm_row.items() if k not in ("case", "fingers")})
        rows.append(row)
    suffix = "_F" if f_only else ""
    previous._write(root / f"summary{suffix}.csv", rows)
    pairs = list(_comparisons(spec, _with_baseline(spec, records), arms))
    previous._write(root / f"comparisons{suffix}.csv", pairs)
