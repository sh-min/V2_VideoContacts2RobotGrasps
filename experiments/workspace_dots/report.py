"""Paired placement comparisons on identical recording and hand IDs."""

import csv

ARMS = "CDEF"
# Budget effects, initialization effects, and the combined change.
COMPARISONS = ("CD", "EF", "CE", "DF", "CF")


def metrics(selection):
    """Separate the first seed from the shared second seed and subsequent DOT moves."""
    trials = selection.get("trials", [])
    starts = [s for t in trials for s in t["starts"]]
    pose = selection.get("pose", selection.get("closest_metrics"))

    def passed(index, initial=False):
        return any(t["starts"][index]["passed"] for t in trials if not initial or t["stage"] == "initial")

    return {
        "initial_passed": passed(0, True) or passed(1, True),
        "initial_primary_passed": passed(0, True),
        "initial_secondary_passed": passed(1, True),
        "primary_passed": passed(0),
        "secondary_passed": passed(1),
        "nfev": sum(s["nfev"] for s in starts),
        "limit_count": sum(s["projection"]["sqp_status"] == 9 for s in starts),
        "penetration_mm": max(0.0, -min(pose["gap_mm"])) if pose is not None else None,
    }


def _groups(spec):
    keys = [(j["case"], j["fingers"]) for j in spec["jobs"]]
    for n in sorted({k[1] for k in keys}):
        yield f"{n}F", [k for k in keys if k[1] == n]
    yield "All", keys


def _comparisons(spec, records):
    for label, keys in _groups(spec):
        for a, b in COMPARISONS:
            matched = [
                (records[(*k, a)], records[(*k, b)])
                for k in keys
                if (*k, a) in records and (*k, b) in records
            ]
            before = sum(x["placed"] for x, _ in matched)
            after = sum(y["placed"] for _, y in matched)
            gained = sum(not x["placed"] and y["placed"] for x, y in matched)
            lost = sum(x["placed"] and not y["placed"] for x, y in matched)
            yield {
                "hand": label,
                "from_arm": a,
                "to_arm": b,
                "matched": len(matched),
                "selected": len(keys),
                "from_placed": before,
                "to_placed": after,
                "gained": gained,
                "from_failures": len(matched) - before,
                "lost": lost,
                "net": after - before,
                "from_balanced": sum(bool(x["balanced"]) for x, _ in matched),
                "to_balanced": sum(bool(y["balanced"]) for _, y in matched),
                # Isolate the changed seed on common initial DOTs before
                # posture-dependent updates or second-seed selection.
                "from_initial_primary": sum(x["initial_primary_passed"] for x, _ in matched),
                "to_initial_primary": sum(y["initial_primary_passed"] for _, y in matched),
            }


def _rate(n, total):
    return f"{n}/{total}" if total else "-"


def summarize(root, spec, records, errors):
    jobs = spec["jobs"]
    print(
        f"B full {_rate(spec['baseline_placed'], spec['total_available'])} | "
        f"B selected {_rate(sum(j['baseline']['b_placed'] for j in jobs), len(jobs))} | "
        f"errors {len(errors)}"
    )
    print("Hand | Arm | Done/selected | Placed/done | Placed and balanced/done | SQP limit/starts")
    for label, keys in _groups(spec):
        for arm in ARMS:
            rows = [records[(*k, arm)] for k in keys if (*k, arm) in records]
            placed = _rate(sum(r["placed"] for r in rows), len(rows))
            balanced = _rate(sum(bool(r["balanced"]) for r in rows), len(rows))
            limits = _rate(sum(r["limit_count"] for r in rows), sum(r["fits"] for r in rows))
            print(f"{label} | {arm} | {len(rows)}/{len(keys)} | {placed} | {balanced} | {limits}")
    print("All hands | Matched/selected | Gained/from failures | Lost/from successes | Net")
    for r in _comparisons(spec, records):
        if r["hand"] == "All":
            print(
                f"{r['from_arm']} -> {r['to_arm']} | {r['matched']}/{r['selected']} | "
                f"{_rate(r['gained'], r['from_failures'])} | {_rate(r['lost'], r['from_placed'])} | "
                f"{r['net']:+d}"
            )
    if errors:
        print(f"Error logs under {root}")


def _write(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def write_summary(root, spec, records, errors):
    expected = {(j["case"], j["fingers"], a) for j in spec["jobs"] for a in ARMS}
    if errors or set(records) != expected or len(expected) != len(spec["jobs"]) * len(ARMS):
        raise ValueError("Cannot publish unmatched workspace results")
    rows = []
    for job in spec["jobs"]:
        case, n = job["case"], job["fingers"]
        row = {"case": case, "fingers": n, **job["baseline"]}
        for arm in ARMS:
            result = records[case, n, arm]
            row.update({f"{arm}_{k}": v for k, v in result.items() if k not in ("case", "fingers")})
        rows.append(row)
    _write(root / "summary.csv", rows)
    _write(root / "comparisons.csv", list(_comparisons(spec, records)))
