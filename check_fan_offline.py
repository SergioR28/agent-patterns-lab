"""Offline check (no API): does a 12-activity fan-out let a perfect aggregator reach a high
pct_of_optimum, where a 3-activity shortlist does not?

The phase-2 pilot did not log the specialists' actual option texts, so we cannot replay "the
options each subagent gathered". Instead we SIMULATE a reasonable activities fan-out
deterministically (what the redesigned specialist should assemble) and measure the ceiling it
imposes: restrict the catalog's activities to the fan-out, keep flights/hotels full (to
isolate the activities variable), and run the solver. We report the ceiling for a 12-fan and,
for contrast, a 3-fan (the old design), against each case's true optimum.

Usage:
    python check_fan_offline.py
"""
import glob
import json
from pathlib import Path

from travel import solver

ROOT = Path(__file__).resolve().parent
CASES = sorted(glob.glob(str(ROOT / "data" / "cases" / "case_*.json")))


def fan_activities(case, acts, k):
    """A plausible specialist shortlist of size <= k: guarantee the required categories (2 each
    for headroom), then fill with the highest-rated remaining, biased to cover the three slots."""
    prefs = case["preferences"].get("min_activities_per_category", {}) or {}
    by_rating = sorted(acts, key=lambda a: -a["rating"])
    chosen, ids = [], set()

    def add(a):
        if a["id"] not in ids and len(chosen) < k:
            ids.add(a["id"]); chosen.append(a)

    for cat, need in prefs.items():
        for a in [x for x in by_rating if x["category"] == cat][:max(need + 1, 2)]:
            add(a)
    # fill, preferring slots not yet covered, then plain rating order
    covered = {a["slot"] for a in chosen}
    for a in by_rating:
        if a["slot"] not in covered:
            add(a); covered.add(a["slot"])
    for a in by_rating:
        add(a)
    return chosen


def ceiling_with_fan(case, catalog, k):
    sub = dict(catalog)
    sub["activities"] = fan_activities(case, catalog["activities"], k)
    opt = solver.solve(case, sub, budget=case["budget"])
    return opt


def main():
    print("Ceiling of pct_of_optimum imposed by the activities fan-out "
          "(flights/hotels kept full; activities restricted).\n")
    print(f"{'case':6}{'diff':8}{'optimum':>9}{'fan3 pct':>10}{'fan12 pct':>11}")
    rows = []
    for p in CASES:
        case = json.loads(Path(p).read_text(encoding="utf-8"))
        cat, opt = case["catalog"], case["optimum"]
        o = opt["rating"]
        f3 = ceiling_with_fan(case, cat, 3)
        f12 = ceiling_with_fan(case, cat, 12)
        p3 = round((f3["rating"] / o * 100), 1) if f3 else 0.0
        p12 = round((f12["rating"] / o * 100), 1) if f12 else 0.0
        rows.append((case["id"], p3, p12))
        print(f"{case['id']:6}{case.get('difficulty'):8}{o:9.1f}{p3:9.1f}%{p12:10.1f}%")
    m3 = sum(r[1] for r in rows) / len(rows)
    m12 = sum(r[2] for r in rows) / len(rows)
    print(f"\nmean ceiling: fan3 = {m3:.1f}%   fan12 = {m12:.1f}%")
    print("(fan12 near 100% would confirm the 12-fan removes the design bottleneck; "
          "the aggregator still has to choose well.)")


if __name__ == "__main__":
    main()
