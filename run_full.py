"""Full experiment: 3 variants on the 30 new cases (data/cases_full/). Raw rows are appended to
results/full_raw.jsonl as they complete (resumable: already-done (variant, case) pairs are
skipped). When all are done, writes results/full_report.md.

Primary metric pct_of_optimum uses the invalid=0 rule: an invalid plan scores 0%. pct_raw
(unpenalized) and valid_rate are reported separately.

Usage:
    python run_full.py
"""
import glob
import json
from math import comb
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from scipy.stats import wilcoxon

from agents import orchestrator, parallelizer, single_agent
from travel import checker

ROOT = Path(__file__).resolve().parent
CASES_DIR = ROOT / "data" / "cases_full"
RAW = ROOT / "results" / "full_raw.jsonl"
REPORT = ROOT / "results" / "full_report.md"
VARIANTS = [("single", single_agent.run), ("parallelizer", parallelizer.run),
            ("orchestrator", orchestrator.run)]


def _row(case, variant, run):
    if run["plan"] is None:
        vtype = {"truncated": "turn_truncated_max_tokens", "no_submit": "ended_without_submit",
                 "tool_limit": "hit_limit_no_submit"}.get(run["end_reason"], "no_plan_submitted")
        chk = {"valid": False, "violations": [{"type": vtype}], "real_cost": None,
               "pct_of_optimum": 0.0}
    else:
        chk = checker.check(case, case["catalog"], run["plan"], case["optimum"])
    valid = chk["valid"]
    pct_raw = chk["pct_of_optimum"]
    bu = (round(chk["real_cost"] / case["budget"] * 100, 1) if chk["real_cost"] is not None else None)
    return {
        "variant": variant, "case": case["id"], "difficulty": case.get("difficulty"),
        "valid": valid, "pct_raw": pct_raw, "pct_pen": pct_raw if valid else 0.0,
        "budget_used_pct": bu, "cost": run["cost_usd"], "latency": run["latency_s"],
        "llm_calls": run["llm_calls"], "subagents": run["subagents_launched"],
        "end_reason": run["end_reason"],
        "violations": sorted({v["type"] for v in chk["violations"]}),
        "audit": run.get("audit"),          # transcript + specialist option ids, always logged
    }


def main():
    load_dotenv(ROOT / ".env")
    client = anthropic.Anthropic(max_retries=2)
    cases = [json.loads(Path(p).read_text(encoding="utf-8"))
             for p in sorted(glob.glob(str(CASES_DIR / "case_*.json")))]
    if not cases:
        raise SystemExit("No cases in data/cases_full/ — run: python gen_cases.py --full 30")

    RAW.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if RAW.exists():
        for l in open(RAW, encoding="utf-8"):
            r = json.loads(l)
            done.add((r["variant"], r["case"]))
    print(f"Cases: {len(cases)} | already done: {len(done)} of {len(cases)*3}")

    with open(RAW, "a", encoding="utf-8") as f:
        for case in cases:
            for name, fn in VARIANTS:
                if (name, case["id"]) in done:
                    continue
                run = fn(case, client)
                row = _row(case, name, run)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"{name:12} case_{case['id']} [{case.get('difficulty')}] "
                      f"valid={row['valid']} pct_pen={row['pct_pen']}% pct_raw={row['pct_raw']}% "
                      f"${run['cost_usd']:.4f} {run['latency_s']}s llm={run['llm_calls']}")

    rows = [json.loads(l) for l in open(RAW, encoding="utf-8") if l.strip()]
    _write_report(rows)
    print(f"\nReport: {REPORT} | total cost ${sum(r['cost'] for r in rows):.4f}")


# ---- stats helpers ----
def _binom_two_sided(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 2) if xs else 0.0


def _block(rows, variant, subset=None):
    rs = [r for r in rows if r["variant"] == variant and (subset is None or r["difficulty"] == subset)]
    n = len(rs)
    return {
        "n": n, "pct_pen": _mean([r["pct_pen"] for r in rs]), "pct_raw": _mean([r["pct_raw"] for r in rs]),
        "valid": sum(r["valid"] for r in rs), "cost": _mean([r["cost"] for r in rs]),
        "latency": _mean([r["latency"] for r in rs]), "llm": _mean([r["llm_calls"] for r in rs]),
        "subs": _mean([r["subagents"] for r in rs]),
    }


def _table(rows, subset, title):
    L = [f"### {title}\n",
         "| variant | mean pct_opt (0-rule) | mean pct_raw | valid_rate | mean $/case | "
         "mean latency(s) | mean LLM calls | mean subagents |",
         "|---|---|---|---|---|---|---|---|"]
    for name, _ in VARIANTS:
        b = _block(rows, name, subset)
        L.append(f"| {name} | {b['pct_pen']}% | {b['pct_raw']}% | {b['valid']}/{b['n']} | "
                 f"${b['cost']:.4f} | {b['latency']} | {b['llm']} | {b['subs']} |")
    return L


def _paired(rows, a, b, field):
    """Aligned per-case vectors of `field` for variants a and b."""
    da = {r["case"]: r for r in rows if r["variant"] == a}
    db = {r["case"]: r for r in rows if r["variant"] == b}
    cases = sorted(set(da) & set(db))
    return [da[c][field] for c in cases], [db[c][field] for c in cases]


def _write_report(rows):
    names = [n for n, _ in VARIANTS]
    L = ["# Full experiment: single vs parallelizer vs orchestrator\n",
         f"{len({r['case'] for r in rows})} cases (15 loose + 15 tight), 3 variants, Haiku 5.5. "
         "Primary metric pct_of_optimum applies the invalid=0 rule; pct_raw is unpenalized.\n",
         "## Overall\n"]
    L += _table(rows, None, "All cases")
    L.append("\n## By difficulty\n")
    L += _table(rows, "loose", "Loose")
    L.append("")
    L += _table(rows, "tight", "Tight")

    L.append("\n## Wilcoxon signed-rank on pct_of_optimum (paired by case)\n")
    L.append("| pair | p-value | mean A | mean B |")
    L.append("|---|---|---|---|")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            xa, xb = _paired(rows, a, b, "pct_pen")
            try:
                p = wilcoxon(xa, xb).pvalue
                p = f"{p:.4f}"
            except ValueError:
                p = "n/a (no differences)"
            L.append(f"| {a} vs {b} | {p} | {round(sum(xa)/len(xa),1)}% | {round(sum(xb)/len(xb),1)}% |")

    L.append("\n## McNemar (exact) on valid (paired by case)\n")
    L.append("| pair | only A valid | only B valid | p-value |")
    L.append("|---|---|---|---|")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            va, vb = _paired(rows, a, b, "valid")
            only_a = sum(1 for x, y in zip(va, vb) if x and not y)
            only_b = sum(1 for x, y in zip(va, vb) if y and not x)
            L.append(f"| {a} vs {b} | {only_a} | {only_b} | {_binom_two_sided(only_a, only_b):.4f} |")

    L.append("\n## Violations by type and variant\n")
    from collections import Counter
    L.append("| violation type | " + " | ".join(names) + " |")
    L.append("|---|" + "|".join(["---"] * len(names)) + "|")
    by = {n: Counter(v for r in rows if r["variant"] == n for v in r["violations"]) for n in names}
    all_types = sorted({t for c in by.values() for t in c})
    if not all_types:
        L.append("| (none) | " + " | ".join("0" for _ in names) + " |")
    for t in all_types:
        L.append(f"| {t} | " + " | ".join(str(by[n].get(t, 0)) for n in names) + " |")

    REPORT.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
