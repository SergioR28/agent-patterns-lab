"""Re-run ONLY the parallelizer on the 5 full-run cases that ended without submit
(case_10, 13, 14, 22, 24), 3 times each (15 runs). Saved apart in results/rerun_nosubmit.jsonl
(the full-run results are untouched). For every run it records the aggregator's final message
and the specialists' option ids, classifies the outcome, and checks with the solver whether a
valid plan existed using ONLY the options the specialists returned. Appends a summary to
results/full_report.md.

Classification of a non-submitting run:
  a = aggregator says no valid combination exists with the given options
  b = tool-format / tool-use error
  c = truncated (end_reason == 'truncated')
  d = other (stopped without a clear reason)
A run that DID submit this time is tagged 'submitted'.

Usage (from the project root):
    python scripts/rerun_nosubmit.py
"""
import json
import sys
from pathlib import Path

import anthropic
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent   # scripts/ -> project root
sys.path.insert(0, str(ROOT))

from agents import parallelizer  # noqa: E402
from travel import solver  # noqa: E402

CASES_DIR = ROOT / "data" / "cases_full"
OUT = ROOT / "results" / "rerun_nosubmit.jsonl"
REPORT = ROOT / "results" / "full_report.md"
CASES = ["10", "13", "14", "22", "24"]
TRIALS = 3

_INFEASIBLE_HINTS = ("no valid", "not possible", "cannot", "no combination", "no feasible",
                     "unable", "insufficient", "exceed", "over budget", "within budget",
                     "does not fit", "doesn't fit", "no option", "impossible", "cannot be met")
_TOOL_ERR_HINTS = ("invalid", "format", "schema", "error", "malformed", "required field")


def _last_agg_text(audit):
    msgs = audit.get("aggregator", {}).get("transcript", [])
    for m in reversed(msgs):
        if m["role"] == "assistant":
            txt = " ".join(b.get("text", "") for b in m["blocks"] if b.get("type") == "text")
            if txt.strip():
                return txt.strip()
    return ""


def classify(end_reason, submitted, text):
    if submitted:
        return "submitted"
    if end_reason == "truncated":
        return "c"
    low = text.lower()
    if any(h in low for h in _INFEASIBLE_HINTS):
        return "a"
    if any(h in low for h in _TOOL_ERR_HINTS):
        return "b"
    return "d"


def feasible_on_options(case, audit):
    """Can a valid plan be built using ONLY the specialists' returned option ids?"""
    spec = audit.get("specialists", {})
    fids = set(spec.get("flights", {}).get("option_ids", []))
    hids = set(spec.get("hotel", {}).get("option_ids", []))
    aids = set(spec.get("activities", {}).get("option_ids", []))
    cat = case["catalog"]
    sub = {"flights": [f for f in cat["flights"] if f["id"] in fids],
           "hotels": [h for h in cat["hotels"] if h["id"] in hids],
           "activities": [a for a in cat["activities"] if a["id"] in aids]}
    opt = solver.solve(case, sub, budget=case["budget"])
    return (opt is not None), (round(opt["rating"], 1) if opt else None)


def main():
    load_dotenv(ROOT / ".env")
    client = anthropic.Anthropic(max_retries=2)
    OUT.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    with open(OUT, "w", encoding="utf-8") as f:
        for cid in CASES:
            case = json.loads((CASES_DIR / f"case_{cid}.json").read_text(encoding="utf-8"))
            for trial in range(1, TRIALS + 1):
                run = parallelizer.run(case, client)
                audit = run["audit"]
                submitted = run["plan"] is not None
                agg_text = _last_agg_text(audit)
                cls = classify(run["end_reason"], submitted, agg_text)
                feas, rat = feasible_on_options(case, audit)
                spec_ids = {d: audit["specialists"][d]["option_ids"] for d in audit["specialists"]}
                row = {"case": cid, "trial": trial, "end_reason": run["end_reason"],
                       "submitted": submitted, "classification": cls,
                       "feasible_on_options": feas, "best_rating_on_options": rat,
                       "optimum_rating": round(case["optimum"]["rating"], 1),
                       "specialist_option_ids": spec_ids, "aggregator_last_text": agg_text,
                       "cost": run["cost_usd"]}
                rows.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"case_{cid} trial {trial}: end={run['end_reason']} submitted={submitted} "
                      f"class={cls} feasible_on_options={feas}(rating {rat}) ${run['cost_usd']:.4f}")

    _summarize(rows)
    print(f"\nSaved {OUT} | summary appended to {REPORT} | total ${sum(r['cost'] for r in rows):.4f}")


def _summarize(rows):
    from collections import Counter
    n = len(rows)
    nosub = [r for r in rows if not r["submitted"]]
    cls = Counter(r["classification"] for r in rows)
    # of class 'a' (agent claims infeasible), how many were really infeasible on the options?
    a_rows = [r for r in rows if r["classification"] == "a"]
    a_true = sum(1 for r in a_rows if not r["feasible_on_options"])
    a_false = sum(1 for r in a_rows if r["feasible_on_options"])
    # overall: runs where a valid plan DID exist on the options but the agent didn't submit
    missed = [r for r in nosub if r["feasible_on_options"]]

    L = ["\n\n---\n\n# Parallelizer `no_submit` re-run (5 cases x 3 trials = 15 runs)\n",
         "Re-ran the parallelizer on the full-run cases that ended without submit "
         "(case_10, 13, 14, 22, 24), 3 times each. Full-run results untouched; raw in "
         "results/rerun_nosubmit.jsonl.\n",
         f"- Repeated `no_submit` (did not submit again): **{len(nosub)}/{n}** runs "
         f"({n - len(nosub)}/{n} submitted on retry).",
         f"- Classification: a={cls.get('a',0)}, b={cls.get('b',0)}, c={cls.get('c',0)}, "
         f"d={cls.get('d',0)}, submitted={cls.get('submitted',0)}.",
         f"- Of the class-a runs (agent claimed no valid combination): {a_true} were truly "
         f"infeasible on the specialists' options, {a_false} were NOT (a valid plan existed — "
         "aggregator error).",
         f"- Across all non-submitting runs, **{len(missed)}** had a valid plan available on the "
         "specialists' options yet the aggregator still did not submit.\n",
         "| case | trial | end_reason | class | feasible_on_options | best/opt rating |",
         "|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['case']} | {r['trial']} | {r['end_reason']} | {r['classification']} | "
                 f"{r['feasible_on_options']} | {r['best_rating_on_options']}/{r['optimum_rating']} |")
    with open(REPORT, "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
