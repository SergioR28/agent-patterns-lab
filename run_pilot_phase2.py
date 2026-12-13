"""Phase-2 pilot: the same 5 cases with all 3 variants (single, parallelizer, orchestrator).

Primary metric: pct_of_optimum. Also: valid, budget_used_pct, total $ (ALL calls incl.
subagents/aggregator), wall-clock latency, LLM calls, subagents launched. Writes
results/pilot_phase2_report.md. Uses the API — run ONCE.

Usage:
    python run_pilot_phase2.py
"""
import glob
import json
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from agents import orchestrator, parallelizer, single_agent
from travel import checker

ROOT = Path(__file__).resolve().parent
CASES_DIR = ROOT / "data" / "cases"
REPORT = ROOT / "results" / "pilot_phase2_report.md"

VARIANTS = [("single", single_agent.run), ("parallelizer", parallelizer.run),
            ("orchestrator", orchestrator.run)]


def _check(case, run):
    if run["plan"] is None:
        vtype = {"truncated": "turn_truncated_max_tokens", "no_submit": "ended_without_submit",
                 "tool_limit": "hit_limit_no_submit"}.get(run["end_reason"], "no_plan_submitted")
        return {"valid": False, "violations": [{"type": vtype}], "real_cost": None,
                "score": 0.0, "pct_of_optimum": 0.0, "is_optimal": False}
    return checker.check(case, case["catalog"], run["plan"], case["optimum"])


def main():
    load_dotenv(ROOT / ".env")
    client = anthropic.Anthropic(max_retries=2)
    cases = [json.loads(Path(p).read_text(encoding="utf-8"))
             for p in sorted(glob.glob(str(CASES_DIR / "case_*.json")))]

    results = {name: [] for name, _ in VARIANTS}
    for case in cases:
        for name, fn in VARIANTS:
            run = fn(case, client)
            chk = _check(case, run)
            bu = (round(chk["real_cost"] / case["budget"] * 100, 1)
                  if chk["real_cost"] is not None else None)
            results[name].append({"case": case["id"], "difficulty": case.get("difficulty"),
                                  "budget": case["budget"], "run": run, "check": chk,
                                  "budget_used_pct": bu})
            print(f"{name:12} case_{case['id']} [{case.get('difficulty')}] end={run['end_reason']} "
                  f"valid={chk['valid']} pct={chk['pct_of_optimum']}% "
                  f"budget_used={bu}% ${run['cost_usd']:.4f} {run['latency_s']}s "
                  f"llm={run['llm_calls']} subs={run['subagents_launched']}")

    _write_report(results)
    print(f"\nReport: {REPORT}")
    total = sum(r["run"]["cost_usd"] for rows in results.values() for r in rows)
    print(f"Total cost this run: ${total:.4f}")


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 1) if xs else 0.0


def _write_report(results):
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    L = ["# Phase-2 pilot: single vs parallelizer vs orchestrator\n",
         "Same 5 cases (2 loose + 3 tight), same model (Haiku 5.5), tools, system prompt and "
         "checker. Primary metric: pct_of_optimum. Cost sums ALL LLM calls (subagents + "
         "aggregator included).\n",
         "## Comparative means by variant\n",
         "| variant | mean pct_opt | valid_rate | mean budget_used% | total $ | mean latency(s) "
         "| mean LLM calls | mean subagents |",
         "|---|---|---|---|---|---|---|---|"]
    for name, _ in VARIANTS:
        rows = results[name]
        n = len(rows)
        L.append(f"| {name} | {_mean([r['check']['pct_of_optimum'] for r in rows])}% | "
                 f"{sum(r['check']['valid'] for r in rows)}/{n} | "
                 f"{_mean([r['budget_used_pct'] for r in rows])}% | "
                 f"${sum(r['run']['cost_usd'] for r in rows):.4f} | "
                 f"{_mean([r['run']['latency_s'] for r in rows])} | "
                 f"{_mean([r['run']['llm_calls'] for r in rows])} | "
                 f"{_mean([r['run']['subagents_launched'] for r in rows])} |")

    L.append("\n## Per-case detail\n")
    L += ["| variant | case | diff | end_reason | valid | pct_opt | budget_used% | $ | "
          "latency(s) | LLM calls | subagents | violations |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, _ in VARIANTS:
        for r in results[name]:
            c, run = r["check"], r["run"]
            viol = ", ".join(sorted({v["type"] for v in c["violations"]})) or "-"
            bu = f"{r['budget_used_pct']}%" if r["budget_used_pct"] is not None else "-"
            L.append(f"| {name} | {r['case']} | {r['difficulty']} | {run['end_reason']} | "
                     f"{c['valid']} | {c['pct_of_optimum']}% | {bu} | {run['cost_usd']:.4f} | "
                     f"{run['latency_s']} | {run['llm_calls']} | {run['subagents_launched']} | {viol} |")
    REPORT.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
