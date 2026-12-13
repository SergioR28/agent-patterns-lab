"""Pilot: run the single agent on the 5 pilot cases and write results/pilot_report.md.

Calibration target: the single agent should hit the optimum on roughly half the cases. API is
used here only. Run ONCE.

Usage:
    python run_pilot.py
"""
import glob
import json
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from agents import single_agent
from travel import checker

ROOT = Path(__file__).resolve().parent
CASES_DIR = ROOT / "data" / "cases"
REPORT = ROOT / "results" / "pilot_report.md"
TRACE = ROOT / "results" / "pilot_trace.jsonl"


def main():
    load_dotenv(ROOT / ".env")
    client = anthropic.Anthropic(max_retries=2)
    cases = [json.loads(Path(p).read_text(encoding="utf-8"))
             for p in sorted(glob.glob(str(CASES_DIR / "case_*.json")))]

    TRACE.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(TRACE, "w", encoding="utf-8") as tf:
        for case in cases:
            res = single_agent.run(case, client)
            plan = res["plan"]
            if plan is None:
                # distinguish a truncated/aborted run from a genuine invalid plan
                vtype = {"truncated": "turn_truncated_max_tokens", "no_submit": "ended_without_submit",
                         "tool_limit": "hit_tool_limit_no_submit"}.get(res["end_reason"], "no_plan_submitted")
                chk = {"valid": False, "violations": [{"type": vtype}], "real_cost": None,
                       "score": 0.0, "pct_of_optimum": 0.0, "is_optimal": False}
            else:
                chk = checker.check(case, case["catalog"], plan, case["optimum"])
            rows.append({"case": case["id"], "difficulty": case.get("difficulty"),
                         "budget": case["budget"], "run": res, "check": chk})
            tf.write(json.dumps({"case": case["id"], "end_reason": res["end_reason"],
                                 "turns": res["turns"], "max_out_turn": res["max_out_turn"],
                                 "trace": res["trace"]}, ensure_ascii=False) + "\n")
            print(f"case_{case['id']} [{case.get('difficulty')}] end={res['end_reason']} "
                  f"valid={chk['valid']} optimal={chk['is_optimal']} pct={chk['pct_of_optimum']} "
                  f"cost={chk['real_cost']}/{case['budget']} ${res['cost_usd']:.4f} "
                  f"turns={res['turns']} max_out={res['max_out_turn']} tools={res['tool_calls']}")

    _write_report(rows)
    n = len(rows)
    opt = sum(r["check"]["is_optimal"] for r in rows)
    val = sum(r["check"]["valid"] for r in rows)
    trunc = sum(r["run"]["end_reason"] == "truncated" for r in rows)
    submitted = sum(r["run"]["plan"] is not None for r in rows)
    mean_pct = sum(r["check"]["pct_of_optimum"] for r in rows) / n
    print(f"\nsubmitted {submitted}/{n} | valid {val}/{n} | mean pct_of_optimum {mean_pct:.1f}% "
          f"| optimal(exact) {opt}/{n} | truncated {trunc}/{n} "
          f"| total cost ${sum(r['run']['cost_usd'] for r in rows):.4f}")
    print(f"Report: {REPORT}")
    if trunc > 0:
        print(f"NOTE: {trunc} case(s) truncated at max_tokens={single_agent.MAX_TOKENS} — "
              "cannot measure difficulty on those. NOT relaunched.")
    # calibration is on pct_of_optimum (exact-optimal is too strict for this task)
    if mean_pct > 90:
        print(f"CALIBRATION: mean pct_of_optimum {mean_pct:.1f}% > 90% -> too easy. Consider "
              "tightening budgets. NOT relaunched.")
    elif mean_pct < 60:
        print(f"CALIBRATION: mean pct_of_optimum {mean_pct:.1f}% < 60% -> too hard. Consider "
              "loosening budgets. NOT relaunched.")
    else:
        print(f"CALIBRATION: mean pct_of_optimum {mean_pct:.1f}% in the ~60-90% target band. OK.")


def _write_report(rows):
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    L = ["# Single-agent pilot report\n",
         f"{n} cases (2 loose + 3 tight), single agent only (Haiku 5.5, max_tokens="
         f"{single_agent.MAX_TOKENS}, adaptive thinking).\n",
         "end_reason: submitted / truncated (turn hit max_tokens) / no_submit / tool_limit.\n",
         "| case | diff | end_reason | valid | optimal | pct_opt | budget_used% | "
         "real_cost / budget | turns | max_out/turn | tools | $ | time(s) | violations |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        c, run = r["check"], r["run"]
        viol = ", ".join(sorted({v["type"] for v in c["violations"]})) or "-"
        rc = f"{c['real_cost']}/{r['budget']}" if c["real_cost"] is not None else f"-/{r['budget']}"
        bu = f"{round(c['real_cost'] / r['budget'] * 100, 1)}%" if c["real_cost"] is not None else "-"
        L.append(f"| {r['case']} | {r['difficulty']} | {run['end_reason']} | {c['valid']} | "
                 f"{c['is_optimal']} | {c['pct_of_optimum']}% | {bu} | {rc} | {run['turns']} | "
                 f"{run['max_out_turn']} | {run['tool_calls']} | {run['cost_usd']:.4f} | "
                 f"{run['latency_s']} | {viol} |")
    val = sum(r["check"]["valid"] for r in rows)
    opt = sum(r["check"]["is_optimal"] for r in rows)
    sub = sum(r["run"]["plan"] is not None for r in rows)
    trunc = sum(r["run"]["end_reason"] == "truncated" for r in rows)
    avg_pct = round(sum(r["check"]["pct_of_optimum"] for r in rows) / n, 1)
    L += ["",
          f"- Submitted: **{sub}/{n}** | Valid: **{val}/{n}** | Optimal: **{opt}/{n}** | "
          f"Truncated (max_tokens): **{trunc}/{n}** | Mean pct_of_optimum: **{avg_pct}%**",
          f"- Total cost: **${sum(r['run']['cost_usd'] for r in rows):.4f}** | "
          f"Total time: {round(sum(r['run']['latency_s'] for r in rows), 1)} s | "
          f"Mean turns: {round(sum(r['run']['turns'] for r in rows) / n, 1)} | "
          f"Mean tool calls: {round(sum(r['run']['tool_calls'] for r in rows) / n, 1)}",
          "",
          "Calibration target: single agent optimal on ~half the cases. 'truncated' is a "
          "harness failure (not an invalid plan): the agent never got to finish the turn."]
    REPORT.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
