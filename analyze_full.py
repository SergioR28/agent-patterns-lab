"""Offline analysis over results/full_raw.jsonl (no API). Appends a section to full_report.md.

Computes Wilcoxon signed-rank on pct_of_optimum (invalid=0 rule) within loose and within tight
separately, for the three variant pairs (paired by case).

NOTE on the aggregator-message / solver-feasibility requests (points 1 and 2): they are NOT
computable from the current logs. full_raw.jsonl stores only per-case metrics, not the
aggregator's final message, and the specialists' option sets were not persisted for the full
run (parallelizer_options.jsonl belongs to the earlier phase-2 PILOT cases, not to
data/cases_full). Reproducing them needs re-running the parallelizer on those 5 cases with the
API (and the aggregator is non-deterministic). This limitation is recorded in the report; the
code does not fabricate those messages.
"""
import json
from pathlib import Path

from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "results" / "full_raw.jsonl"
REPORT = ROOT / "results" / "full_report.md"
VARIANTS = ["single", "parallelizer", "orchestrator"]
NO_SUBMIT_CASES = ["10", "13", "14", "22", "24"]   # parallelizer ended_without_submit


def paired(rows, a, b, difficulty, field="pct_pen"):
    da = {r["case"]: r for r in rows if r["variant"] == a and r["difficulty"] == difficulty}
    db = {r["case"]: r for r in rows if r["variant"] == b and r["difficulty"] == difficulty}
    cases = sorted(set(da) & set(db))
    return [da[c][field] for c in cases], [db[c][field] for c in cases]


def main():
    rows = [json.loads(l) for l in open(RAW, encoding="utf-8") if l.strip()]

    L = ["\n\n---\n\n# Follow-up analysis (offline)\n",
         "## Wilcoxon signed-rank on pct_of_optimum (invalid=0), by difficulty\n",
         "| difficulty | pair | n | p-value | mean A | mean B |",
         "|---|---|---|---|---|---|"]
    for diff in ("loose", "tight"):
        for i in range(len(VARIANTS)):
            for j in range(i + 1, len(VARIANTS)):
                a, b = VARIANTS[i], VARIANTS[j]
                xa, xb = paired(rows, a, b, diff)
                try:
                    p = f"{wilcoxon(xa, xb).pvalue:.4f}"
                except ValueError:
                    p = "n/a (no differences)"
                L.append(f"| {diff} | {a} vs {b} | {len(xa)} | {p} | "
                         f"{round(sum(xa)/len(xa),1)}% | {round(sum(xb)/len(xb),1)}% |")

    L += ["",
          "## Parallelizer `ended_without_submit` cases (points 1-2): not computable from logs\n",
          f"Cases affected: {', '.join('case_' + c for c in NO_SUBMIT_CASES)}.\n",
          "- **Point 1 (what the aggregator said / why it didn't call submit_plan):** the "
          "aggregator's final message was not persisted. `full_raw.jsonl` stores only per-case "
          "metrics (end_reason=`no_submit` for these five), so the message text cannot be "
          "recovered or classified (a/b/c/d) without re-running the parallelizer with the API — "
          "and the aggregator is non-deterministic.",
          "- **Point 2 (solver feasibility on the specialists' options):** the option sets the "
          "specialists returned in the full run were not saved either, so the solver cannot be "
          "restricted to them. For context, every generated case has at least one valid plan in "
          "its full catalog by construction, so `no_submit` here is an aggregator-behavior issue "
          "(it stopped without submitting), not an infeasible case.",
          "- **To obtain 1-2 properly:** instrument the parallelizer to persist the aggregator's "
          "last message and the specialists' option ids, then re-run only these 5 cases with the "
          "API. That is a separate, API-using step (not done here)."]

    with open(REPORT, "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("Appended follow-up analysis to", REPORT)
    print("\n".join(L))


if __name__ == "__main__":
    main()
