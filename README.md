# Agent Patterns Lab

Comparing three ways to solve the **same** task with LLM agents, on an invented trip-planning
problem with a shared budget and deliberate traps (the cheap option is usually the wrong one).

## The three variants
1. **Single agent** — one model runs a manual tool-use loop end to end.
2. **Parallelizer (sectioning)** — three fixed specialist subagents (flights, hotel,
   activities) run in parallel, each with its own search tool; an aggregator (no search tools)
   assembles the final plan.
3. **Orchestrator** — a lead agent with a `delegate(task)` tool (and no direct search tools)
   decides how many workers to spawn, what to ask, and in what order.

All variants share the same model, tools, system prompt (world rules) and checker.

## The task
Plan a trip to the invented city of **Valmora**: pick an outbound flight, a return flight, a
hotel and a set of activities that **maximize total activity rating** while satisfying every
constraint (dates, earliest departure, hotel stars, time slots, opening days, per-category
minimums) and staying **within budget**. Ties break by lower real cost. World rules (zones,
transport costs, time slots, the cost formula) live in `travel/world.py` and are summarized for
the agents in `agents/task_prompt.py`.

Ground truth: `travel/solver.py` computes the optimum (flight/hotel enumeration + CP-SAT for the
activity selection). `travel/checker.py` validates any plan and **always recomputes the real
cost** itself — the agent's claimed cost is never trusted.

## Setup
```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then put your key in .env: ANTHROPIC_API_KEY=sk-ant-...
```
Model: `claude-haiku-5-5`. The key is read from `.env`; it is never printed or committed.

## Pipeline (one command per step)
```bash
# 1. Generate cases + solve their optima (offline, no API). Seeds are fixed (see below).
python gen_cases.py                 # pilot: 5 cases  -> data/cases/
python gen_cases.py --full 30       # full: 30 cases  -> data/cases_full/

# 2. Offline checks (no API)
python -m pytest tests/ -q          # unit tests for the cost rule and the checker
python dry_run.py                   # run all 3 variants with a mock client (no API, no cost)
python check_fan_offline.py         # parallelizer fan-out ceiling (solver only)

# 3. Experiments (use the API)
python run_pilot.py                 # single agent on the 5 pilot cases
python run_pilot_phase2.py          # all 3 variants on the 5 pilot cases
python run_full.py                  # all 3 variants on the 30 cases (resumable)

# 4. Analysis of the full run (offline)
python analyze_full.py              # Wilcoxon by difficulty, appended to the report
```
Reports and raw logs are written under `results/` (git-ignored). Generated cases under
`data/cases*/` are git-ignored too — they are reproducible from the generator and the seeds.
`scripts/` holds audit tools (e.g. `scripts/rerun_nosubmit.py`), not part of the main pipeline.

## Seeds (fixed)
- Pilot cases: `seed = 1000 + case_number` (`gen_cases.py`).
- Full cases: `seed = 7000 + case_number` (distinct base, so the 30 do not reuse the pilot 5).
- Sampling inside scripts uses `random.Random(42)`.

## Approximate API cost (Haiku 5.5)
Measured per case, summed over all LLM calls (subagents + aggregator included): single ~$0.009,
parallelizer ~$0.01, orchestrator ~$0.02. So roughly **~$0.04 per case for the three variants**:
the 5-case pilot (3 variants) is well under $1; the full run (30 cases × 3 variants) is ~$1.2.

## Note on reproducibility
Cases, optima, the checker and the offline checks are fully deterministic. The **agents are
not**: the model is stochastic, so pct_of_optimum, costs and tool-call counts vary from run to
run. Treat agent results as samples, not fixed numbers.
