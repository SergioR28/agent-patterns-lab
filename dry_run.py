"""Dry-run of the whole agent pipeline with a MOCK client — no API, no cost.

Exercises all three variants (single, parallelizer, orchestrator) on one generated case using a
deterministic fake Anthropic client that performs a couple of searches and then submits the
case's known-optimal plan. Verifies each variant returns a plan, the checker scores it, and the
audit/telemetry fields are present. Use it to check the plumbing before spending on the API.

Usage:
    python dry_run.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from agents import orchestrator, parallelizer, single_agent  # noqa: E402
from travel import checker, generator  # noqa: E402


class _Usage:
    def __init__(self, i, o):
        self.input_tokens, self.output_tokens = i, o


class _Block:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Resp:
    def __init__(self, content, stop):
        self.content, self.stop_reason, self.usage = content, stop, _Usage(150, 60)


class MockMessages:
    """Search once per domain when a search tool is offered; delegate once when only delegate is
    offered; submit the known-optimal plan when submit_plan is available; otherwise emit a short
    text shortlist (so specialists end cleanly)."""

    def __init__(self, plan):
        self.plan = plan
        self.delegations = 0

    def create(self, **kw):
        names = {t["name"] for t in kw.get("tools", [])}
        if "search_activities" in names:
            return _Resp([_Block(type="tool_use", name="search_activities", id="a", input={"sort_by": "rating"})], "tool_use")
        if "search_flights" in names:
            return _Resp([_Block(type="tool_use", name="search_flights", id="f", input={"type": "outbound"})], "tool_use")
        if "search_hotels" in names:
            return _Resp([_Block(type="tool_use", name="search_hotels", id="h", input={})], "tool_use")
        # orchestrator lead: delegate a couple of times (exercise the workers) before submitting
        if "delegate" in names and self.delegations < 2:
            self.delegations += 1
            return _Resp([_Block(type="tool_use", name="delegate", id="d", input={"task": "research options"})], "tool_use")
        if "submit_plan" in names:
            return _Resp([_Block(type="tool_use", name="submit_plan", id="s", input=self.plan)], "tool_use")
        return _Resp([_Block(type="text", text="Shortlist: OB04 RT00 H00 A00 A01 A02")], "end_turn")


class MockClient:
    def __init__(self, plan):
        self.messages = MockMessages(plan)


def main():
    case = generator.generate_case("DRY", "tight", seed=12345)
    plan = case["optimum"]["plan"]
    client = MockClient(plan)

    ok = True
    for name, fn in (("single", single_agent.run), ("parallelizer", parallelizer.run),
                     ("orchestrator", orchestrator.run)):
        run = fn(case, client)
        has_plan = run["plan"] is not None
        chk = checker.check(case, case["catalog"], run["plan"], case["optimum"]) if has_plan else None
        audit_ok = "audit" in run
        line = (f"{name:12} plan={has_plan} audit={audit_ok} "
                f"llm_calls={run['llm_calls']} subagents={run['subagents_launched']} "
                f"end={run['end_reason']}")
        if chk is not None:
            line += f" valid={chk['valid']} pct={chk['pct_of_optimum']}%"
        print(line)
        ok = ok and has_plan and audit_ok

    print("\nDRY-RUN OK" if ok else "\nDRY-RUN FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
