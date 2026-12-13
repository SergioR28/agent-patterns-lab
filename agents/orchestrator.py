"""Orchestrator: a lead agent with a delegate(task) tool and submit_plan, but NO direct search
tools. Each delegate call spawns a worker subagent that DOES have the search tools, runs its
sub-task, and returns its findings as text. The lead decides how many times to delegate, what
to ask, and in what order; it may emit several delegate calls in one turn to run them in
parallel. Caps: 8 delegations; 15 tool calls per worker. Same model/tools/prompt/checker.
"""
import threading
from time import perf_counter

import anthropic

from agents import common
from agents.task_prompt import SYSTEM
from travel.tools import TOOL_SCHEMAS, ToolBox

MAX_DELEGATIONS = 8
WORKER_TOOL_CAP = 15
_SEARCH_SCHEMAS = [t for t in TOOL_SCHEMAS if t["name"] != "submit_plan"]
_SEARCH_NAMES = {t["name"] for t in _SEARCH_SCHEMAS}
_SUBMIT_SCHEMA = next(t for t in TOOL_SCHEMAS if t["name"] == "submit_plan")

DELEGATE_SCHEMA = {
    "name": "delegate",
    "description": (
        "Delegate a research sub-task to a worker agent that has the search tools. Put a clear, "
        "self-contained instruction in 'task' (what to find and which constraints matter). The "
        "worker searches and returns its findings as text. Call delegate as many times as you "
        "need; emitting several delegate calls in one turn runs them in parallel."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"task": {"type": "string", "description": "self-contained research instruction"}},
        "required": ["task"],
    },
}


def _worker(client, meter, case, task):
    box = ToolBox(case)
    system = SYSTEM + (
        "\n\nYOUR ROLE: you are a research worker. Use the search tools to carry out the "
        "sub-task and then report your findings as concise text with the key data (ids, prices, "
        "times, zones, taxes, fees, open_days, slots). Do not call submit_plan; just report.")
    messages = [{"role": "user", "content": common.request_block(case) +
                 "\n\nSUB-TASK: " + task}]
    res = common.agentic_loop(
        client, meter, system, messages,
        full_tools=_SEARCH_SCHEMAS, counted_names=_SEARCH_NAMES, cap=WORKER_TOOL_CAP,
        floor_tools=[], dispatch=lambda n, i: (box.run(n, i), False),
        submit_name=None, remind_text="")
    return res["last_text"], res["transcript"]


def run(case, client=None):
    client = client or anthropic.Anthropic(max_retries=2)
    meter = common.Meter()
    box = ToolBox(case)
    counter = {"subagents": 0}
    worker_log = []
    lock = threading.Lock()
    t0 = perf_counter()

    def dispatch(name, inp):
        if name == "delegate":
            with lock:
                counter["subagents"] += 1
            task = inp.get("task", "")
            findings, transcript = _worker(client, meter, case, task)
            with lock:
                worker_log.append({"task": task, "transcript": transcript})
            return {"findings": findings}, False
        if name == "submit_plan":
            box.run("submit_plan", inp)
            return {"status": "received"}, True
        return {"error": f"unknown tool {name}"}, False

    system = SYSTEM + (
        "\n\nYOUR ROLE: you are the orchestrator. You do NOT have the search tools directly. Use "
        "delegate(task) to send research sub-tasks to worker agents (you may delegate several at "
        "once to parallelize), gather their findings, then call submit_plan with the final plan. "
        f"You may delegate at most {MAX_DELEGATIONS} times.")
    messages = [{"role": "user", "content": common.request_block(case) +
                 "\n\nPlan the trip: delegate research as needed, then submit_plan."}]

    res = common.agentic_loop(
        client, meter, system, messages,
        full_tools=[DELEGATE_SCHEMA, _SUBMIT_SCHEMA], counted_names={"delegate"},
        cap=MAX_DELEGATIONS, floor_tools=[_SUBMIT_SCHEMA], dispatch=dispatch,
        submit_name="submit_plan",
        remind_text="You have used all your delegations. Call submit_plan now with your best plan.",
        parallel=True)

    latency = perf_counter() - t0
    audit = {"orchestrator": {"transcript": res["transcript"], "end_reason": res["end_reason"]},
             "workers": worker_log}
    return {
        "plan": box.submitted, "cost_usd": meter.cost(), "latency_s": round(latency, 2),
        "llm_calls": meter.llm_calls, "subagents_launched": counter["subagents"],
        "end_reason": res["end_reason"], "tokens_in": meter.tin, "tokens_out": meter.tout,
        "audit": audit,
    }
