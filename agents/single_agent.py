"""Single agent: one Haiku model runs a manual tool-use loop to solve the whole task.

No frameworks. Haiku 5.5 with adaptive thinking, max_tokens 16000 per turn (Haiku emits
thinking blocks that eat the budget — 4000 truncated every pilot case). Only text blocks are
read for the final answer; the full content (incl. thinking/tool_use) is echoed back in the
history. Per-turn telemetry is recorded (output tokens, block types, stop_reason) so a run can
be diagnosed without re-calling the API.

End reasons: 'submitted' (plan delivered), 'truncated' (a turn hit max_tokens), 'no_submit'
(ended with end_turn and no plan, even after a reminder), 'tool_limit' (ran out of the search
budget / hit the hard turn cap without submitting).
"""
import json
from time import perf_counter

import anthropic

from agents.common import serialize_messages
from agents.task_prompt import SYSTEM
from travel.tools import TOOL_SCHEMAS, ToolBox

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 16000
MAX_SEARCH_CALLS = 25          # budget applies to the search tools; submit_plan stays available
MAX_TURNS = 45                 # hard cap on model calls, to bound cost
THINKING = {"type": "adaptive"}
PRICE_IN, PRICE_OUT = 0.10, 0.50          # USD / 1M tokens (Haiku 5.5)


def _user_task(case):
    req = {k: case[k] for k in ("id", "outbound_date", "return_date", "budget", "checked_bag", "preferences")}
    return ("Plan the trip for this request. Use the search tools to explore options and call "
            "submit_plan once with your final plan.\n\nREQUEST:\n" + json.dumps(req, ensure_ascii=False, indent=2))


def run(case, client=None):
    client = client or anthropic.Anthropic(max_retries=2)
    box = ToolBox(case)
    messages = [{"role": "user", "content": _user_task(case)}]
    submit_only = [t for t in TOOL_SCHEMAS if t["name"] == "submit_plan"]

    tin = tout = search_calls = tool_calls = turns = 0
    max_out_turn = 0
    trace = []                 # per-turn {out_tokens, block_types, stop_reason}
    reminded = False
    end_reason = None
    t0 = perf_counter()

    while True:
        if turns >= MAX_TURNS:
            end_reason = "tool_limit"
            break
        tools = list(TOOL_SCHEMAS) if search_calls < MAX_SEARCH_CALLS else list(submit_only)
        resp = client.messages.create(model=MODEL, max_tokens=MAX_TOKENS, system=SYSTEM,
                                      thinking=THINKING, messages=messages, tools=tools)
        turns += 1
        tin += resp.usage.input_tokens
        tout += resp.usage.output_tokens
        max_out_turn = max(max_out_turn, resp.usage.output_tokens)
        block_types = [b.type for b in resp.content]
        trace.append({"out_tokens": resp.usage.output_tokens, "block_types": block_types,
                      "stop_reason": resp.stop_reason})

        if resp.stop_reason == "tool_use":
            messages.append({"role": "assistant", "content": resp.content})
            results = []
            for b in resp.content:
                if b.type == "tool_use":
                    tool_calls += 1
                    if b.name != "submit_plan":
                        search_calls += 1
                    out = box.run(b.name, b.input or {})
                    results.append({"type": "tool_result", "tool_use_id": b.id,
                                    "content": json.dumps(out, ensure_ascii=False)})
            messages.append({"role": "user", "content": results})
            if box.submitted is not None:
                end_reason = "submitted"
                break
            if search_calls >= MAX_SEARCH_CALLS and not reminded:
                messages.append({"role": "user", "content": "You have reached the search limit. "
                                 "Call submit_plan now with the best plan you can from what you found."})
                reminded = True
            continue

        # non-tool stop reasons
        if resp.stop_reason == "max_tokens":
            end_reason = "truncated"      # a turn was cut off; do not treat as a valid ending
            break
        if resp.stop_reason == "end_turn":
            if not reminded:
                messages.append({"role": "assistant", "content": resp.content})
                messages.append({"role": "user", "content": "You must call submit_plan with your final plan."})
                reminded = True
                continue
            end_reason = "no_submit"
            break
        end_reason = resp.stop_reason or "unknown"
        break

    if end_reason == "tool_limit" and box.submitted is not None:
        end_reason = "submitted"

    latency = perf_counter() - t0
    cost = (tin * PRICE_IN + tout * PRICE_OUT) / 1e6
    return {
        "plan": box.submitted,
        "tokens_in": tin, "tokens_out": tout, "cost_usd": round(cost, 6),
        "latency_s": round(latency, 2), "tool_calls": tool_calls, "search_calls": search_calls,
        "turns": turns, "llm_calls": turns, "subagents_launched": 0,
        "max_out_turn": max_out_turn, "end_reason": end_reason,
        "stop_reason": trace[-1]["stop_reason"] if trace else None, "trace": trace,
        "audit": {"transcript": serialize_messages(messages)},
    }
