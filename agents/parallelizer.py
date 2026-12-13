"""Parallelizer (sectioning): three fixed specialist subagents run in parallel (flights,
hotel, activities), each with the full request but only its own search tool. Each reports its
top-3 options with key data. An aggregator (an LLM call with no search tools, only submit_plan)
picks the final combination. Same model, tools, system prompt and checker as the other variants.
"""
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import anthropic

from agents import common
from agents.task_prompt import SYSTEM
from travel.tools import TOOL_SCHEMAS, ToolBox

# id patterns per domain, to record exactly which options a specialist handed to the aggregator
_ID_RE = {"flights": r"\b(?:OB|RT)\d{2}\b", "hotel": r"\bH\d{2}\b", "activities": r"\bA\d{2}\b"}


def _option_ids(domain, text):
    return sorted(set(re.findall(_ID_RE[domain], text or "")))

_KEY_DATA = {
    "flights": "id, type, departure, arrival, price, checked_bag_fee",
    "hotel": "id, name, zone, stars, price_per_night, tourist_tax_per_night, rating",
    "activities": "id, name, category, zone, price, slot, open_days, rating",
}
# per-domain config: search tool, cap on search calls, and the role instruction
_SPEC = {
    "flights": {"tool": "search_flights", "cap": 10, "role": (
        "you are the flights specialist. Use ONLY search_flights to find options. Report your "
        "TOP 3 outbound AND top 3 return options as a concise list, each with its key data "
        f"({_KEY_DATA['flights']}). Do NOT plan the whole trip or pick a final combination.")},
    "hotel": {"tool": "search_hotels", "cap": 10, "role": (
        "you are the hotel specialist. Use ONLY search_hotels to find options. Report your TOP 3 "
        f"hotel options as a concise list, each with its key data ({_KEY_DATA['hotel']}). Do NOT "
        "plan the whole trip or pick a final combination.")},
    "activities": {"tool": "search_activities", "cap": 15, "role": (
        "you are the activities specialist. Use ONLY search_activities to assemble a BROAD "
        "SHORTLIST of up to 12 candidate activities. The plan can hold up to 3 activities per "
        "day across several days, so your shortlist must give the aggregator room: cover the "
        "different SLOTS (morning/afternoon/evening), offer several options per category, make "
        "sure EVERY category required by preferences.min_activities_per_category is well "
        "represented, and prefer higher-rated activities that are open on the trip days. For "
        f"each candidate include its key data ({_KEY_DATA['activities']}). Do NOT pick a final "
        "set or plan the trip — just report the shortlist of up to 12.")},
}
_SUBMIT_SCHEMA = [t for t in TOOL_SCHEMAS if t["name"] == "submit_plan"]


def _specialist(client, meter, case, domain):
    cfg = _SPEC[domain]
    tools = [t for t in TOOL_SCHEMAS if t["name"] == cfg["tool"]]
    box = ToolBox(case)
    system = SYSTEM + "\n\nYOUR ROLE: " + cfg["role"]
    ask = ("Assemble and report your shortlist of up to 12 candidate activities."
           if domain == "activities" else f"Find and report your {domain} options.")
    messages = [{"role": "user", "content": common.request_block(case) + "\n\n" + ask}]
    res = common.agentic_loop(
        client, meter, system, messages,
        full_tools=tools, counted_names={cfg["tool"]}, cap=cfg["cap"], floor_tools=[],
        dispatch=lambda n, i: (box.run(n, i), False),
        submit_name=None, remind_text="")
    return {"text": res["last_text"], "transcript": res["transcript"],
            "option_ids": _option_ids(domain, res["last_text"])}


def _aggregate(client, meter, case, options):
    box = ToolBox(case)
    system = SYSTEM + (
        "\n\nYOUR ROLE: you are the aggregator. You CANNOT search. Using ONLY the specialists' "
        "options below, choose the best valid combination within budget and call submit_plan. "
        "Recompute the real cost per the rules before submitting.")
    body = (common.request_block(case) +
            "\n\nFLIGHT OPTIONS:\n" + options["flights"]["text"] +
            "\n\nHOTEL OPTIONS:\n" + options["hotel"]["text"] +
            "\n\nACTIVITY OPTIONS:\n" + options["activities"]["text"] +
            "\n\nChoose the final plan and call submit_plan.")
    messages = [{"role": "user", "content": body}]

    def dispatch(name, inp):
        if name == "submit_plan":
            box.run("submit_plan", inp)
            return {"status": "received"}, True
        return {"error": "the aggregator cannot search; use only the given options"}, False

    res = common.agentic_loop(
        client, meter, system, messages,
        full_tools=_SUBMIT_SCHEMA, counted_names=set(), cap=10 ** 9, floor_tools=_SUBMIT_SCHEMA,
        dispatch=dispatch, submit_name="submit_plan",
        remind_text="You must call submit_plan with the final plan now.")
    return box.submitted, res["end_reason"], res["transcript"]


def run(case, client=None):
    client = client or anthropic.Anthropic(max_retries=2)
    meter = common.Meter()
    t0 = perf_counter()

    options = {}
    lock = threading.Lock()

    def work(domain):
        txt = _specialist(client, meter, case, domain)
        with lock:
            options[domain] = txt

    with ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(work, ("flights", "hotel", "activities")))

    plan, end_reason, agg_transcript = _aggregate(client, meter, case, options)
    latency = perf_counter() - t0
    audit = {
        "specialists": {d: {"option_ids": options[d]["option_ids"], "transcript": options[d]["transcript"]}
                        for d in options},
        "aggregator": {"transcript": agg_transcript, "end_reason": end_reason},
    }
    return {
        "plan": plan, "cost_usd": meter.cost(), "latency_s": round(latency, 2),
        "llm_calls": meter.llm_calls, "subagents_launched": 3, "end_reason": end_reason,
        "tokens_in": meter.tin, "tokens_out": meter.tout, "audit": audit,
    }
