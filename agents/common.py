"""Shared agent machinery: model config, a thread-safe cost meter, and a generic tool-use
loop with the same protections for every variant (high max_tokens, adaptive thinking,
stop_reason handling, a submit reminder, and explicit end reasons:
submitted / truncated / no_submit / tool_limit / done).
"""
import json
import threading
from concurrent.futures import ThreadPoolExecutor

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 16000
THINKING = {"type": "adaptive"}
PRICE_IN, PRICE_OUT = 0.10, 0.50          # USD / 1M tokens (Haiku 5.5)
MAX_TURNS = 45                            # hard cap on model calls per agent, bounds cost


class Meter:
    """Accumulates token usage and LLM call count across one variant (including subagents)."""

    def __init__(self):
        self.tin = self.tout = self.llm_calls = 0
        self._lock = threading.Lock()

    def add(self, resp):
        with self._lock:
            self.tin += resp.usage.input_tokens
            self.tout += resp.usage.output_tokens
            self.llm_calls += 1

    def cost(self):
        return round((self.tin * PRICE_IN + self.tout * PRICE_OUT) / 1e6, 6)


def text_of(resp):
    return "".join(b.text for b in resp.content if b.type == "text").strip()


def serialize_messages(messages):
    """JSON-serializable transcript of a message list (SDK content blocks -> plain dicts)."""
    out = []
    for m in messages:
        role, content = m["role"], m["content"]
        if isinstance(content, str):
            out.append({"role": role, "blocks": [{"type": "text", "text": content}]})
            continue
        blocks = []
        for b in content:
            if isinstance(b, dict):
                t = b.get("type")
                if t == "tool_result":
                    blocks.append({"type": "tool_result", "content": str(b.get("content"))[:1200]})
                elif t == "text":
                    blocks.append({"type": "text", "text": b.get("text", "")})
                else:
                    blocks.append({"type": t or "unknown"})
            else:
                t = getattr(b, "type", "?")
                if t == "text":
                    blocks.append({"type": "text", "text": b.text})
                elif t == "tool_use":
                    blocks.append({"type": "tool_use", "name": b.name, "input": b.input})
                else:
                    blocks.append({"type": t})      # thinking etc.: type only
        out.append({"role": role, "blocks": blocks})
    return out


def request_block(case):
    req = {k: case[k] for k in ("id", "outbound_date", "return_date", "budget", "checked_bag", "preferences")}
    return "REQUEST:\n" + json.dumps(req, ensure_ascii=False, indent=2)


def agentic_loop(client, meter, system, messages, *, full_tools, counted_names, cap,
                 floor_tools, dispatch, submit_name, remind_text, parallel=False,
                 max_turns=MAX_TURNS):
    """Drive a tool-use loop. `dispatch(name, input) -> (content, is_terminal)` executes a tool;
    is_terminal True (submit) ends the loop. Tools named in `counted_names` count against `cap`;
    once reached, only `floor_tools` are offered. Returns dict(end_reason, turns, last_text).
    `parallel` runs multiple tool calls in one turn concurrently (used for parallel delegation).
    """
    counted = 0
    reminded = False
    last_text = ""
    end_reason = None
    turns = 0
    while True:
        if turns >= max_turns:
            end_reason = "tool_limit"
            break
        tools = full_tools if counted < cap else floor_tools
        kwargs = dict(model=MODEL, max_tokens=MAX_TOKENS, system=system, thinking=THINKING,
                      messages=messages)
        if tools:
            kwargs["tools"] = tools
        resp = client.messages.create(**kwargs)
        turns += 1
        meter.add(resp)
        last_text = text_of(resp) or last_text

        if resp.stop_reason == "tool_use":
            messages.append({"role": "assistant", "content": resp.content})
            calls = [b for b in resp.content if b.type == "tool_use"]

            def _do(b):
                return b.id, dispatch(b.name, b.input or {})

            if parallel and len(calls) > 1:
                with ThreadPoolExecutor(max_workers=len(calls)) as ex:
                    outs = dict(ex.map(_do, calls))
            else:
                outs = dict(_do(b) for b in calls)

            results, terminal = [], False
            for b in calls:
                if b.name in counted_names:
                    counted += 1
                content, term = outs[b.id]
                terminal = terminal or term
                results.append({"type": "tool_result", "tool_use_id": b.id,
                                "content": json.dumps(content, ensure_ascii=False)})
            messages.append({"role": "user", "content": results})
            if terminal:
                end_reason = "submitted"
                break
            if counted >= cap and submit_name and not reminded:
                messages.append({"role": "user", "content": remind_text})
                reminded = True
            continue

        if resp.stop_reason == "max_tokens":
            messages.append({"role": "assistant", "content": resp.content})
            end_reason = "truncated"
            break
        if resp.stop_reason == "end_turn":
            if submit_name and not reminded:
                messages.append({"role": "assistant", "content": resp.content})
                messages.append({"role": "user", "content": remind_text})
                reminded = True
                continue
            messages.append({"role": "assistant", "content": resp.content})
            end_reason = "no_submit" if submit_name else "done"
            break
        messages.append({"role": "assistant", "content": resp.content})
        end_reason = resp.stop_reason or "unknown"
        break

    return {"end_reason": end_reason, "turns": turns, "last_text": last_text,
            "transcript": serialize_messages(messages)}
