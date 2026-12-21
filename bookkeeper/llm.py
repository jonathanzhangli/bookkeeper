"""Anthropic client + the manual tool-use loop.

We call the Messages API directly and orchestrate the loop ourselves (no agent
framework): the model emits tool calls, we execute them against ``tools.py``,
feed the results back, and repeat until the model returns a final text answer.
"""
from __future__ import annotations

import json
import os
from typing import Any, Callable, Optional

import anthropic
from dotenv import load_dotenv

load_dotenv()

# Sonnet for the router and intent handlers, Haiku for the cheap second-pass
# output supervisor. Each can be overridden from the environment.
ROUTER_MODEL = os.getenv("BOOKKEEPER_ROUTER_MODEL", "claude-sonnet-5-5")
HANDLER_MODEL = os.getenv("BOOKKEEPER_HANDLER_MODEL", "claude-sonnet-5-5")
SUPERVISOR_MODEL = os.getenv("BOOKKEEPER_SUPERVISOR_MODEL", "claude-haiku-5-5")

MAX_TOKENS = 1024
MAX_TOOL_ITERS = 8
HANDOFF_TEXT = "I'm having trouble completing that right now — let me connect you with a teammate."

_client: Optional[anthropic.Anthropic] = None


def client() -> anthropic.Anthropic:
    """Return a lazily-constructed Anthropic client (reads ANTHROPIC_API_KEY)."""
    global _client
    if _client is None:
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        _client = anthropic.Anthropic()
    return _client


def text_of(content: Any) -> str:
    """Concatenate the text blocks of a message content list (objects or dicts)."""
    parts: list[str] = []
    for block in content:
        btype = getattr(block, "type", None) or (block.get("type") if isinstance(block, dict) else None)
        if btype == "text":
            parts.append(getattr(block, "text", None) or block.get("text", ""))
    return "".join(parts).strip()


def complete_json(model: str, system: str, user: str, schema: dict) -> dict:
    """Single structured-output call: returns a dict validated against ``schema``."""
    resp = client().messages.create(
        model=model,
        max_tokens=MAX_TOKENS,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"format": {"type": "json_schema", "schema": schema}},
    )
    return json.loads(text_of(resp.content))


def complete_text(
    model: str,
    system: str,
    messages: list[dict],
    max_tokens: int = MAX_TOKENS,
    tools: Optional[list[dict]] = None,
) -> str:
    """Single text completion over an existing message list, never calling a tool.

    Pass ``tools`` when ``messages`` contains tool_use / tool_result blocks: the
    definitions are sent with ``tool_choice: none``, so the model can read that
    history but must answer in text.
    """
    kwargs: dict[str, Any] = {}
    if tools:
        kwargs = {"tools": tools, "tool_choice": {"type": "none"}}
    resp = client().messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=messages,
        **kwargs,
    )
    return text_of(resp.content)


def run_tool_loop(
    model: str,
    system: str,
    messages: list[dict],
    tools: list[dict],
    tool_functions: dict[str, Callable[..., Any]],
    guards: Optional[dict[str, Callable[[dict], Optional[dict]]]] = None,
    max_iters: int = MAX_TOOL_ITERS,
) -> tuple[str, list[dict], list[dict]]:
    """Run the agentic tool-use loop for one turn.

    ``messages`` is the running transcript and is mutated in place with the
    assistant tool-use rounds and the tool_result turns, but NOT with the final
    assistant text (the orchestrator appends that once the supervisor approves).

    ``guards`` maps a tool name to a function that inspects the proposed args and
    either returns ``None`` (allow) or a result dict to substitute instead of
    executing (used to confirm-gate ``create_return``).

    Returns ``(final_text, tool_calls, evidence)`` where ``tool_calls`` is a
    UI-facing record of each call and ``evidence`` is the raw tool results this
    turn (fed to the output supervisor for grounding).
    """
    guards = guards or {}
    tool_calls: list[dict] = []
    evidence: list[dict] = []

    for _ in range(max_iters):
        resp = client().messages.create(
            model=model,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=messages,
            tools=tools,
        )

        if resp.stop_reason == "max_tokens":
            # A reply cut off mid-sentence is not an answer; hand off instead of shipping it.
            print("[llm] reply hit max_tokens, handing off instead of sending it truncated")
            return HANDOFF_TEXT, tool_calls, evidence
        if resp.stop_reason != "tool_use":
            return text_of(resp.content), tool_calls, evidence

        # Keep the assistant turn (incl. tool_use blocks) in the transcript.
        messages.append({"role": "assistant", "content": resp.content})

        tool_results = []
        for block in resp.content:
            if getattr(block, "type", None) != "tool_use":
                continue
            name, args, use_id = block.name, dict(block.input), block.id

            guard = guards.get(name)
            if guard is not None and (blocked := guard(args)) is not None:
                result = blocked
            else:
                fn = tool_functions.get(name)
                if fn is None:
                    result = {"error": f"unknown tool: {name}"}
                else:
                    try:
                        result = fn(**args)
                    except Exception as exc:  # surface bad inputs back to the model
                        result = {"error": f"{type(exc).__name__}: {exc}"}

            tool_calls.append({"name": name, "input": args, "result": result})
            evidence.append({"tool": name, "input": args, "result": result})
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": use_id,
                "content": json.dumps(result),
            })

        messages.append({"role": "user", "content": tool_results})

    # Safety valve: too many tool rounds without a final answer.
    return HANDOFF_TEXT, tool_calls, evidence
