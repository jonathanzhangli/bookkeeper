"""Intent router: one structured LLM call -> {intent, confidence, slots}."""
from __future__ import annotations

import json
import re
from typing import Any

from . import llm, prompts
from .llm import text_of
from .memory import SessionState


def _transcript(state: SessionState, latest: str) -> str:
    """Render the conversation as plain text for the router to classify."""
    lines: list[str] = []
    for msg in state.messages:
        role = msg["role"]
        content = msg["content"]
        text = content if isinstance(content, str) else text_of(content)
        if text:
            lines.append(f"{'Customer' if role == 'user' else 'Assistant'}: {text}")
    # The orchestrator appends the latest message to the transcript before routing;
    # add it here only if it isn't there yet, so the router never sees it twice.
    last = state.messages[-1] if state.messages else None
    if not (last and last["role"] == "user" and last["content"] == latest):
        lines.append(f"Customer: {latest}")
    if state.slots:
        slot_str = ", ".join(f"{k}={v}" for k, v in state.slots.items())
        lines.append(f"\n(Known so far: {slot_str})")
    return "\n".join(lines)


INTENTS = tuple(prompts.ROUTER_SCHEMA["properties"]["intent"]["enum"])
SLOT_NAMES = tuple(prompts.ROUTER_SCHEMA["properties"]["slots"]["properties"])
CONFIRMATIONS = tuple(prompts.ROUTER_SCHEMA["properties"]["confirmation"]["enum"])
# Slots with a fixed shape are validated; anything else extracted for them is dropped.
_SLOT_FORMATS = {
    "email": re.compile(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}"),
    "order_id": re.compile(r"ORD-\d{4}", re.IGNORECASE),
}


def _fallback() -> dict[str, Any]:
    """Safe default: a zero-confidence clarify, so the agent asks rather than guesses."""
    return {"intent": "clarify", "confidence": 0.0, "confirmation": "none", "slots": {k: "" for k in SLOT_NAMES}}


def normalize(raw: Any) -> dict[str, Any]:
    """Coerce a router response into ``{"intent", "confidence", "slots"}``.

    Structured output should already match the schema, but this is the trust
    boundary between model output and control flow, so validate anyway: unknown
    intents fall back to ``clarify``, confidence is clamped to [0, 1], and slots
    are restricted to known names with string values (unknown keys dropped,
    missing ones filled with ``""``). email and order_id must match their format
    exactly or are blanked. Confirmation defaults to ``"none"``, so an
    unexpected value can never count as a yes.
    """
    if not isinstance(raw, dict):
        return _fallback()
    intent = raw.get("intent")
    if intent not in INTENTS:
        return _fallback()
    try:
        confidence = min(max(float(raw.get("confidence", 0.0)), 0.0), 1.0)
    except (TypeError, ValueError):
        confidence = 0.0
    raw_slots = raw.get("slots") if isinstance(raw.get("slots"), dict) else {}
    slots = {}
    for key in SLOT_NAMES:
        value = raw_slots.get(key)
        value = value.strip() if isinstance(value, str) else ""
        pattern = _SLOT_FORMATS.get(key)
        if pattern and not pattern.fullmatch(value):
            value = ""
        slots[key] = value.upper() if key == "order_id" else value
    confirmation = raw.get("confirmation")
    if confirmation not in CONFIRMATIONS:
        confirmation = "none"
    return {"intent": intent, "confidence": confidence, "confirmation": confirmation, "slots": slots}


def route(state: SessionState, latest: str) -> dict[str, Any]:
    """Classify the latest customer message and extract slots.

    Returns ``{"intent": str, "confidence": float, "slots": dict}``. On any
    failure, falls back to a low-confidence ``clarify`` so the orchestrator asks
    one focused question rather than guessing.

    Only malformed output falls back. API and configuration errors (no key, auth,
    outage) propagate, so the orchestrator reports them instead of a fake
    "Grounded" clarifying reply.
    """
    try:
        raw = llm.complete_json(
            model=llm.ROUTER_MODEL,
            system=prompts.ROUTER_SYSTEM,
            user=_transcript(state, latest),
            schema=prompts.ROUTER_SCHEMA,
        )
    except (json.JSONDecodeError, KeyError, TypeError) as exc:  # malformed output -> safe fallback
        print(f"[router] unparseable output, defaulting to clarify: {exc}")
        return _fallback()

    result = normalize(raw)
    print(f"[router] intent={result['intent']} confidence={result['confidence']:.2f} "
          f"confirmation={result['confirmation']} slots={result['slots']}")
    return result
