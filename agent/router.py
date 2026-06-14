"""Intent router: one structured LLM call -> {intent, confidence, slots}."""
from __future__ import annotations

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
    lines.append(f"Customer: {latest}")
    if state.slots:
        slot_str = ", ".join(f"{k}={v}" for k, v in state.slots.items())
        lines.append(f"\n(Known so far: {slot_str})")
    return "\n".join(lines)


def route(state: SessionState, latest: str) -> dict[str, Any]:
    """Classify the latest customer message and extract slots.

    Returns ``{"intent": str, "confidence": float, "slots": dict}``. On any
    failure, falls back to a low-confidence ``clarify`` so the orchestrator asks
    one focused question rather than guessing.
    """
    try:
        result = llm.complete_json(
            model=llm.ROUTER_MODEL,
            system=prompts.ROUTER_SYSTEM,
            user=_transcript(state, latest),
            schema=prompts.ROUTER_SCHEMA,
        )
    except Exception as exc:  # network / parse failure -> safe fallback
        print(f"[router] error, defaulting to clarify: {exc}")
        return {"intent": "clarify", "confidence": 0.0,
                "slots": {"email": "", "order_id": "", "return_reason": ""}}

    print(f"[router] intent={result['intent']} confidence={result['confidence']:.2f} "
          f"slots={result['slots']}")
    return result
