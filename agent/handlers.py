"""Per-intent handlers: each wires its operating-procedure prompt to ONLY that
intent's allowed tools and runs the tool-use loop."""
from __future__ import annotations

from typing import Optional

from . import llm, prompts, tools
from .memory import SessionState


def _system_for(intent: str, state: SessionState, injection: bool) -> str:
    """Compose the scoped system prompt for an intent handler."""
    parts = [prompts.GLOBAL_SYSTEM, prompts.PROCEDURES[intent]]
    if state.slots:
        known = ", ".join(f"{k}={v}" for k, v in state.slots.items())
        parts.append(f"Known so far this conversation: {known}.")
    if intent == "return_refund" and state.proposed_return:
        parts.append(
            "The customer has already been asked to confirm this return. If their "
            "latest message confirms, call create_return now."
        )
    if injection:
        parts.append(prompts.INJECTION_NOTICE)
    return "\n\n".join(parts)


def _create_return_guard(state: SessionState):
    """Confirm-gate: block create_return until an eligible return has been
    proposed and is awaiting the customer's explicit yes."""

    def guard(args: dict) -> Optional[dict]:
        if not state.proposed_return:
            print("[guard] create_return blocked — confirmation not yet given")
            return {
                "error": "confirmation_required",
                "message": "Do not create the return yet. Restate the item and "
                           "refund estimate, and ask the customer to confirm first.",
            }
        return None

    return guard


def run(intent: str, state: SessionState, injection: bool) -> tuple[str, list[dict], list[dict]]:
    """Run the handler for ``intent`` over the session's running transcript.

    Returns ``(draft_reply, tool_calls, evidence)``.
    """
    system = _system_for(intent, state, injection)
    allowed = prompts.INTENT_TOOLS[intent]
    guards = {"create_return": _create_return_guard(state)} if intent == "return_refund" else None

    return llm.run_tool_loop(
        model=llm.HANDLER_MODEL,
        system=system,
        messages=state.messages,
        tools=tools.schemas_for(allowed),
        tool_functions=tools.TOOL_FUNCTIONS,
        guards=guards,
    )
