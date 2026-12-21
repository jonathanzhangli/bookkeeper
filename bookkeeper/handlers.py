"""Per-intent handlers: each wires its operating-procedure prompt to ONLY that
intent's allowed tools and runs the tool-use loop."""
from __future__ import annotations

from typing import Callable, Optional

from . import llm, prompts, tools
from .memory import SessionState


SYSTEM_PROMPT_SLOTS = ("email", "order_id")  # validated by router.normalize


def system_for(intent: str, state: SessionState, injection: bool) -> str:
    """Compose the scoped system prompt for an intent handler."""
    parts = [prompts.GLOBAL_SYSTEM, prompts.PROCEDURES[intent]]
    # Only format-validated slots go into the system prompt. Free text such as the
    # return reason stays in the conversation as customer content, so customer
    # words never appear with system-level authority.
    known = ", ".join(f"{k}={state.slots[k]}" for k in SYSTEM_PROMPT_SLOTS if state.slots.get(k))
    if known:
        parts.append(f"Known so far this conversation: {known}.")
    if intent == "return_refund" and state.confirmed_return:
        parts.append(
            f"The customer has confirmed the return of order "
            f"{state.confirmed_return['order_id']}. Call create_return for that order now."
        )
    if injection:
        parts.append(prompts.INJECTION_NOTICE)
    return "\n\n".join(parts)


def create_return_gate(state: SessionState) -> Callable[[dict], Optional[dict]]:
    """Confirm-gate for the only write.

    Blocks ``create_return`` unless the orchestrator recorded, for this turn, that
    the customer confirmed an eligible return offered on the previous turn
    (``state.confirmed_return``), and the call targets that same order. Whether
    the customer said yes is decided in code from the router's structured
    ``confirmation`` field, not by the handler model.
    Returns a callable that yields ``None`` to allow, or a substitute result.
    """

    def gate(args: dict) -> Optional[dict]:
        proposed = state.confirmed_return
        if not proposed:
            print("[gate] create_return blocked: no confirmed proposal yet")
            return {
                "error": "confirmation_required",
                "message": "Do not create the return yet. Restate the item and "
                           "refund estimate, and ask the customer to confirm first.",
            }
        requested = (args.get("order_id") or "").strip().upper()
        same_owner = (args.get("email") or "").strip().lower() == (proposed.get("email") or "").strip().lower()
        if requested != (proposed.get("order_id") or "").strip().upper() or not same_owner:
            print(f"[gate] create_return blocked: {requested!r} is not the proposed order")
            return {
                "error": "order_mismatch",
                "message": "That order was not the one checked and confirmed. Check "
                           "eligibility for it and ask the customer to confirm first.",
            }
        return None

    return gate


def run(intent: str, state: SessionState, injection: bool) -> tuple[str, list[dict], list[dict]]:
    """Run the handler for ``intent`` over the session's running transcript.

    Returns ``(draft_reply, tool_calls, evidence)``.
    """
    system = system_for(intent, state, injection)
    allowed = prompts.INTENT_TOOLS[intent]
    guards = {"create_return": create_return_gate(state)} if intent == "return_refund" else None

    return llm.run_tool_loop(
        model=llm.HANDLER_MODEL,
        system=system,
        messages=state.messages,
        tools=tools.schemas_for(allowed),
        # Only this intent's functions are executable, not just advertised: a
        # hallucinated out-of-scope tool name comes back as "unknown tool".
        tool_functions={name: tools.TOOL_FUNCTIONS[name] for name in allowed},
        guards=guards,
    )
