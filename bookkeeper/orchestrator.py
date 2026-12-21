"""The turn orchestrator: guardrails -> router -> handler -> supervisor.

Owns one customer turn end to end and returns a structured result the CLI and
web UI both render.
"""
from __future__ import annotations

import copy
from typing import Any

from . import guardrails, handlers, llm, prompts, supervisor, tools
from .memory import STORE, SessionState
from .router import route

# Below this router confidence we treat the turn as ambiguous.
CONFIDENCE_THRESHOLD = 0.6

DECLINE_MSG = (
    "I'm sorry, but I can only help with Bookly orders, returns and refunds, and "
    "store policies. Is there something along those lines I can help you with?"
)
ERROR_MSG = (
    "Sorry, I'm having a technical problem and couldn't complete that. Please try "
    "again in a moment."
)
CLARIFY_MSG = (
    "Happy to help! Are you asking about an order's status, a return or refund, or "
    "a general policy question?"
)


def _finish_simple(state: SessionState, intent: str, confidence: float, reply: str) -> dict:
    """Emit a tool-free reply (clarify / decline) that is grounded by definition."""
    state.confirmed_return = None
    state.messages.append({"role": "assistant", "content": reply})
    return {
        "reply": reply,
        "intent": intent,
        "confidence": confidence,
        "tool_calls": [],
        "supervisor": {"grounded": True, "on_scope": True},
        "status": "Grounded",
        "slots": dict(state.slots),
    }


def resolve_confirmation(state: SessionState, confirmation: str) -> None:
    """Decide, in code, whether this turn may write.

    A pending offer lives for exactly one turn. If the customer's message is a
    clear yes (the router's ``confirmation`` field) and the offer was made on the
    previous turn, this turn may create that one return. Anything else (a no, a
    hesitation, a new topic, or a stale offer) closes the offer, so a later
    unrelated turn can never trigger the write.
    """
    proposed, state.proposed_return, state.confirmed_return = state.proposed_return, None, None
    if proposed and confirmation == "yes" and proposed["turn"] == state.turn - 1:
        state.confirmed_return = proposed


def update_return_gate(state: SessionState, evidence: list[dict], escalated: bool = False) -> None:
    """Record a new offer from this turn's tool results, after the turn is answered.

    An eligible ``check_return_eligibility`` result opens an offer for the next
    turn to confirm, unless a return was created this turn or the turn was
    escalated to a human (the customer never saw the offer).
    """
    state.confirmed_return = None  # confirmations never carry over to a later turn
    if escalated or any(i["tool"] == "create_return" and "rma" in i["result"] for i in evidence):
        return
    for item in evidence:
        if item["tool"] == "check_return_eligibility" and item["result"].get("eligible"):
            state.proposed_return = {
                "order_id": item["input"].get("order_id", ""),
                "email": item["input"].get("email", ""),
                "turn": state.turn,
            }
            return


def handle_turn(session_id: str, message: str) -> dict[str, Any]:
    """Process one customer message and return the structured turn result.

    If a model call fails (outage, missing or invalid key), the session is rolled
    back to how it was before the message, so the customer can simply retry, and
    the result has status "Error" instead of a reply that looks healthy.
    """
    state = STORE.get_or_create(session_id)
    with state.lock:
        return _handle_turn_safely(state, message)


def _handle_turn_safely(state: SessionState, message: str) -> dict[str, Any]:
    """Run one turn; on a model failure, restore the session and report an error."""
    snapshot = copy.deepcopy(
        {k: getattr(state, k) for k in ("messages", "slots", "turn", "last_intent", "proposed_return", "evidence")}
    )
    try:
        return _handle_turn(state, message)
    except Exception as exc:
        print(f"[orchestrator] turn failed, session rolled back: {type(exc).__name__}: {exc}")
        for key, value in snapshot.items():
            setattr(state, key, value)
        state.confirmed_return = None
        return {
            "reply": ERROR_MSG,
            "intent": None,
            "confidence": 0.0,
            "tool_calls": [],
            "supervisor": {"grounded": False, "on_scope": True},
            "status": "Error",
            "error": type(exc).__name__,
            "slots": dict(state.slots),
        }


def _handle_turn(state: SessionState, message: str) -> dict[str, Any]:
    """One turn, assuming every model call succeeds (handle_turn deals with failures)."""
    state.turn += 1
    guard = guardrails.check_input(message)
    state.messages.append({"role": "user", "content": message})

    routed = route(state, message)
    state.merge_slots(routed["slots"])
    resolve_confirmation(state, routed.get("confirmation", "none"))
    intent = routed["intent"]
    confidence = float(routed["confidence"])

    if intent == "out_of_scope":
        return _finish_simple(state, "out_of_scope", confidence, DECLINE_MSG)

    if intent == "clarify" or confidence < CONFIDENCE_THRESHOLD:
        if state.last_intent in prompts.INTENT_TOOLS:
            intent = state.last_intent  # continue the in-progress flow
        else:
            return _finish_simple(state, "clarify", confidence, CLARIFY_MSG)

    state.last_intent = intent
    draft, tool_calls, evidence = handlers.run(intent, state, guard.injection)

    # Accumulate this turn's tool results so the supervisor grounds against every
    # fact the agent has gathered this session (bounded to keep the prompt small).
    state.evidence.extend(evidence)
    state.evidence = state.evidence[-15:]

    # Output supervisor: grounding + scope, one stricter retry, else escalate.
    verdict = supervisor.check(draft, state.evidence)
    status = "Grounded"
    if not (verdict["grounded"] and verdict["on_scope"]):
        strict_system = handlers.system_for(intent, state, guard.injection) + prompts.STRICT_RETRY
        # The transcript holds this turn's tool_use/tool_result blocks, which the API
        # only accepts alongside tool definitions; tool_choice none keeps it text-only.
        retry = llm.complete_text(
            llm.HANDLER_MODEL, strict_system, state.messages,
            tools=tools.schemas_for(prompts.INTENT_TOOLS[intent]),
        )
        verdict_retry = supervisor.check(retry, state.evidence)
        if verdict_retry["grounded"] and verdict_retry["on_scope"]:
            draft, verdict = retry, verdict_retry
        else:
            ticket = tools.escalate_to_human(
                reason="ungrounded_or_off_scope",
                summary=f"Could not ground a reply to: {message}",
            )
            draft = (
                "I'm not able to answer that accurately, so I'm connecting you with "
                f"a teammate who can help (ticket {ticket['ticket_id']})."
            )
            tool_calls.append({
                "name": "escalate_to_human",
                "input": {"reason": "ungrounded_or_off_scope"},
                "result": ticket,
            })
            verdict = {"grounded": True, "on_scope": True, "issues": "escalated"}
            status = "Escalated"

    update_return_gate(state, evidence, escalated=(status == "Escalated"))
    state.messages.append({"role": "assistant", "content": draft})

    return {
        "reply": draft,
        "intent": intent,
        "confidence": confidence,
        "tool_calls": tool_calls,
        "supervisor": {"grounded": verdict["grounded"], "on_scope": verdict["on_scope"]},
        "status": status,
        "slots": dict(state.slots),
    }
