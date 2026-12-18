"""The turn orchestrator: guardrails -> router -> handler -> supervisor.

Owns one customer turn end to end and returns a structured result the CLI and
web UI both render.
"""
from __future__ import annotations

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
CLARIFY_MSG = (
    "Happy to help! Are you asking about an order's status, a return or refund, or "
    "a general policy question?"
)


def _finish_simple(state: SessionState, intent: str, confidence: float, reply: str) -> dict:
    """Emit a tool-free reply (clarify / decline) that is grounded by definition."""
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


def update_return_gate(state: SessionState, evidence: list[dict]) -> None:
    """Maintain the confirm-gate flag from this turn's tool results.

    A successful ``create_return`` clears the proposal (re-gating any future
    write); an eligible ``check_return_eligibility`` result opens one, which the
    customer must confirm on a later turn.
    """
    for item in evidence:
        if item["tool"] == "create_return" and "rma" in item["result"]:
            state.proposed_return = None  # write done; re-gate any future return
            return
    for item in evidence:
        if item["tool"] == "check_return_eligibility" and item["result"].get("eligible"):
            state.proposed_return = {
                "order_id": item["input"].get("order_id", ""),
                "reason": state.slots.get("return_reason", ""),
            }
            return


def handle_turn(session_id: str, message: str) -> dict[str, Any]:
    """Process one customer message and return the structured turn result."""
    state = STORE.get_or_create(session_id)
    guard = guardrails.check_input(message)
    state.messages.append({"role": "user", "content": message})

    routed = route(state, message)
    state.merge_slots(routed["slots"])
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
        retry = llm.complete_text(llm.HANDLER_MODEL, strict_system, state.messages)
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

    update_return_gate(state, evidence)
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
