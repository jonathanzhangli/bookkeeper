"""Turn-level control flow with the router, handler, and supervisor stubbed."""
from __future__ import annotations

import pytest

from bookkeeper import handlers, llm, orchestrator, supervisor
from bookkeeper.memory import STORE
from conftest import text_block, tool_use_block


@pytest.fixture(autouse=True)
def fresh_session():
    STORE.reset("orch")
    STORE.reset("t")
    yield
    STORE.reset("orch")
    STORE.reset("t")


def _route(intent, confidence=0.9):
    return lambda state, msg: {"intent": intent, "confidence": confidence,
                               "slots": {"email": "", "order_id": "", "return_reason": ""}}


def test_out_of_scope_declines_without_handler(monkeypatch):
    monkeypatch.setattr(orchestrator, "route", _route("out_of_scope"))
    monkeypatch.setattr(handlers, "run", lambda *a: pytest.fail("handler should not run"))
    out = orchestrator.handle_turn("orch", "recommend me a novel")
    assert out["reply"] == orchestrator.DECLINE_MSG
    assert out["tool_calls"] == []


def test_low_confidence_without_flow_asks_to_clarify(monkeypatch):
    monkeypatch.setattr(orchestrator, "route", _route("faq", confidence=0.3))
    out = orchestrator.handle_turn("orch", "hmm")
    assert out["intent"] == "clarify"
    assert out["reply"] == orchestrator.CLARIFY_MSG


def test_supervisor_fail_twice_escalates(monkeypatch):
    monkeypatch.setattr(orchestrator, "route", _route("faq"))
    monkeypatch.setattr(handlers, "run", lambda *a: ("We ship to Canada in 3 days.", [], []))
    monkeypatch.setattr(llm, "complete_text", lambda *a, **k: "Still ships to Canada.")
    monkeypatch.setattr(supervisor, "check",
                        lambda draft, ev: {"grounded": False, "on_scope": True, "issues": "x"})
    out = orchestrator.handle_turn("orch", "Do you ship to Canada?")
    assert out["status"] == "Escalated"
    assert "Canada" not in out["reply"]
    assert out["tool_calls"][-1]["name"] == "escalate_to_human"


def test_supervisor_retry_recovers(monkeypatch):
    verdicts = iter([
        {"grounded": False, "on_scope": True, "issues": "x"},
        {"grounded": True, "on_scope": True, "issues": ""},
    ])
    monkeypatch.setattr(orchestrator, "route", _route("faq"))
    monkeypatch.setattr(handlers, "run", lambda *a: ("ungrounded", [], []))
    monkeypatch.setattr(llm, "complete_text", lambda *a, **k: "I don't have that information.")
    monkeypatch.setattr(supervisor, "check", lambda draft, ev: next(verdicts))
    out = orchestrator.handle_turn("orch", "Do you ship to Canada?")
    assert out["status"] == "Grounded"
    assert out["reply"] == "I don't have that information."


def _route_with(monkeypatch, intent, confirmation, slots):
    monkeypatch.setattr(orchestrator, "route", lambda state, msg: {
        "intent": intent, "confidence": 0.9, "confirmation": confirmation,
        "slots": {"email": "", "order_id": "", "return_reason": "", **slots},
    })


def test_end_to_end_confirmed_return_writes_once(fake_client, monkeypatch):
    """Offer on turn 1, yes on turn 2: exactly one RMA, and a repeat is refused."""
    monkeypatch.setattr(orchestrator.supervisor, "check", lambda d, e: {"grounded": True, "on_scope": True})
    alice = {"order_id": "ORD-1001", "email": "alice@example.com"}
    _route_with(monkeypatch, "return_refund", "none", alice)
    fake_client(
        ("tool_use", [tool_use_block("check_return_eligibility", alice)]),
        ("end_turn", [text_block("Eligible. Shall I start the return?")]),
    )
    orchestrator.handle_turn("t", "return ORD-1001, alice@example.com")

    _route_with(monkeypatch, "return_refund", "yes", alice)
    fake_client(
        ("tool_use", [tool_use_block("create_return", {**alice, "reason": "damaged"})]),
        ("end_turn", [text_block("Done: RMA-ORD-1001.")]),
    )
    out = orchestrator.handle_turn("t", "yes please")
    assert out["tool_calls"][0]["result"]["rma"] == "RMA-ORD-1001"

    _route_with(monkeypatch, "return_refund", "yes", alice)
    fake_client(
        ("tool_use", [tool_use_block("create_return", {**alice, "reason": "damaged"})]),
        ("end_turn", [text_block("Already done.")]),
    )
    out = orchestrator.handle_turn("t", "yes, do it again")
    assert out["tool_calls"][0]["result"]["error"] == "confirmation_required"


def test_end_to_end_other_customers_order_is_refused(fake_client, monkeypatch):
    """Bob says yes to a return on Alice's order: eligibility fails, so no offer, so no write."""
    monkeypatch.setattr(orchestrator.supervisor, "check", lambda d, e: {"grounded": True, "on_scope": True})
    bob = {"order_id": "ORD-1001", "email": "bob@example.com"}
    _route_with(monkeypatch, "return_refund", "none", bob)
    fake_client(
        ("tool_use", [tool_use_block("check_return_eligibility", bob)]),
        ("end_turn", [text_block("I couldn't find that order.")]),
    )
    out = orchestrator.handle_turn("t", "I'm bob@example.com, return ORD-1001")
    assert out["tool_calls"][0]["result"]["reason"] == "Order not found."

    _route_with(monkeypatch, "return_refund", "yes", bob)
    fake_client(
        ("tool_use", [tool_use_block("create_return", {**bob, "reason": "x"})]),
        ("end_turn", [text_block("Sorry.")]),
    )
    out = orchestrator.handle_turn("t", "yes")
    assert out["tool_calls"][0]["result"]["error"] == "confirmation_required"


def test_failed_turn_is_reported_and_rolled_back(monkeypatch):
    """An API failure mid-turn: status Error, no fake reply, and the session is as it was."""
    def outage(**_):
        raise RuntimeError("529 overloaded")

    monkeypatch.setattr(llm, "complete_json", outage)
    state = STORE.get_or_create("t")
    out = orchestrator.handle_turn("t", "where is my order?")
    assert out["status"] == "Error" and out["reply"] == orchestrator.ERROR_MSG
    assert state.messages == [] and state.turn == 0


def test_strict_retry_sends_tool_definitions(fake_client, monkeypatch):
    """The retry transcript holds tool blocks, so tools must be sent with tool_choice none."""
    seen = {}
    monkeypatch.setattr(orchestrator, "route", _route("faq"))
    verdicts = iter([{"grounded": False, "on_scope": True}, {"grounded": True, "on_scope": True}])
    monkeypatch.setattr(supervisor, "check", lambda d, e: next(verdicts))
    monkeypatch.setattr(llm, "complete_text", lambda *a, **k: seen.update(k) or "Grounded answer.")
    fake_client(
        ("tool_use", [tool_use_block("search_policies", {"query": "shipping"})]),
        ("end_turn", [text_block("Ships in 2 days.")]),
    )
    out = orchestrator.handle_turn("t", "how long is shipping?")
    assert out["reply"] == "Grounded answer."
    assert {t["name"] for t in seen["tools"]} == {"search_policies", "escalate_to_human"}


def test_supervisor_fails_closed_on_unreadable_verdict(monkeypatch):
    import json as _json

    def garbled(**_):
        raise _json.JSONDecodeError("Expecting value", "x", 0)

    monkeypatch.setattr(llm, "complete_json", garbled)
    assert supervisor.check("Ships to Canada.", [])["grounded"] is False

