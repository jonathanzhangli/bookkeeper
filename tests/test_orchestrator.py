"""Turn-level control flow with the router, handler, and supervisor stubbed."""
from __future__ import annotations

import pytest

from bookkeeper import handlers, llm, orchestrator, supervisor
from bookkeeper.memory import STORE


@pytest.fixture(autouse=True)
def fresh_session():
    STORE.reset("orch")
    yield
    STORE.reset("orch")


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
