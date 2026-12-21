"""The web API: server-issued sessions, unknown sessions, reset, and honest errors."""
from __future__ import annotations

from fastapi.testclient import TestClient

import app as web
from bookkeeper import llm

client = TestClient(web.app)


def test_sessions_are_issued_by_the_server_and_unknown_ids_are_refused():
    first = client.post("/session").json()["session_id"]
    second = client.post("/session").json()["session_id"]
    assert first != second and len(first) >= 20
    resp = client.post("/chat", json={"session_id": "web-guessed", "message": "hi"})
    assert resp.status_code == 404


def test_reset_needs_only_a_session_id():
    session_id = client.post("/session").json()["session_id"]
    assert client.post("/reset", json={"session_id": session_id}).json() == {"ok": True}


def test_model_failure_returns_503_with_an_honest_reply(monkeypatch):
    def no_key(**_):
        raise RuntimeError("ANTHROPIC_API_KEY is not set")

    monkeypatch.setattr(llm, "complete_json", no_key)
    session_id = client.post("/session").json()["session_id"]
    resp = client.post("/chat", json={"session_id": session_id, "message": "Where is my order?"})
    assert resp.status_code == 503
    assert resp.json()["status"] == "Error"
