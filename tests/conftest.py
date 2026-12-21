"""Shared fixtures. Every test runs offline: model calls are replaced with fakes."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bookkeeper import llm  # noqa: E402
from bookkeeper.memory import SessionState  # noqa: E402


def text_block(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def tool_use_block(name: str, args: dict, use_id: str = "tu_1") -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", name=name, input=args, id=use_id)


class FakeClient:
    """Stands in for ``anthropic.Anthropic``: replays scripted responses."""

    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self._responses.pop(0)


@pytest.fixture
def fake_client(monkeypatch):
    """Install a FakeClient built from a list of (stop_reason, content) pairs."""

    def install(*responses: tuple[str, list]) -> FakeClient:
        client = FakeClient([SimpleNamespace(stop_reason=r, content=c) for r, c in responses])
        monkeypatch.setattr(llm, "_client", client)
        return client

    return install


@pytest.fixture(autouse=True)
def _fresh_returns():
    """Opened returns are process-wide; give every test a clean slate."""
    from bookkeeper import tools

    tools.reset_returns()
    yield
    tools.reset_returns()


@pytest.fixture
def state() -> SessionState:
    return SessionState(session_id="test")
