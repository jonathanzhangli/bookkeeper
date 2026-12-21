"""In-session memory: structured slots + transcript, keyed by session id.

No cross-session persistence: this is a process-local store (a known limitation,
see the README).
"""
from __future__ import annotations

import secrets
import threading
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class SessionState:
    """Everything we remember about one conversation."""

    session_id: str
    # Filled slots carried across turns. Values are strings (or absent).
    slots: dict[str, str] = field(default_factory=dict)
    # Full Anthropic-format message list, incl. tool_use / tool_result blocks.
    messages: list[dict] = field(default_factory=list)
    # The intent of the flow currently in progress (for slot-filling follow-ups).
    last_intent: Optional[str] = None
    # Number of customer turns handled so far.
    turn: int = 0
    # An eligible return offered to the customer and awaiting their answer:
    # {"order_id": ..., "turn": <turn it was offered on>}. It lives for one turn:
    # the next customer message either confirms it or closes it.
    proposed_return: Optional[dict] = None
    # Set for the current turn only, when the customer's message confirmed the
    # pending offer. The create_return gate allows exactly this order.
    confirmed_return: Optional[dict] = None
    # Tool results accumulated across the session. The supervisor grounds against
    # this (not just the current turn) so facts a tool established on an earlier
    # turn — e.g. item/price from find_orders — still count as grounded.
    evidence: list[dict] = field(default_factory=list)
    # Serializes turns in one session: the web server handles requests on a thread pool.
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def merge_slots(self, new: dict[str, Any]) -> None:
        """Merge extracted slots, never overwriting a filled slot with an empty one."""
        for key, value in (new or {}).items():
            if value:  # ignore "" / None
                self.slots[key] = value


class SessionStore:
    """An in-memory, thread-safe store of SessionState keyed by session id."""

    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}
        self._lock = threading.Lock()

    def create(self) -> str:
        """Start a session with a server-generated, unguessable id (used by the web app)."""
        session_id = secrets.token_urlsafe(16)
        with self._lock:
            self._sessions[session_id] = SessionState(session_id=session_id)
        return session_id

    def exists(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._sessions

    def get_or_create(self, session_id: str) -> SessionState:
        """Return the state for ``session_id``, creating it on first use (CLI, evals, tests)."""
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = SessionState(session_id=session_id)
            return self._sessions[session_id]

    def reset(self, session_id: str) -> None:
        """Drop a session (used by the CLI / tests for a fresh conversation)."""
        with self._lock:
            self._sessions.pop(session_id, None)


# Process-wide store shared by the orchestrator.
STORE = SessionStore()
