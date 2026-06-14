"""In-session memory: structured slots + transcript, keyed by session id.

No cross-session persistence — this is a process-local store, which is all the
demo needs (and is called out as a deliberate scope cut in the README).
"""
from __future__ import annotations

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
    # Set once an eligible return has been proposed and is awaiting confirmation:
    # {"order_id": ..., "reason": ...}. Gates the create_return write.
    proposed_return: Optional[dict] = None
    # Tool results accumulated across the session. The supervisor grounds against
    # this (not just the current turn) so facts a tool established on an earlier
    # turn — e.g. item/price from find_orders — still count as grounded.
    evidence: list[dict] = field(default_factory=list)

    def merge_slots(self, new: dict[str, Any]) -> None:
        """Merge extracted slots, never overwriting a filled slot with an empty one."""
        for key, value in (new or {}).items():
            if value:  # ignore "" / None
                self.slots[key] = value


class SessionStore:
    """A trivial in-memory store of SessionState keyed by session id."""

    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}

    def get_or_create(self, session_id: str) -> SessionState:
        """Return the state for ``session_id``, creating it on first use."""
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionState(session_id=session_id)
        return self._sessions[session_id]

    def reset(self, session_id: str) -> None:
        """Drop a session (used by the CLI / tests for a fresh conversation)."""
        self._sessions.pop(session_id, None)


# Process-wide store shared by the orchestrator.
STORE = SessionStore()
