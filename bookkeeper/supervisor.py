"""Output supervisor: a cheap Haiku second pass that checks the draft reply is
grounded in the session's accumulated tool evidence and on-scope."""
from __future__ import annotations

import json

from . import llm, prompts


def _format_evidence(evidence: list[dict]) -> str:
    """Render the turn's tool results / policy snippets for the checker."""
    if not evidence:
        return "(no tools were called this turn)"
    lines = []
    for item in evidence:
        lines.append(f"- {item['tool']}({json.dumps(item['input'])}) -> "
                     f"{json.dumps(item['result'])}")
    return "\n".join(lines)


def check(draft: str, evidence: list[dict]) -> dict:
    """Return ``{"grounded": bool, "on_scope": bool, "issues": str}`` for a draft.

    Fails closed. Malformed checker output counts as ungrounded, so the draft
    goes through the strict retry and, failing that, a handoff to a human. API
    errors propagate, so the orchestrator reports the turn as failed instead of
    shipping a reply nobody checked.
    """
    user = (
        f"DRAFT reply:\n{draft}\n\n"
        f"EVIDENCE available this turn:\n{_format_evidence(evidence)}"
    )
    try:
        verdict = llm.complete_json(
            model=llm.SUPERVISOR_MODEL,
            system=prompts.SUPERVISOR_SYSTEM,
            user=user,
            schema=prompts.SUPERVISOR_SCHEMA,
        )
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        print(f"[supervisor] unparseable verdict, treating draft as ungrounded: {exc}")
        return {"grounded": False, "on_scope": True, "issues": f"checker output unreadable: {exc}"}
    if not isinstance(verdict.get("grounded"), bool) or not isinstance(verdict.get("on_scope"), bool):
        return {"grounded": False, "on_scope": True, "issues": "checker verdict missing fields"}

    print(f"[supervisor] grounded={verdict['grounded']} on_scope={verdict['on_scope']} "
          f"issues={verdict['issues']!r}")
    return verdict
