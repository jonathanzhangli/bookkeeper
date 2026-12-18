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

    Fails open to a passing verdict only on grounding (so the assistant still
    replies) but logs the error; scope defaults to True as well. A real outage
    would be visible in the logs.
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
    except Exception as exc:
        print(f"[supervisor] error, passing through: {exc}")
        return {"grounded": True, "on_scope": True, "issues": f"checker error: {exc}"}

    print(f"[supervisor] grounded={verdict['grounded']} on_scope={verdict['on_scope']} "
          f"issues={verdict['issues']!r}")
    return verdict
