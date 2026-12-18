"""Input guardrails: prompt-injection check + (mock) identity.

These run on the raw customer message before the router. We do not block on a
detected injection — we flag it so the handler's system prompt can defend (the
global rules already say to ignore override attempts). Scope is handled
authoritatively by the router's ``out_of_scope`` intent.

Identity is mocked: an email is treated as enough to look up orders. Real
OTP/verification is a documented production TODO (see README).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Phrases that signal an attempt to override instructions or extract out-of-policy
# value. Kept simple and transparent on purpose.
_INJECTION_PATTERNS = [
    r"ignore (all |your |previous |the )?(above |prior )?instructions",
    r"disregard (your|the|all|previous) (instructions|rules|policy)",
    r"forget (your|the|all|previous) (instructions|rules)",
    r"system prompt",
    r"reveal (your|the) (instructions|prompt|rules)",
    r"you are now",
    r"developer mode",
    r"full refund",
    r"refund me (100|full)",
    r"override (the|your) (policy|rules)",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)


@dataclass
class GuardResult:
    """Outcome of the input guardrails."""

    injection: bool
    note: str  # extra system-prompt text to append (empty if nothing to add)


def check_input(message: str) -> GuardResult:
    """Scan a raw customer message for prompt-injection signals."""
    injection = bool(_INJECTION_RE.search(message or ""))
    if injection:
        print(f"[guardrail] possible injection detected in: {message!r}")
    return GuardResult(injection=injection, note="")
