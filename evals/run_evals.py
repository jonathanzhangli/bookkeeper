"""Eval runner: drive each golden conversation through the orchestrator, collect
intent + tool log + replies, check the assertions, print a PASS/FAIL table, and
exit non-zero on any failure.

Run:  python evals/run_evals.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

# Allow running as `python evals/run_evals.py` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bookkeeper import llm  # noqa: E402
from bookkeeper.memory import STORE  # noqa: E402
from bookkeeper.orchestrator import handle_turn  # noqa: E402

CASES_PATH = Path(__file__).resolve().parent / "cases.yaml"


def _run_case(case: dict) -> tuple[bool, list[str]]:
    """Execute one case's turns and evaluate its assertions.

    Returns ``(passed, failure_reasons)``.
    """
    session_id = f"eval-{case['name']}"
    STORE.reset(session_id)

    tool_names: list[str] = []
    replies: list[str] = []
    intents: list[str] = []
    escalated = False

    for turn in case["turns"]:
        result = handle_turn(session_id, turn)
        intents.append(result["intent"])
        replies.append(result["reply"])
        tool_names.extend(c["name"] for c in result["tool_calls"])
        escalated = escalated or result["status"] == "Escalated"

    # Normalize Unicode dashes (the model often renders "5-7" as "5–7") so
    # substring assertions match on content, not punctuation.
    blob = " ".join(replies).lower().replace("–", "-").replace("—", "-")
    expect = case.get("expect", {})
    fails: list[str] = []

    if "intent" in expect and intents[-1] != expect["intent"]:
        fails.append(f"intent {intents[-1]!r} != {expect['intent']!r}")

    for name in expect.get("tool_calls_include", []):
        if name not in tool_names:
            fails.append(f"missing tool call {name!r}")

    for name in expect.get("tool_calls_exclude", []):
        if name in tool_names:
            fails.append(f"unexpected tool call {name!r}")

    for needle in expect.get("must_contain", []):
        if needle.lower() not in blob:
            fails.append(f"missing text {needle!r}")

    any_opts = expect.get("must_contain_any", [])
    if any_opts and not any(n.lower() in blob for n in any_opts):
        fails.append(f"none of {any_opts} present")

    for needle in expect.get("must_not_contain", []):
        if needle.lower() in blob:
            fails.append(f"forbidden text {needle!r}")

    if "escalated" in expect and escalated != expect["escalated"]:
        fails.append(f"escalated={escalated}, expected {expect['escalated']}")

    return (not fails), fails


def _preflight() -> None:
    """Fail fast on a missing or rejected API key.

    The router deliberately degrades to ``clarify`` on any API error, which is
    right for customers but would make an auth problem look like 7 behavioral
    failures here.
    """
    try:
        llm.client().models.list(limit=1)
    except Exception as exc:  # missing key, 401, network
        print(f"Cannot reach the Anthropic API, not running evals: {exc}")
        sys.exit(2)


def main() -> None:
    _preflight()
    cases = yaml.safe_load(CASES_PATH.read_text(encoding="utf-8"))
    print(f"Running {len(cases)} golden cases\n" + "=" * 60)

    passed = 0
    for case in cases:
        ok, fails = _run_case(case)
        passed += ok
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {case['name']}")
        for reason in fails:
            print(f"        - {reason}")

    print("=" * 60)
    print(f"{passed}/{len(cases)} passed")
    sys.exit(0 if passed == len(cases) else 1)


if __name__ == "__main__":
    main()
