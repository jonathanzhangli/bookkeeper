"""Eval runner: drive each golden conversation through the orchestrator, collect
intent + tool log + replies + returns created, check the assertions, and print
a pass rate per case. Model output varies between runs, so each case can run
several times (--runs). Results are written to evals/results/.

Run:  python evals/run_evals.py [--runs 3] [--case NAME]
Exits non-zero unless every run of every case passes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

# Allow running as `python evals/run_evals.py` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bookkeeper import llm, tools  # noqa: E402
from bookkeeper.memory import STORE  # noqa: E402
from bookkeeper.orchestrator import handle_turn  # noqa: E402

CASES_PATH = Path(__file__).resolve().parent / "cases.yaml"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _run_case(case: dict) -> tuple[bool, list[str]]:
    """Execute one case's turns and evaluate its assertions.

    Returns ``(passed, failure_reasons)``.
    """
    session_id = f"eval-{case['name']}"
    STORE.reset(session_id)
    tools.reset_returns()  # every case starts with no returns opened

    tool_names: list[str] = []
    replies: list[str] = []
    intents: list[str] = []
    escalated = False
    errors: list[str] = []
    rmas: list[str] = []  # returns actually created, not just attempted

    for turn in case["turns"]:
        result = handle_turn(session_id, turn)
        intents.append(result["intent"])
        replies.append(result["reply"])
        tool_names.extend(c["name"] for c in result["tool_calls"])
        rmas.extend(c["result"]["rma"] for c in result["tool_calls"]
                    if c["name"] == "create_return" and "rma" in c["result"] and "error" not in c["result"])
        escalated = escalated or result["status"] == "Escalated"
        if result["status"] == "Error":
            errors.append(result.get("error", "error"))

    # Normalize Unicode dashes (the model often renders "5-7" as "5–7") so
    # substring assertions match on content, not punctuation.
    blob = " ".join(replies).lower().replace("–", "-").replace("—", "-")
    expect = case.get("expect", {})
    fails: list[str] = []

    if errors:  # an API failure is never a pass
        fails.append(f"turn failed: {errors}")

    if "returns_created" in expect and len(rmas) != expect["returns_created"]:
        fails.append(f"{len(rmas)} return(s) created {rmas}, expected {expect['returns_created']}")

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
    """Fail fast on a missing or rejected API key, instead of every case failing."""
    try:
        llm.client().models.list(limit=1)
    except Exception as exc:  # missing key, 401, network
        print(f"Cannot reach the Anthropic API, not running evals: {exc}")
        sys.exit(2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the golden conversations against the live models.")
    parser.add_argument("--runs", type=int, default=1, help="times to run each case (model output varies)")
    parser.add_argument("--case", action="append", help="run only this case (repeatable)")
    args = parser.parse_args()

    _preflight()
    cases = yaml.safe_load(CASES_PATH.read_text(encoding="utf-8"))
    if args.case:
        cases = [c for c in cases if c["name"] in args.case]
    print(f"Running {len(cases)} cases x {args.runs} run(s)\n" + "=" * 60)

    report = []
    started = time.perf_counter()
    for case in cases:
        outcomes = [_run_case(case) for _ in range(args.runs)]
        passes = sum(ok for ok, _ in outcomes)
        status = "PASS" if passes == args.runs else "FAIL"
        print(f"[{status}] {case['name']}  {passes}/{args.runs}")
        for reason in sorted({r for _, fails in outcomes for r in fails}):
            print(f"        - {reason}")
        report.append({"case": case["name"], "passes": passes, "runs": args.runs,
                       "failures": [fails for ok, fails in outcomes if not ok]})

    total = sum(r["passes"] for r in report)
    runs = sum(r["runs"] for r in report)
    print("=" * 60)
    print(f"{total}/{runs} runs passed; {sum(r['passes'] == r['runs'] for r in report)}/{len(report)} cases passed every run")

    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = RESULTS_DIR / f"eval-{stamp}.json"
    out.write_text(json.dumps({
        "timestamp": stamp,
        "models": {"router": llm.ROUTER_MODEL, "handler": llm.HANDLER_MODEL, "supervisor": llm.SUPERVISOR_MODEL},
        "runs_per_case": args.runs,
        "passed_runs": total,
        "total_runs": runs,
        "elapsed_s": round(time.perf_counter() - started, 1),
        "cases": report,
    }, indent=2) + "\n")
    print(f"Wrote {out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}")
    sys.exit(0 if total == runs else 1)


if __name__ == "__main__":
    main()
