"""Command-line interface for Bookkeeper.

Drives the full orchestrator (guardrails -> router -> handler -> supervisor)
from the terminal. Tool calls and the supervisor verdict are logged to stdout as
they happen.

Run interactively:
    python cli.py

Run a scripted conversation (one turn per argument), e.g. for a smoke test:
    python cli.py "I want to return my last order" "bob@example.com" "ORD-2001"
"""
from __future__ import annotations

import argparse

from bookkeeper.orchestrator import handle_turn

SESSION_ID = "cli-session"


def _show(result: dict) -> None:
    panel = (
        f"  intent={result['intent']} conf={result['confidence']:.2f} "
        f"status={result['status']} "
        f"supervisor={result['supervisor']}"
    )
    if result["tool_calls"]:
        calls = ", ".join(f"{c['name']}{tuple(c['input'].values())}" for c in result["tool_calls"])
        panel += f"\n  tools: {calls}"
    print(panel)
    print(f"\nBookkeeper: {result['reply']}\n")


def _scripted(turns: list[str]) -> None:
    for turn in turns:
        print(f"You: {turn}")
        _show(handle_turn(SESSION_ID, turn))


def _interactive() -> None:
    print("Bookkeeper, support for the Bookly bookstore (type 'quit' to exit)\n")
    while True:
        try:
            msg = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if msg.lower() in {"quit", "exit"}:
            break
        if msg:
            _show(handle_turn(SESSION_ID, msg))


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="cli.py",
        description="Talk to Bookkeeper from the terminal. With no arguments, starts "
                    "an interactive session; otherwise each argument is sent as one "
                    "customer turn, in order.",
    )
    parser.add_argument("turns", nargs="*", metavar="MESSAGE",
                        help="scripted customer turns, e.g. \"Where is my order?\" alice@example.com")
    args = parser.parse_args()
    if args.turns:
        _scripted(args.turns)
    else:
        _interactive()


if __name__ == "__main__":
    main()
