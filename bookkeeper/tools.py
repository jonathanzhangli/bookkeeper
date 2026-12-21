"""The six mocked backend tools.

Every backend is a JSON fixture or the markdown KB — real LLM reasoning, mocked
data layer. Each tool validates its inputs, returns a plain JSON-serialisable
dict (or list), and prints a one-line log to stdout so the tool call is visible
in the terminal and can be surfaced in the UI side panel.
"""
from __future__ import annotations

import itertools
import json
import re
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

RETURN_WINDOW_DAYS = 30


def _load_json(name: str) -> Any:
    with open(DATA_DIR / name, encoding="utf-8") as f:
        return json.load(f)


_ORDERS: list[dict] = _load_json("orders.json")
_CUSTOMERS: list[dict] = _load_json("customers.json")
_ORDERS_BY_ID: dict[str, dict] = {o["order_id"]: o for o in _ORDERS}

_ticket_seq = itertools.count(1)

# Returns opened in this process: order_id -> RMA. Makes create_return idempotent
# (a second return on the same order is refused) and lets eligibility see it.
_RETURNS: dict[str, str] = {}


def reset_returns() -> None:
    """Forget opened returns (tests and demo resets)."""
    _RETURNS.clear()


def _owned_order(order_id: str, email: str) -> dict | None:
    """The order, only if ``email`` is its owner. Every order lookup and the write go through this."""
    order = _ORDERS_BY_ID.get(order_id)
    if order is None or order["email"].lower() != email:
        return None
    return order


def _log(name: str, args: dict, summary: str) -> None:
    """Print a one-line audit log for a tool call (name + args + result)."""
    arg_str = ", ".join(f"{k}={v!r}" for k, v in args.items())
    print(f"[tool] {name}({arg_str}) -> {summary}")


def _days_since_delivery(order: dict) -> int | None:
    """Return whole days since delivery, or None if not yet delivered."""
    if order.get("status") == "delivered":
        return int(order.get("delivered_days_ago", 0))
    return None


def find_orders(email: str) -> list[dict]:
    """Look up all orders for a customer email.

    Returns a list of order summaries (0, 1, or many). Many drives the
    disambiguation / clarifying-question flow.
    """
    email = (email or "").strip().lower()
    matches = [o for o in _ORDERS if o["email"].lower() == email]
    summaries = [
        {
            "order_id": o["order_id"],
            "status": o["status"],
            "items": o["items"],
            "total": o["total"],
        }
        for o in matches
    ]
    _log("find_orders", {"email": email}, f"{len(summaries)} order(s)")
    return summaries


def get_order(order_id: str, email: str) -> dict:
    """Fetch full detail for one order. The email must match the order owner."""
    order_id = (order_id or "").strip().upper()
    email = (email or "").strip().lower()
    order = _owned_order(order_id, email)
    if order is None:
        _log("get_order", {"order_id": order_id, "email": email}, "not_found")
        return {"error": "not_found"}

    detail = {
        "order_id": order["order_id"],
        "email": order["email"],
        "status": order["status"],
        "items": order["items"],
        "total": order["total"],
        "tracking": order["tracking"],
        "carrier": order["carrier"],
    }
    if order["status"] == "delivered":
        detail["delivered_days_ago"] = order["delivered_days_ago"]
    if order["status"] == "in_transit":
        detail["ordered_days_ago"] = order.get("ordered_days_ago")
        detail["eta_days"] = order.get("eta_days")
    _log("get_order", {"order_id": order_id, "email": email}, order["status"])
    return detail


def check_return_eligibility(order_id: str, email: str) -> dict:
    """Decide return eligibility from delivery age vs the 30-day policy.

    The email must match the order owner, and an order that already has a return
    is not eligible again.
    """
    order_id = (order_id or "").strip().upper()
    email = (email or "").strip().lower()
    order = _owned_order(order_id, email)
    if order is None:
        result = {
            "eligible": False,
            "reason": "Order not found.",
            "days_since_delivery": -1,
            "window_days": RETURN_WINDOW_DAYS,
        }
        _log("check_return_eligibility", {"order_id": order_id, "email": email}, "not_found")
        return result

    days = _days_since_delivery(order)
    if order_id in _RETURNS:
        result = {
            "eligible": False,
            "reason": f"A return is already open for this order ({_RETURNS[order_id]}).",
            "days_since_delivery": days if days is not None else -1,
            "window_days": RETURN_WINDOW_DAYS,
        }
    elif days is None:
        result = {
            "eligible": False,
            "reason": "Order has not been delivered yet, so the return window has not started.",
            "days_since_delivery": -1,
            "window_days": RETURN_WINDOW_DAYS,
        }
    elif days <= RETURN_WINDOW_DAYS:
        result = {
            "eligible": True,
            "reason": f"Delivered {days} days ago, within the {RETURN_WINDOW_DAYS}-day return window.",
            "days_since_delivery": days,
            "window_days": RETURN_WINDOW_DAYS,
        }
    else:
        result = {
            "eligible": False,
            "reason": f"Delivered {days} days ago, past the {RETURN_WINDOW_DAYS}-day return window.",
            "days_since_delivery": days,
            "window_days": RETURN_WINDOW_DAYS,
        }
    _log("check_return_eligibility", {"order_id": order_id, "email": email},
         f"eligible={result['eligible']}")
    return result


def create_return(order_id: str, reason: str, email: str) -> dict:
    """WRITE: open a return/RMA. Gated by the orchestrator behind explicit
    customer confirmation. The email must match the order owner, and each order
    can have only one return."""
    order_id = (order_id or "").strip().upper()
    email = (email or "").strip().lower()
    order = _owned_order(order_id, email)
    if order is None:
        _log("create_return", {"order_id": order_id, "email": email}, "not_found")
        return {"error": "not_found"}
    if order_id in _RETURNS:
        _log("create_return", {"order_id": order_id, "email": email}, "already_returned")
        return {"error": "already_returned", "rma": _RETURNS[order_id]}

    result = {
        "rma": f"RMA-{order_id}",
        "refund_estimate": order["total"],
        "refund_eta_days": 7,
    }
    _RETURNS[order_id] = result["rma"]
    _log("create_return", {"order_id": order_id, "email": email, "reason": reason},
         f"rma={result['rma']}")
    return result


def _parse_policy_sections() -> list[dict]:
    """Split policies.md into {title, body} sections on '## ' headings."""
    text = (DATA_DIR / "policies.md").read_text(encoding="utf-8")
    sections: list[dict] = []
    current: dict | None = None
    for line in text.splitlines():
        m = re.match(r"^##\s+(.*)", line)
        if m:
            if current:
                sections.append(current)
            current = {"title": m.group(1).strip(), "body": ""}
        elif current is not None:
            current["body"] += line + "\n"
    if current:
        sections.append(current)
    return sections


_POLICY_SECTIONS = _parse_policy_sections()

_STOPWORDS = {
    "the", "a", "an", "is", "are", "do", "does", "you", "your", "my", "i",
    "to", "of", "for", "on", "in", "it", "how", "what", "can", "we", "me",
    "and", "or", "with", "long", "much",
}


def search_policies(query: str) -> list[dict]:
    """Keyword/section match over policies.md. Returns matching snippets, or an
    empty list when nothing is relevant (drives the not-in-KB escalation)."""
    query = query or ""
    terms = {t for t in re.findall(r"[a-z]+", query.lower()) if t not in _STOPWORDS}
    scored: list[tuple[int, dict]] = []
    for sec in _POLICY_SECTIONS:
        haystack = (sec["title"] + " " + sec["body"]).lower()
        score = sum(1 for t in terms if t in haystack)
        if score:
            snippet = " ".join(sec["body"].split())
            scored.append((score, {"snippet": snippet, "source": sec["title"]}))
    scored.sort(key=lambda s: s[0], reverse=True)
    results = [s[1] for s in scored[:3]]
    _log("search_policies", {"query": query}, f"{len(results)} snippet(s)")
    return results


def escalate_to_human(reason: str, summary: str) -> dict:
    """Terminal handoff: open a ticket for a human teammate."""
    ticket_id = f"TICKET-{next(_ticket_seq):04d}"
    _log("escalate_to_human", {"reason": reason, "summary": summary}, ticket_id)
    return {"ticket_id": ticket_id}


# --- Tool registry --------------------------------------------------------

#: name -> callable
TOOL_FUNCTIONS = {
    "find_orders": find_orders,
    "get_order": get_order,
    "check_return_eligibility": check_return_eligibility,
    "create_return": create_return,
    "search_policies": search_policies,
    "escalate_to_human": escalate_to_human,
}

#: name -> Anthropic tool schema
TOOL_SCHEMAS: dict[str, dict] = {
    "find_orders": {
        "name": "find_orders",
        "description": "Look up all orders belonging to a customer email address. "
                       "Returns a list of order summaries (may be 0, 1, or many).",
        "input_schema": {
            "type": "object",
            "properties": {
                "email": {"type": "string", "description": "Customer email address"},
            },
            "required": ["email"],
        },
    },
    "get_order": {
        "name": "get_order",
        "description": "Fetch full status, tracking, and ETA detail for a single "
                       "order. The email must match the order owner.",
        "input_schema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order id, e.g. ORD-1001"},
                "email": {"type": "string", "description": "Customer email address"},
            },
            "required": ["order_id", "email"],
        },
    },
    "check_return_eligibility": {
        "name": "check_return_eligibility",
        "description": "Check whether an order is eligible for return, based on the "
                       "delivery date and the 30-day return window. The email must "
                       "match the order owner.",
        "input_schema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order id, e.g. ORD-1001"},
                "email": {"type": "string", "description": "Customer email address"},
            },
            "required": ["order_id", "email"],
        },
    },
    "create_return": {
        "name": "create_return",
        "description": "Open a return and issue an RMA for an order. This is a WRITE "
                       "action: only call it after the customer has explicitly "
                       "confirmed they want to proceed.",
        "input_schema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order id, e.g. ORD-1001"},
                "reason": {"type": "string", "description": "Customer's reason for the return"},
                "email": {"type": "string", "description": "Customer email address"},
            },
            "required": ["order_id", "reason", "email"],
        },
    },
    "search_policies": {
        "name": "search_policies",
        "description": "Search Bookly's store policies (shipping, returns, "
                       "cancellation, payment, account) for passages relevant to a "
                       "query. Returns an empty list if nothing relevant is found.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look up in the policies"},
            },
            "required": ["query"],
        },
    },
    "escalate_to_human": {
        "name": "escalate_to_human",
        "description": "Hand the conversation off to a human teammate and open a "
                       "support ticket. Use when you cannot help within policy or the "
                       "customer needs something you are not able to do.",
        "input_schema": {
            "type": "object",
            "properties": {
                "reason": {"type": "string", "description": "Short reason for escalating"},
                "summary": {"type": "string", "description": "Brief summary of the conversation"},
            },
            "required": ["reason", "summary"],
        },
    },
}


def schemas_for(names: list[str]) -> list[dict]:
    """Return the Anthropic tool schemas for the given tool names, in order."""
    return [TOOL_SCHEMAS[n] for n in names]
