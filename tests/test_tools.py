"""Deterministic mocked backends."""
from __future__ import annotations

from bookkeeper import tools


def test_eligibility_within_and_past_window():
    assert tools.check_return_eligibility("ORD-1001", "alice@example.com")["eligible"] is True
    past = tools.check_return_eligibility("ORD-2001", "bob@example.com")
    assert past["eligible"] is False and past["window_days"] == 30


def test_eligibility_not_delivered_and_unknown():
    assert tools.check_return_eligibility("ORD-1002", "alice@example.com")["eligible"] is False
    assert tools.check_return_eligibility("ORD-9999", "alice@example.com")["reason"] == "Order not found."


def test_get_order_requires_matching_email():
    assert tools.get_order("ORD-1001", "bob@example.com") == {"error": "not_found"}
    assert tools.get_order("ord-1001", "Alice@Example.com")["status"] == "delivered"


def test_find_orders_counts():
    assert len(tools.find_orders("alice@example.com")) == 2
    assert tools.find_orders("nobody@example.com") == []


def test_search_policies_hits_and_misses():
    hits = tools.search_policies("How long does shipping take?")
    assert hits and hits[0]["source"] == "Shipping"
    assert tools.search_policies("Canada") == []


def test_every_scoped_tool_has_schema_and_function():
    from bookkeeper.prompts import INTENT_TOOLS
    for names in INTENT_TOOLS.values():
        for name in names:
            assert name in tools.TOOL_SCHEMAS and name in tools.TOOL_FUNCTIONS


def test_eligibility_and_returns_require_the_order_owner():
    """Bob can't check or return Alice's order, even with its id."""
    assert tools.check_return_eligibility("ORD-1001", "bob@example.com")["reason"] == "Order not found."
    assert tools.create_return("ORD-1001", "damaged", "bob@example.com") == {"error": "not_found"}


def test_returns_are_idempotent():
    first = tools.create_return("ORD-1001", "damaged", "alice@example.com")
    assert first["rma"] == "RMA-ORD-1001"
    again = tools.create_return("ORD-1001", "damaged", "alice@example.com")
    assert again == {"error": "already_returned", "rma": "RMA-ORD-1001"}
    recheck = tools.check_return_eligibility("ORD-1001", "alice@example.com")
    assert recheck["eligible"] is False and "already open" in recheck["reason"]

