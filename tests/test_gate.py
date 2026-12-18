"""The confirm-gate on create_return, and its enforcement in the tool loop."""
from __future__ import annotations

from bookkeeper import handlers, llm, tools
from bookkeeper.orchestrator import update_return_gate

from conftest import text_block, tool_use_block


def test_gate_blocks_without_proposal(state):
    gate = handlers.create_return_gate(state)
    result = gate({"order_id": "ORD-1001", "reason": "damaged"})
    assert result["error"] == "confirmation_required"


def test_gate_blocks_different_order(state):
    state.proposed_return = {"order_id": "ORD-1001", "reason": "damaged"}
    gate = handlers.create_return_gate(state)
    assert gate({"order_id": "ORD-2001", "reason": "x"})["error"] == "order_mismatch"


def test_gate_allows_proposed_order(state):
    state.proposed_return = {"order_id": "ORD-1001", "reason": "damaged"}
    gate = handlers.create_return_gate(state)
    assert gate({"order_id": "ord-1001 ", "reason": "damaged"}) is None


def test_eligible_check_opens_proposal_and_write_clears_it(state):
    update_return_gate(state, [{
        "tool": "check_return_eligibility",
        "input": {"order_id": "ORD-1001"},
        "result": {"eligible": True},
    }])
    assert state.proposed_return["order_id"] == "ORD-1001"

    update_return_gate(state, [{
        "tool": "create_return",
        "input": {"order_id": "ORD-1001"},
        "result": {"rma": "RMA-ORD-1001"},
    }])
    assert state.proposed_return is None


def test_ineligible_check_does_not_open_proposal(state):
    update_return_gate(state, [{
        "tool": "check_return_eligibility",
        "input": {"order_id": "ORD-2001"},
        "result": {"eligible": False},
    }])
    assert state.proposed_return is None


def test_tool_loop_substitutes_gate_result(fake_client, state, monkeypatch):
    """Same-turn write attempt: the gate answers and the real write never runs."""
    executed = []
    monkeypatch.setitem(tools.TOOL_FUNCTIONS, "create_return",
                        lambda **kw: executed.append(kw) or {"rma": "RMA-X"})
    client = fake_client(
        ("tool_use", [tool_use_block("create_return", {"order_id": "ORD-1001", "reason": "x"})]),
        ("end_turn", [text_block("Please confirm first.")]),
    )
    state.messages.append({"role": "user", "content": "refund ORD-1001 now"})
    text, calls, evidence = handlers.run("return_refund", state, injection=False)

    assert executed == []
    assert calls[0]["result"]["error"] == "confirmation_required"
    assert text == "Please confirm first."
    # Only the return intent's tools were offered to the model.
    offered = {t["name"] for t in client.calls[0]["tools"]}
    assert offered == {"find_orders", "get_order", "check_return_eligibility",
                       "create_return", "escalate_to_human"}


def test_tool_loop_refuses_out_of_scope_tool(fake_client, state):
    """FAQ handler cannot execute create_return even if the model asks for it."""
    fake_client(
        ("tool_use", [tool_use_block("create_return", {"order_id": "ORD-1001", "reason": "x"})]),
        ("end_turn", [text_block("I can't do that here.")]),
    )
    state.messages.append({"role": "user", "content": "what's the return policy?"})
    _, calls, _ = handlers.run("faq", state, injection=False)
    assert calls[0]["result"] == {"error": "unknown tool: create_return"}


def test_tool_loop_iteration_cap(fake_client, state):
    responses = [("tool_use", [tool_use_block("search_policies", {"query": "x"}, f"tu_{i}")])
                 for i in range(llm.MAX_TOOL_ITERS)]
    fake_client(*responses)
    state.messages.append({"role": "user", "content": "loop forever"})
    text, calls, _ = handlers.run("faq", state, injection=False)
    assert len(calls) == llm.MAX_TOOL_ITERS
    assert "connect you" in text
