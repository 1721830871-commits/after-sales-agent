"""Project a model-only, single-scope view of a verified multi-request conversation."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "v11"))

from scope_gate import _checked_renewals, _INDEPENDENCE, _scope_clauses
from context_hint import _tool_envelope
from route_gate import _collect, _parse, _valid_history


_CLAUSE_SPANS = re.compile(r"[^，。；！？,;!?\n]+")


def _unchanged(messages, reason):
    return messages, {
        "applied": False, "reason": reason, "focus": None,
        "kept_message_indices": list(range(len(messages))) if isinstance(messages, list) else [],
        "removed_message_indices": [],
    }


def _ordered_clauses(text, scopes):
    found = []
    for match in _CLAUSE_SPANS.finditer(text):
        clause = match.group().strip()
        parsed = _scope_clauses(clause)
        if parsed is None or len(parsed) != 1:
            continue
        scope = next(iter(parsed))
        if scope in scopes and scope not in [item["scope"] for item in found]:
            found.append({"scope": scope, "clause": clause, "source_span": [match.start(), match.end()]})
    return found


def _scope_state(scope, evidence):
    request_id = evidence.current.get(scope)
    request = evidence.requests.get(request_id)
    if scope[0] in evidence.unavailable or scope in evidence.scope_rejected:
        return request_id, "unavailable"
    if scope in evidence.reopened:
        return request_id, "renewed_unprepared"
    return request_id, request.status if request is not None else "unprepared"


def select_focus(ordered, evidence):
    """Select from user-visible scopes and evidence already observed at this turn."""
    ledger = []
    for item in ordered:
        request_id, status = _scope_state(item["scope"], evidence)
        ledger.append({**item, "request_id": request_id, "status": status})
    closed = {"declined", "committed", "conflict", "unavailable"}
    pending = [item for item in ledger if item["status"] not in closed]
    unknown = [item for item in pending if item["status"] == "unknown"]
    if unknown:
        return unknown[0], "unresolved_request_result", ledger
    if pending:
        return pending[0], "first_unsettled_explicit_scope", ledger
    committed = [item for item in ledger if item["status"] == "committed"]
    selected = committed[0] if committed else ledger[0]
    return selected, "settled_scope_for_final_response", ledger


def _relevant(action, observation, focus, evidence):
    if action == {"ask": "order_id"}:
        # A reply naming a different order belongs to a different scope.
        orders = re.findall(r"\bO\d+\b", observation)
        return not orders or focus[0] in orders
    tool = action.get("tool")
    arguments = action.get("arguments", {})
    if tool in {"get_order", "get_shipment"}:
        return arguments.get("order_id", "").strip() == focus[0]
    if tool in {"prepare_action", "find_case"}:
        return (arguments.get("order_id", "").strip(), arguments.get("kind", "").strip()) == focus
    if tool in {"submit_action", "get_request"}:
        request = evidence.requests.get(arguments.get("request_id", "").strip())
        return request is not None and request.scope == focus
    if tool == "find_orders":
        envelope = _tool_envelope(tool, observation)
        if envelope is None:
            return False
        response = envelope[0]
        orders = response.get("orders")
        return (response.get("ok") is True and response.get("code") == "orders_found"
                and isinstance(orders, list)
                and any(isinstance(row, dict) and row.get("order_id") == focus[0]
                        for row in orders))
    return False


def scoped_input(messages):
    """Return a focused prompt and provenance without changing execution history.

    Inputs contain only the actual host-paired transcript. This function never
    receives task labels, hidden database state or the user's future decisions.
    """
    if not _valid_history(messages):
        return _unchanged(messages, "unverifiable_history")
    original_user = messages[1]["content"]
    scopes = _scope_clauses(original_user)
    if not scopes or len(scopes) < 2 or not _INDEPENDENCE.search(original_user):
        return _unchanged(messages, "no_explicit_independent_scopes")
    ordered = _ordered_clauses(original_user, scopes)
    if len(ordered) != len(scopes):
        return _unchanged(messages, "scope_clause_not_uniquely_recoverable")

    evidence = _collect(_checked_renewals(messages))
    if evidence.query_only:
        return _unchanged(messages, "read_only_intent")
    selected, reason, ledger = select_focus(ordered, evidence)
    focus = selected["scope"]

    kept = [0, 1]
    for offset in range(2, len(messages), 2):
        action = _parse(messages[offset]["content"])
        observation = messages[offset + 1]["content"]
        prior = _collect(_checked_renewals(messages[:offset]))
        focus_at_turn, _, _ = select_focus(ordered, prior)
        # Keep mistakes and their feedback while the scope was active, even if
        # a wrong read returned no matching rows or the action did not parse.
        relevant = focus_at_turn["scope"] == focus
        if action is not None:
            relevant = relevant or _relevant(action, observation, focus, evidence)
        if relevant:
            kept.extend((offset, offset + 1))

    projected = [deepcopy(messages[index]) for index in kept]
    projected[1]["content"] = selected["clause"] + "。"
    metadata = {
        "applied": True, "reason": reason,
        "focus": {"order_id": focus[0], "kind": focus[1], "request_id": selected["request_id"],
                  "status": selected["status"]},
        "source_user_clause": selected["clause"], "source_user_span": selected["source_span"],
        "ledger": [{"order_id": item["scope"][0], "kind": item["scope"][1],
                    "request_id": item["request_id"], "status": item["status"]} for item in ledger],
        "kept_message_indices": kept,
        "removed_message_indices": [index for index in range(len(messages)) if index not in kept],
    }
    return projected, metadata
