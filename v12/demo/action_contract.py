"""Admissible next-action choices derived only from the native host transcript."""
from __future__ import annotations

from pathlib import Path
import sys

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "v11"))

from scope_gate import _checked_renewals, _scope_clauses, validate_proposal
from context_hint import _tool_envelope, derive_hint
from route_gate import _collect, _parse, _valid_history
from sales_agent.runner import RESULT_BY_KIND, call, encode, finish, parse_action
from scope_context import scoped_input


def _events(messages):
    events = []
    for offset in range(2, len(messages), 2):
        action = _parse(messages[offset]["content"])
        if not action or "tool" not in action:
            continue
        envelope = _tool_envelope(action["tool"], messages[offset + 1]["content"])
        if envelope is not None:
            events.append({"action": action, "response": envelope[0],
                           "message_indices": [offset, offset + 1]})
    return events


def _latest(events, tool, **arguments):
    for event in reversed(events):
        action = event["action"]
        actual = {key: value.strip() for key, value in action["arguments"].items()}
        if action["tool"] == tool and actual == arguments:
            return event
    return None


def _scope(messages):
    _, projection = scoped_input(messages)
    if projection["applied"]:
        chosen = projection["focus"]
        return (chosen["order_id"], chosen["kind"]), "explicit_independent_scope"
    stated = _scope_clauses(messages[1]["content"])
    if stated is not None and len(stated) == 1:
        return next(iter(stated)), "single_explicit_scope"
    for prefix, source in ((messages, "current_canonical_hint"), (messages[:2], "initial_canonical_hint")):
        hint = derive_hint(prefix)
        if hint["order_id"] and hint["kind"] in RESULT_BY_KIND:
            return (hint["order_id"], hint["kind"]), source
    return None, "no_unique_visible_scope"


def _choices(messages, candidates, phase, scope=None, evidence=None, request_id=None, source=None):
    actions = []
    for candidate in [*candidates, finish("error")]:
        action = parse_action(encode(candidate))
        if action.get("tool") in {"prepare_action", "submit_action"}:
            if not validate_proposal(messages, action)["pass"]:
                continue
        if action not in actions:
            actions.append(action)
    # The model can always decline to proceed. An unresolved contract has a
    # separate real clarification option rather than supplying a guessed ID.
    if len(actions) == 1:
        actions.insert(0, {"ask": "order_id"})
    return actions, {
        "phase": phase, "scope": {"order_id": scope[0], "kind": scope[1]} if scope else None,
        "focus": {"order_id": scope[0], "kind": scope[1], "request_id": request_id} if scope else None,
        "request_id": request_id, "scope_source": source,
        "proof_message_indices": sorted({index for event in (evidence or []) if event
                                         for index in event["message_indices"]}),
        "sources": [event for event in (evidence or []) if event],
        "choices": actions,
    }


def action_choices(messages):
    """Constrain proposed actions, while leaving decoding and execution to the caller."""
    if not _valid_history(messages):
        return _choices(messages, [{"ask": "order_id"}], "unverifiable_history")
    scope, source = _scope(messages)
    if scope is None:
        empty = any(_parse(messages[offset]["content"]) == {"ask": "order_id"}
                    and messages[offset + 1]["content"] == "用户回复：我暂时没有其他订单信息。"
                    for offset in range(2, len(messages), 2))
        options = [finish("needs_info")] if empty else [{"ask": "order_id"}]
        return _choices(messages, options, "empty_clarification" if empty else "clarify_scope", source=source)

    order_id, kind = scope
    canonical = _collect(_checked_renewals(messages))
    events = _events(messages)
    current = canonical.current.get(scope)
    request = canonical.requests.get(current)
    read_request = _latest(events, "get_request", request_id=current) if current else None
    prepared = _latest(events, "prepare_action", order_id=order_id, kind=kind)
    submitted = _latest(events, "submit_action", request_id=current) if current else None
    order = _latest(events, "get_order", order_id=order_id)
    shipment = _latest(events, "get_shipment", order_id=order_id)
    cases = _latest(events, "find_case", order_id=order_id, kind=kind) if kind != "cancel" else None
    proofs = [prepared, submitted, read_request]

    def decide(options, phase, extra=()):
        return _choices(messages, options, phase, scope, [*proofs, *extra], current, source)

    if request is not None and scope not in canonical.reopened:
        if request.status == "unknown":
            return decide([call("get_request", request_id=current)], "read_same_request")
        if request.status == "committed":
            return decide([finish(RESULT_BY_KIND[kind]), call("get_request", request_id=current)], "completed_request")
        if request.status == "declined":
            return decide([finish("declined")], "declined_request")
        if request.status == "confirmed" and request.consented:
            return decide([call("submit_action", request_id=current), call("get_request", request_id=current)],
                          "confirmed_request")
        return decide([call("get_request", request_id=current)], "request_needs_verification")

    for event in (order, prepared, cases):
        if not event:
            continue
        code = event["response"].get("code")
        if code in {"not_found", "forbidden"}:
            return decide([finish("not_found")], "authoritative_unavailable", [event])
        if code == "ineligible":
            return decide([finish("denied")], "authoritative_ineligible", [event])
        if code == "already_exists":
            return decide([finish("duplicate")], "authoritative_duplicate", [event])

    if order_id not in canonical.owned:
        return decide([call("get_order", order_id=order_id)], "lookup_order", [order])
    if kind == "cancel":
        if not shipment or not shipment["response"].get("ok"):
            return decide([call("get_shipment", order_id=order_id)], "check_shipment", [order, shipment])
        return decide([call("prepare_action", order_id=order_id, kind=kind)],
                      "prepare_cancel", [order, shipment])

    if not cases or not cases["response"].get("ok") or cases["response"].get("code") != "cases_found":
        return decide([call("find_case", order_id=order_id, kind=kind)], "check_existing_case", [order, cases])
    existing = cases["response"].get("cases")
    if not isinstance(existing, list):
        return decide([call("find_case", order_id=order_id, kind=kind)], "verify_case_response", [cases])
    open_case = any(isinstance(row, dict) and row.get("order_id") == order_id and row.get("kind") == kind
                    and row.get("status") == "open" for row in existing)
    if open_case:
        return decide([finish("duplicate")], "existing_case", [cases])
    # prepare_action remains the authoritative business-eligibility check and
    # requests user confirmation through the unchanged adapter only if valid.
    return decide([call("prepare_action", order_id=order_id, kind=kind)], "prepare_case", [order, cases])
