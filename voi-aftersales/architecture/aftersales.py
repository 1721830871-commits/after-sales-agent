"""After-sales beliefs and action affordances for the shared VoI decision engine."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import sys

from decision import Move, Outcome, Probe, Problem

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "v11"))
from scope_gate import _checked_renewals, _scope_clauses, validate_proposal
from context_hint import _tool_envelope, derive_hint
from route_gate import _collect, _parse, _valid_history
from sales_agent.runner import RESULT_BY_KIND, call, finish

ASK = {"ask": "order_id"}
NO_ANSWER = "用户回复：我暂时没有其他订单信息。"
COST = {"find_orders": .08, "get_order": .04, "find_case": .04, "get_shipment": .03, "get_request": .03}
FINAL_BY_CODE = {"forbidden": "not_found", "not_found": "not_found",
                 "ineligible": "denied", "already_exists": "duplicate"}


@dataclass(frozen=True)
class Receipt:
    step: int
    action: dict
    data: dict


def read_receipts(messages):
    receipts = []
    for offset in range(2, len(messages), 2):
        action = _parse(messages[offset]["content"])
        if action and (tool := action.get("tool")):
            envelope = _tool_envelope(tool, messages[offset+1]["content"])
            if envelope is not None:
                receipts.append(Receipt(offset, action, envelope[0]))
    return receipts


def matching(receipts, tool, **arguments):
    wanted = call(tool, **arguments)
    return [r for r in receipts if r.action == wanted]


def visible_scopes(messages):
    user = messages[1]["content"]
    stated = _scope_clauses(user)
    if stated and len(stated) > 1 and re.search(r"分别确认|分别处理|分别办理|独立办理|互不影响", user):
        ordered = []
        for clause in re.split(r"[，。；！？,;!?\n]", user):
            scope = _scope_clauses(clause)
            if scope and len(scope) == 1:
                found = next(iter(scope))
                if found in stated and found not in ordered:
                    ordered.append(found)
        if len(ordered) == len(stated):
            return ordered
    if stated and len(stated) == 1:
        return list(stated)
    hint = derive_hint(messages)
    if hint["order_id"] and hint["kind"] in RESULT_BY_KIND:
        return [(hint["order_id"], hint["kind"])]
    # Negative reads can mark the hint as blocked, but initial explicit scope remains observable.
    initial = derive_hint(messages[:2])
    if initial["order_id"] and initial["kind"] in RESULT_BY_KIND:
        return [(initial["order_id"], initial["kind"])]
    return []


def move(name, action, belief, value):
    utility = dict.fromkeys(belief, value) if not isinstance(value, dict) else value
    return Move(name, action, utility)


def defer(belief):
    return move("report_pending", finish("error"), belief, 0.0)


def final(label, phase, seen=()):
    belief = {"observed": 1.0}
    return Problem(belief, (move("report_" + label, finish(label), belief, 1.0),), ()), {
        "phase": phase, "used_receipts": list(seen),
    }


def slot_problem(messages, receipts, ask_cost):
    user = messages[1]["content"]
    titles = re.findall(r"【([^【】\n]{1,32})】", user)
    item = titles[0] if len(titles) == 1 else None
    already_asked = any(_parse(messages[i]["content"]) == ASK for i in range(2, len(messages), 2))
    no_answer = any(messages[i]["content"] == NO_ANSWER and _parse(messages[i-1]["content"]) == ASK
                    for i in range(3, len(messages), 2))
    searched = item is not None and matching(receipts, "find_orders", item=item)
    if item is not None and not searched:
        belief = {"one_match": .65, "several_matches": .27, "no_match": .08}
    elif searched:
        rows = searched[-1].data.get("orders")
        observed = "known_no_match" if rows == [] else "observed_candidates"
        belief = {observed: 1.0}
    else:
        belief = {"order_unspecified": 1.0}
    wait = defer(belief)
    terminal = move("report_missing_number", finish("needs_info"), belief, .18)
    act = (terminal, wait) if no_answer else (wait,)
    continue_plan = move("verify_and_continue", {"plan": "verify_order"}, belief,
                         {s: (.65 if s in {"no_match", "known_no_match"} else 1.0) for s in belief})
    probes = []
    if not already_asked:
        answer = .65
        if "我可以马上提供订单号" in user:
            answer = .92
        elif "我现在不便提供订单号" in user:
            answer = .18
        probes.append(Probe("ask_order_number", ASK, ask_cost, (
            Outcome("user_supplied_number", dict.fromkeys(belief, answer), (continue_plan, wait)),
            Outcome("user_cannot_supply_number", dict.fromkeys(belief, 1-answer), (terminal, wait)),
        )))
    if item is not None and not searched:
        probes.append(Probe("read_matching_orders", call("find_orders", item=item), COST["find_orders"], tuple(
            Outcome(s, {t: float(t == s) for t in belief}, (continue_plan, wait) if s == "one_match" else (wait,))
            for s in belief
        )))
    return Problem(belief, act, tuple(probes)), {
        "phase": "identify_scope", "used_receipts": [r.step for r in (searched or [])],
        "prior_source": "visible title, availability cues and earlier observations",
    }


def fact_probe(action, phase, labels, values, *, evidence=(), cost=None, legal_now=None):
    """Two consequential possibilities and an uninformative tool response."""
    belief = dict.fromkeys(labels, .5)
    wait = defer(belief)
    outcomes = []
    for label, reward in zip(labels, values, strict=True):
        projected = move(label, {"plan": label}, belief,
                         {s: reward if s == label else -1.0 for s in belief})
        outcomes.append(Outcome(label, {s: .96 if s == label else 0.0 for s in belief}, (projected, wait)))
    outcomes.append(Outcome("no_reliable_evidence", dict.fromkeys(belief, .04), (wait,)))
    probe = Probe(phase, action, COST.get(action.get("tool"), .04) if cost is None else cost, tuple(outcomes))
    act = (wait,) if legal_now is None else (move("close_completed_subset", legal_now, belief, .15), wait)
    return Problem(belief, act, (probe,)), {"phase": phase, "used_receipts": list(evidence)}


def build_problem(messages, ask_cost):
    if not _valid_history(messages):
        return final("error", "invalid_history")
    receipts = read_receipts(messages)
    ledger = _collect(_checked_renewals(messages))
    scopes = visible_scopes(messages)
    if not scopes:
        return slot_problem(messages, receipts, ask_cost)

    closed, pending = [], []
    for order_id, kind in scopes:
        scope = order_id, kind
        rid = ledger.current.get(scope)
        request = ledger.requests.get(rid)
        reads = matching(receipts, "get_order", order_id=order_id)
        preparations = matching(receipts, "prepare_action", order_id=order_id, kind=kind)
        cases = matching(receipts, "find_case", order_id=order_id, kind=kind) if kind != "cancel" else []
        rejected = [(FINAL_BY_CODE[r.data["code"]], r.step) for r in (*reads, *preparations)
                    if r.data.get("code") in FINAL_BY_CODE]
        duplicate = [r.step for r in cases if any(row.get("status") == "open"
                     and (row.get("order_id"), row.get("kind")) == scope
                     for row in r.data.get("cases", []))]
        if request and scope not in ledger.reopened and request.status in {"committed", "declined", "conflict"}:
            label = RESULT_BY_KIND[kind] if request.status == "committed" else (
                "declined" if request.status == "declined" else "error")
            proof = [r.step for r in receipts if r.action.get("arguments", {}).get("request_id") == rid]
            closed.append((label, proof or [r.step for r in preparations]))
        elif rejected:
            label, step = rejected[-1]
            closed.append((label, [step]))
        elif duplicate:
            closed.append(("duplicate", duplicate))
        else:
            pending.append((scope, rid, request, reads, cases, preparations))

    complete = next(((label, proof) for label, proof in closed if label in RESULT_BY_KIND.values()), None)
    if not pending:
        label, proof = complete or closed[0]
        return final(label, "all_visible_scopes_settled", proof)
    # Any unknown submitted result is resolved before opening a new scope.
    focus = next((entry for entry in pending if entry[2] and entry[2].status == "unknown"), pending[0])
    (order_id, kind), rid, request, reads, cases, preparations = focus
    proof_steps = [r.step for r in (*reads, *cases, *preparations)]
    partial = finish(complete[0]) if complete else None

    if request and (order_id, kind) not in ledger.reopened:
        if request.status == "confirmed" and request.consented:
            submit = call("submit_action", request_id=rid)
            if validate_proposal(messages, submit)["pass"]:
                belief = {"trusted_same_request_confirmation": 1.0}
                return Problem(belief, (move("submit_authorized_request", submit, belief, 1), defer(belief)), ()), {
                    "phase": "authorized_commit", "request_id": rid, "used_receipts": proof_steps,
                }
        previous_reads = matching(receipts, "get_request", request_id=rid)
        if len(previous_reads) >= 2:
            return final("error", "read_limit_reached", [r.step for r in previous_reads])
        return fact_probe(call("get_request", request_id=rid), "read_same_request",
                          ("still_confirmed", "already_committed"), (1.0, 1.0), evidence=proof_steps)

    if order_id not in ledger.owned:
        return fact_probe(call("get_order", order_id=order_id), "verify_ownership",
                          ("can_continue", "authoritatively_unavailable"), (1.0, .55),
                          legal_now=partial, evidence=proof_steps)
    shipments = matching(receipts, "get_shipment", order_id=order_id) if kind == "cancel" else []
    if kind == "cancel" and not any(r.data.get("ok") for r in shipments):
        action = call("get_shipment", order_id=order_id)
    elif kind != "cancel" and not any(r.data.get("code") == "cases_found" and r.data.get("ok") for r in cases):
        action = call("find_case", order_id=order_id, kind=kind)
    else:
        action = call("prepare_action", order_id=order_id, kind=kind)
        if not validate_proposal(messages, action)["pass"]:
            return final("error", "prepare_not_authorized", proof_steps)
        return fact_probe(action, "obtain_request_consent",
                          ("user_confirms", "user_declines_or_ineligible"), (1.0, .85),
                          legal_now=partial, evidence=proof_steps + [r.step for r in shipments])
    return fact_probe(action, "check_prerequisite", ("can_continue", "blocked"),
                      (1.0, .55), legal_now=partial, evidence=proof_steps)
