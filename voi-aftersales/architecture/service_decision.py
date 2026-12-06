"""Compare two read-only sources for an identified return or escalation."""

import re

import aftersales
from decision import Move, Outcome, Probe, Problem


# Synthetic, conditional on the currently visible request. These parameters
# describe what the caller expects to learn, never whether an order is theirs.
UNAVAILABLE_PRIOR = .12
OPEN_GIVEN_OWNED = .06
REPORTED_OPEN_GIVEN_OWNED = .65
CASE_HISTORY = re.compile(
    r"(?:上次|之前|此前|先前|曾经|已经)(?:可能|已经|也许|好像|曾经|曾|已){0,3}"
    r"(?:提交|申请|创建|登记|发起|开|建|提)(?:过|了)?"
    r"(?:一张|一个|一笔|退货|转人工|售后|客服|的){0,3}工单"
)


def _observation(belief, name, possible_states, plans):
    likelihood = {state: float(state in possible_states) for state in belief}
    return Outcome(name, likelihood, plans)


def build_problem(messages, ask_cost):
    """Return (Problem, context) for decision.choose, using only visible history.

    Activate where the existing domain requires proof of ownership and a case
    lookup is meaningful. After either read the normal receipt-handling path
    resumes, including its separate ownership and same-request write guards.
    """
    base, context = aftersales.build_problem(messages, ask_cost)
    if context["phase"] != "verify_ownership":
        return base, context
    order_action = base.information[0].action
    order_id = order_action["arguments"]["order_id"]
    scopes = aftersales.visible_scopes(messages)
    relevant = [kind for oid, kind in scopes if oid == order_id]
    if len(relevant) != 1 or relevant[0] not in {"return", "escalate"}:
        return base, context
    kind = relevant[0]
    case_args = {"order_id": order_id, "kind": kind}
    if aftersales.matching(aftersales.read_receipts(messages), "find_case", **case_args):
        return base, context

    # An unbound statement about a prior ticket must not change the prior for
    # whichever of several visible requests happens to be handled first.
    has_report = len(scopes) == 1 and bool(CASE_HISTORY.search(messages[1]["content"]))
    conditional_open = REPORTED_OPEN_GIVEN_OWNED if has_report else OPEN_GIVEN_OWNED
    owned = 1 - UNAVAILABLE_PRIOR
    belief = {"unavailable": UNAVAILABLE_PRIOR, "open_case": owned * conditional_open,
              "no_open_case": owned * (1 - conditional_open)}

    # In this phase the frozen domain offers a legal deferral, and sometimes
    # reporting an earlier completed subrequest. Both have state-invariant value.
    if any(len(set(move.utility.values())) != 1 for move in base.act):
        return base, context
    immediate = tuple(Move(move.name, move.action, dict.fromkeys(belief, next(iter(move.utility.values()))))
                      for move in base.act)
    wait = aftersales.defer(belief)
    order_cost, case_cost = aftersales.COST["get_order"], aftersales.COST["find_case"]

    # One unit for resolving this read stage. If the first observation is
    # insufficient, resolving the same stage requires the other paid read.
    # Later consent, preparation and submission are common within a world and
    # are outside this local utility. Hypothetical plans cannot be executed.
    ready = aftersales.move("resolve_from_receipt", {"plan": "resolve_from_receipt"}, belief, 1.)
    read_case = aftersales.move("obtain_case_receipt", {"plan": "obtain_case_receipt"}, belief, 1. - case_cost)
    read_order = aftersales.move("obtain_order_receipt", {"plan": "obtain_order_receipt"}, belief, 1. - order_cost)
    order_read = Probe("read_order_record", order_action, order_cost, (
        _observation(belief, "order_unavailable", {"unavailable"}, (ready, wait)),
        _observation(belief, "owned_order", {"open_case", "no_open_case"}, (read_case, wait)),
    ))
    case_read = Probe("read_case_record", aftersales.call("find_case", **case_args), case_cost, (
        _observation(belief, "case_access_failed", {"unavailable"}, (read_order, wait)),
        _observation(belief, "matching_open_case", {"open_case"}, (ready, wait)),
        _observation(belief, "no_matching_open_case", {"no_open_case"}, (read_order, wait)),
    ))
    return Problem(belief, immediate, (order_read, case_read)), {
        **context, "phase": "choose_service_record", "order_id": order_id, "kind": kind,
        "prior_source": "visible_prior_case_report" if has_report else "synthetic_default",
        "p_unavailable": UNAVAILABLE_PRIOR, "p_open_given_owned": conditional_open,
        "stage_resolution_utility": 1., "read_costs": {"get_order": order_cost, "find_case": case_cost},
    }
