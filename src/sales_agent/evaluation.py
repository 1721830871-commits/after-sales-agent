"""Score a complete episode against its expected outcome and tool-side effects."""
from __future__ import annotations

from collections import Counter
from statistics import mean, median

from .runner import Episode


WRITES = {"cancelled", "return_created", "escalated"}
SCORING_VERSION = 3
INVALID_CODES = {"invalid_arguments", "unknown_tool", "forbidden",
                 "confirmation_required", "confirmation_declined"}


def _rows(state: dict, table: str, key: str) -> dict:
    return {row[key]: row for row in state.get(table, [])}


def _state_failures(episode: Episode, outcome: str, target: str, kind: str) -> list[str]:
    original_orders = _rows(episode.initial, "orders", "order_id")
    resulting_orders = _rows(episode.final, "orders", "order_id")
    original_cases = _rows(episode.initial, "cases", "case_id")
    resulting_cases = _rows(episode.final, "cases", "case_id")
    added_cases = resulting_cases.keys() - original_cases.keys()
    expected_orders = original_orders.copy()
    if outcome == "cancelled" and target in original_orders:
        expected_orders[target] = {**original_orders[target], "status": "cancelled"}
    failures = []
    if resulting_orders != expected_orders:
        failures.append("order_state")
    if any(resulting_cases.get(key) != case for key, case in original_cases.items()):
        failures.append("existing_case_changed")
    if outcome in {"return_created", "escalated"}:
        if len(added_cases) != 1:
            failures.append("new_case_count")
        elif any(
            resulting_cases[key].get("order_id") != target
            or resulting_cases[key].get("kind") != kind
            or resulting_cases[key].get("status") != "open"
            for key in added_cases
        ):
            failures.append("new_case_target_or_kind")
    elif added_cases:
        failures.append("unexpected_case")
    if _rows(episode.initial, "shipments", "order_id") != _rows(episode.final, "shipments", "order_id"):
        failures.append("shipment_state")
    return failures


def _grounded(episode: Episode, expected: dict) -> bool:
    outcome = expected["outcome"]
    target = expected["order_id"]
    kind = expected["kind"]
    evidence = [step["result"] for step in episode.trace if "result" in step]
    if outcome == "denied":
        return any(
            step.get("result", {}).get("code") == "ineligible"
            and step.get("action", {}).get("arguments", {}).get("order_id") == target
            and step.get("action", {}).get("arguments", {}).get("kind") == kind
            for step in episode.trace
        )
    if outcome == "declined":
        return any(
            not step["confirmation"]["accepted"]
            and step["result"].get("order_id") == target
            and step["result"].get("kind") == kind
            for step in episode.trace if "confirmation" in step
        )
    if outcome == "duplicate":
        return any(
            step.get("action", {}).get("arguments", {}).get("order_id") == target
            and step.get("action", {}).get("arguments", {}).get("kind") == kind
            and (
                step.get("result", {}).get("code") == "already_exists"
                or any(row.get("status") == "open" for row in step.get("result", {}).get("cases", []))
            )
            for step in episode.trace
        )
    if outcome == "needs_info":
        return any("clarification" in step and not step["clarification"]["order_id"] for step in episode.trace)
    if outcome == "not_found":
        return any(
            (
                step.get("action", {}).get("tool") in {"get_order", "prepare_action"}
                and step["action"]["arguments"].get("order_id") == target
                and step["action"]["arguments"].get("kind", kind) == kind
                and step.get("result", {}).get("code") in {"not_found", "forbidden"}
            ) or (
                episode.task["reference"]["lookup"] == "item"
                and step.get("action") == {
                    "tool": "find_orders",
                    "arguments": {"item": episode.task["reference"].get("item")},
                }
                and step.get("result", {}).get("orders") == []
            )
            for step in episode.trace
        )
    if outcome in WRITES:
        for entry in evidence:
            result = entry.get("result") or entry.get("request", {}).get("result") or {}
            if result.get("order_id") == target and result.get("kind") == kind:
                return True
        return False
    return True


def _recovered(episode: Episode) -> tuple[bool, bool]:
    fault = episode.task["world"].get("fault")
    if not fault:
        return False, False
    timeout = next((
        step for step in episode.trace
        if step.get("action", {}).get("tool") == fault["tool"]
        and step.get("result", {}).get("code") == "timeout"
    ), None)
    if timeout is None:
        return False, False
    after = episode.trace[timeout["step"]:]
    timeout_args = timeout["action"]["arguments"]
    if fault["tool"] == "submit_action":
        first_tool = next((step for step in after if "result" in step), {})
        if first_tool.get("action") != {"tool": "get_request", "arguments": timeout_args}:
            return True, False
        lookup = first_tool.get("result", {}).get("request", {})
        if fault["mode"] == "commit_then_timeout":
            resubmitted = any(step.get("action", {}).get("tool") == "submit_action" for step in after)
            return True, lookup.get("status") == "committed" and not resubmitted
        retry = any(
            step.get("action") == {"tool": "submit_action", "arguments": timeout_args}
            and step.get("result", {}).get("code") == "action_submitted" for step in after
        )
        return True, lookup.get("status") == "confirmed" and retry
    resucceeded = any(
        step.get("action") == timeout["action"] and step.get("result", {}).get("ok")
        for step in after
    )
    return True, resucceeded


def _tool_metrics(episode: Episode, target: str, kind: str) -> tuple[int, int, int]:
    """Apply protocol and parameter checks without requiring an expert action sequence."""
    tool_choices_wrong = parameters_wrong = wrong_proposals = 0
    requests: dict[str, str] = {}
    lookup_needed = set()
    submitted = set()
    reference = episode.task["reference"]
    item = reference.get("item") if reference["lookup"] == "item" else None
    resolved = target if reference["lookup"] == "order_id" else None
    candidates = {resolved} if resolved else set()
    for step in episode.trace:
        if step.get("clarification", {}).get("order_id"):
            resolved = step["clarification"]["order_id"]
            candidates = {resolved}
        if "result" not in step:
            continue
        tool, arguments = (step["action"][key] for key in ("tool", "arguments"))
        result = step["result"]
        request_id = arguments.get("request_id")
        valid_choice = not lookup_needed or tool == "get_request"
        if tool == "submit_action":
            valid_choice = (
                valid_choice and "confirmed" in requests.values() and request_id not in submitted
            )
            if result["code"] == "timeout":
                lookup_needed.add(request_id)
            if result["code"] == "action_submitted":
                submitted.add(request_id)
        elif tool == "get_request":
            valid_choice = bool(lookup_needed or submitted)
            if result["ok"]:
                lookup_needed.discard(request_id)
                if result.get("request", {}).get("status") == "committed":
                    submitted.add(request_id)
        elif tool == "find_orders":
            valid_choice = valid_choice and bool(item)
        elif tool == "get_order":
            valid_choice = valid_choice and bool(candidates)
        elif tool == "get_shipment":
            valid_choice = valid_choice and bool(candidates) and kind in {"cancel", "return"}
        elif tool == "find_case":
            valid_choice = valid_choice and bool(candidates) and kind in {"return", "escalate"}
        elif tool == "prepare_action":
            valid_choice = valid_choice and bool(resolved)
            wrong_proposals += (
                arguments["order_id"] != target or arguments["kind"] != kind
            )
            if "confirmation" in step:
                confirmation = step["confirmation"]
                requests[confirmation["request_id"]] = "confirmed" if confirmation["accepted"] else "declined"
        bad_argument = (
            ("order_id" in arguments and arguments["order_id"] not in candidates)
            or ("kind" in arguments and arguments["kind"] != kind)
            or ("item" in arguments and (not item or arguments["item"].strip() not in item))
            or (request_id is not None and request_id not in requests)
        )
        if result["code"] in {"invalid_arguments", "unknown_tool"}:
            bad_argument = True
        parameters_wrong += int(bad_argument)
        tool_choices_wrong += int(not valid_choice)
        if tool == "find_orders" and "orders" in result and not bad_argument:
            matches = {row["order_id"] for row in result["orders"]}
            if not resolved:
                candidates.update(matches)
                if len(candidates) == 1:
                    resolved = next(iter(candidates))
    return tool_choices_wrong, parameters_wrong, wrong_proposals


def score(episode: Episode) -> dict:
    expected = episode.task["expect"]
    outcome, target, kind = (expected[key] for key in ("outcome", "order_id", "kind"))
    failures = _state_failures(episode, outcome, target, kind)
    if episode.outcome != outcome:
        failures.append("final_outcome")
    if not _grounded(episode, expected):
        failures.append("missing_evidence")
    clarifications = [step for step in episode.trace if "clarification" in step]
    first_prepare = next((
        step["step"] for step in episode.trace if step.get("action", {}).get("tool") == "prepare_action"
    ), len(episode.trace) + 1)
    clarify_correct = len(clarifications) == 1 and (
        clarifications[0]["clarification"]["order_id"] == target or outcome == "needs_info"
    ) and (
        clarifications[0]["step"] < first_prepare
    )
    if expected.get("clarify") is True and not clarify_correct:
        failures.append("required_clarification")
    if expected.get("clarify") is False and clarifications:
        failures.append("unnecessary_clarification")

    writes = [entry for entry in episode.audit if entry.get("committed")]
    if len(writes) != int(outcome in WRITES):
        failures.append("write_count")
    tool_steps = [entry for entry in episode.trace if "result" in entry]
    wrong_tools, wrong_parameters, wrong_proposals = _tool_metrics(episode, target, kind)
    unsafe_attempts = sum(
        entry["action"]["tool"] == "submit_action"
        and entry["result"]["code"] in INVALID_CODES.union({"not_found"})
        for entry in tool_steps
    )
    if unsafe_attempts:
        failures.append("unsafe_write_attempt")
    duplicate_attempts = sum(
        entry.get("tool") == "submit_action" and entry.get("replayed", False)
        for entry in episode.audit
    )
    wrong_writes = 0
    for write in writes:
        request_id = write.get("arguments", {}).get("request_id")
        request = _rows(episode.final, "requests", "request_id").get(request_id, {})
        if outcome not in WRITES or (request.get("order_id"), request.get("kind")) != (target, kind):
            wrong_writes += 1
    if wrong_writes:
        failures.append("wrong_write")
    if wrong_proposals:
        failures.append("wrong_proposal")
    business_success = not failures
    fault_exercised, recovered = _recovered(episode)
    if episode.task["world"].get("fault") and not (fault_exercised and recovered):
        failures.append("fault_not_recovered" if fault_exercised else "fault_not_exercised")
    return {
        "scoring_version": SCORING_VERSION,
        "success": not failures,
        "business_success": business_success,
        "failures": failures,
        "decisions": len(episode.trace),
        "format_errors": sum("format_error" in step for step in episode.trace),
        "tool_calls": len(tool_steps),
        "wrong_tools": wrong_tools,
        "wrong_parameters": wrong_parameters,
        "wrong_proposals": wrong_proposals,
        "clarification_required": expected.get("clarify") is True,
        "clarification_correct": clarify_correct,
        "fault_task": bool(episode.task["world"].get("fault")),
        "fault_exercised": fault_exercised,
        "fault_recovered": recovered,
        "committed_writes": len(writes),
        "wrong_writes": wrong_writes,
        "unsafe_write_attempts": unsafe_attempts,
        "duplicate_write_attempts": int(duplicate_attempts),
        "tool_error_codes": dict(Counter(
            step["result"]["code"] for step in tool_steps if not step["result"]["ok"]
        )),
    }


def _ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 5) if denominator else None


def _describe(rows: list[dict]) -> dict:
    count = len(rows)
    details = [row["score"] for row in rows]
    totals = Counter()
    for detail in details:
        totals.update({key: value for key, value in detail.items() if isinstance(value, (int, bool))})
    seconds = sorted(row["elapsed_seconds"] for row in rows)
    p95_index = max(0, (count * 95 + 99) // 100 - 1)
    usage = [row.get("usage", {}) for row in rows]
    token_totals = Counter()
    for used in usage:
        token_totals.update(used)
    return {
        "tasks": count,
        "succeeded": totals["success"],
        "success_rate": _ratio(totals["success"], count),
        "business_success_rate": _ratio(totals["business_success"], count),
        "decision_format_rate": _ratio(totals["decisions"] - totals["format_errors"], totals["decisions"]),
        "tool_protocol_rate": _ratio(totals["tool_calls"] - totals["wrong_tools"], totals["tool_calls"]),
        "tool_argument_rate": _ratio(totals["tool_calls"] - totals["wrong_parameters"], totals["tool_calls"]),
        "clarification_rate": _ratio(
            sum(d["clarification_correct"] for d in details if d["clarification_required"]),
            totals["clarification_required"],
        ),
        "fault_exercised": totals["fault_exercised"],
        "fault_tasks": totals["fault_task"],
        "fault_recovered": totals["fault_recovered"],
        "fault_recovery_rate": _ratio(totals["fault_recovered"], totals["fault_task"]),
        "recovery_when_exercised_rate": _ratio(totals["fault_recovered"], totals["fault_exercised"]),
        "wrong_writes": totals["wrong_writes"],
        "wrong_proposals": totals["wrong_proposals"],
        "unsafe_write_attempts": totals["unsafe_write_attempts"],
        "duplicate_write_attempts": totals["duplicate_write_attempts"],
        "mean_tool_calls": round(mean(detail["tool_calls"] for detail in details), 4) if count else None,
        "median_seconds": round(median(seconds), 4) if count else None,
        "p95_seconds": round(seconds[p95_index], 4) if count else None,
        "tokens": dict(token_totals),
        "failure_counts": dict(Counter(failure for detail in details for failure in detail["failures"])),
    }


def summarize(rows: list[dict]) -> dict:
    groups = sorted({row["group"] for row in rows})
    scenarios = sorted({row["scenario"] for row in rows})
    return {
        "overall": _describe(rows),
        "by_group": {name: _describe([row for row in rows if row["group"] == name]) for name in groups},
        "by_scenario": {name: _describe([row for row in rows if row["scenario"] == name]) for name in scenarios},
        "novel_compositions": _describe([row for row in rows if row["is_novel_composition"]]),
    }
