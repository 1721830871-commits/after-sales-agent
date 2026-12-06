"""Present request-scoped outcomes from visible, authenticated executor evidence."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from sales_agent.runner import FINAL_TEXT, RESULT_BY_KIND


_KINDS = frozenset(RESULT_BY_KIND)
_QUERIES = {"not_found", "needs_info", "duplicate"}
_PENDING_TEXT = "暂时无法确认该请求的处理结果，请勿重复提交。"
_KIND_TEXT = {"cancel": "取消订单", "return": "退货", "escalate": "转人工"}
_COMMITTED_STATUS = {"cancel": "cancelled", "return": "open", "escalate": "open"}


def _scope(value: Mapping) -> tuple[str, str] | None:
    order, kind = value.get("order_id"), value.get("kind")
    if isinstance(order, str) and order and isinstance(kind, str) and kind in _KINDS:
        return order, kind
    return None


def _bound(events: list[dict], request_id: str) -> list[dict]:
    return [event for event in events if event.get("request_id") == request_id]


def _last(events: Iterable[dict], name: str) -> dict | None:
    return next((event for event in reversed(list(events)) if event["type"] == name), None)


def _view(scope: tuple[str, str], request_id: str | None, status: str, outcome: str,
          evidence: str, event: dict | None = None) -> dict:
    return {
        "order_id": scope[0], "kind": scope[1], "request_id": request_id,
        "status": status, "display_outcome": outcome, "evidence": evidence,
        "evidence_seq": event["seq"] if event else None,
    }


def _pending(scope: tuple[str, str], request_id: str | None, reason: str, event: dict | None = None) -> dict:
    return _view(scope, request_id, "pending", "pending", reason, event)


def _observation_seq(event: dict) -> int | None:
    observed = event.get("observed_seq", event["seq"])
    if (event.get("authoritative", True) is not True or type(observed) is not int
            or observed < 0 or observed > event["seq"]):
        return None
    if "idempotency_key" in event and event["idempotency_key"] != event.get("request_id"):
        return None
    return observed


def _proof_status(event: dict, attempts: list[int], latest: int | None) -> str | None:
    observed = _observation_seq(event)
    if observed is None:
        return None
    if event["type"] == "receipt":
        if (not attempts or type(event.get("attempt_seq")) is not int or event["attempt_seq"] != latest
                or latest not in attempts
                or observed <= latest):
            return None
    elif event["type"] == "readback":
        # Legacy v1 reads are synchronous, so their observation and arrival
        # share an order. An asynchronous fixture can state an older read epoch.
        if latest is not None and observed <= latest:
            return None
    else:
        return None
    status = event.get("status")
    return status if isinstance(status, str) else None


def _older_attempt_unresolved(events: list[dict], attempts: list[int]) -> bool:
    for prior, following in zip(attempts, attempts[1:]):
        later = [event for event in events if prior < event["seq"] < following]
        if not any(
            _proof_status(event, attempts, prior) in {"committed", "not_committed", "confirmed", "declined"}
            for event in later
        ):
            return True
    return False


def _request_view(scope: tuple[str, str], request: str, events: list[dict], conflict: bool) -> dict:
    confirmation = next((event for event in reversed(events) if event["type"] == "confirmation"
                         and event.get("accepted") is False and _observation_seq(event) is not None), None)
    explicit_decline = confirmation is not None
    attempts = [event["seq"] for event in events
                if event["type"] == "submit_attempt" and _observation_seq(event) is not None]
    latest = attempts[-1] if attempts else None
    statuses = sorted(((event, status) for event in events
                       if (status := _proof_status(event, attempts, latest)) is not None),
                      key=lambda item: _observation_seq(item[0]))
    positive = [event for event, status in statuses if status == "committed"]
    negative = [event for event, status in statuses if status == "not_committed"]

    inconsistent = bool(positive and (
        negative or explicit_decline or any(
            _observation_seq(event) > _observation_seq(positive[0])
            and status in {"confirmed", "pending", "declined", "not_found"}
            for event, status in statuses
        )
    ))
    if conflict or inconsistent:
        return _pending(scope, request, "conflicting_evidence")
    if positive:
        proof = positive[-1]
        label = "submit_receipt" if proof["type"] == "receipt" else "request_readback"
        return _view(scope, request, "confirmed", RESULT_BY_KIND[scope[1]], label, proof)
    if explicit_decline:
        return _view(scope, request, "declined", "declined", "explicit_refusal", confirmation)
    if negative:
        proof = negative[-1]
        # An explicit result about the entire request can settle older uncertainty.
        # A rejection of only the latest attempt does not settle an earlier timeout.
        old_commit_exists = any(_proof_status(event, attempts, prior) == "committed"
                                and (_observation_seq(event) <= latest or event["type"] == "receipt")
                                for prior in attempts[:-1] for event in events)
        if old_commit_exists:
            return _pending(scope, request, "conflicting_evidence")
        if proof["type"] == "readback" or not _older_attempt_unresolved(events, attempts):
            reason = "no_write_readback" if proof["type"] == "readback" else "no_write_receipt"
            outcome = proof.get("outcome", "not_completed")
            if outcome not in {"denied", "not_completed"}:
                outcome = "not_completed"
            return _view(scope, request, "not_completed", outcome, reason, proof)
    return _pending(scope, request, "missing_current_execution_evidence")


def _scope_view(scope: tuple[str, str], requested_id: str | None, events: list[dict]) -> dict:
    scoped = [event for event in events if _scope(event) == scope]
    prepared: dict[str, dict] = {}
    refused: set[str] = set()
    active: str | None = None
    reopen: dict | None = None
    for event in scoped:
        event_type = event["type"]
        request = event.get("request_id")
        if _observation_seq(event) is None:
            continue
        if event_type in {"prepared", "confirmation", "explicit_new_request"} and (
            not isinstance(request, str) or not request
        ):
            continue
        if event_type == "prepared" and isinstance(request, str) and request:
            if request in prepared or active in refused or (active is not None and active != request):
                continue
            prepared[request] = event
            active, reopen = request, None
        elif event_type == "confirmation" and event.get("accepted") is False and request in prepared:
            refused.add(request)
        elif event_type == "explicit_new_request" and request is not None and request == active and request in refused:
            active, reopen = None, event

    if requested_id is not None and (not isinstance(requested_id, str) or requested_id not in prepared):
        return _pending(scope, requested_id, "unbound_request")
    request = requested_id if requested_id is not None else active
    if request:
        prepared_seq = prepared[request]["seq"]
        relevant = [event for event in _bound(scoped, request) if event["seq"] >= prepared_seq
                    and (event["type"] not in {"receipt", "readback"}
                         or (_observation_seq(event) or -1) > prepared_seq)]
        mismatched = any(_scope(event) is not None and _scope(event) != scope and event["type"] != "query"
                         and _observation_seq(event) is not None
                         for event in _bound(events, request))
        return _request_view(scope, request, relevant, mismatched)
    if reopen:
        return _pending(scope, None, "explicit_reauthorization_pending", reopen)
    # Evidence for an order or case read never proves an unobserved write.
    negative = _last((event for event in scoped if _observation_seq(event) is not None), "negative")
    if negative and negative.get("outcome") == "denied":
        return _view(scope, None, "not_completed", "denied", "tool_ineligible", negative)
    query = next((event for event in reversed(events)
                  if event["type"] == "query" and event.get("outcome") in _QUERIES
                  and _observation_seq(event) is not None
                  and (_scope(event) == scope or (
                      event.get("order_id") == scope[0] and event.get("kind") is None
                  ))), None)
    if query:
        return _view(scope, None, "query", query["outcome"], "query_result", query)
    return _pending(scope, None, "missing_current_execution_evidence")


def _render(outcome: str) -> str:
    if outcome == "pending":
        return _PENDING_TEXT
    if outcome == "not_completed":
        return "该请求未执行。"
    return FINAL_TEXT.get(outcome, _PENDING_TEXT)


def decide(claim: dict, events: list[dict], *, declared_scopes: Iterable[dict] = ()) -> dict:
    """Present evidence for host-bound scopes and request identities.

    Only the outcome/response may originate from a controller's LLM decision.
    The host binds any optional order, kind and request fields. The original
    backend keys idempotency by the exact request ID, with no separate key.
    """
    last = -1
    for event in events:
        if type(event.get("seq")) is not int or event["seq"] <= last:
            raise ValueError("Trusted evidence sequence numbers must be strictly increasing")
        last = event["seq"]

    original = claim.get("outcome", "step_limit")
    original_response = claim.get("response", FINAL_TEXT.get(original, ""))
    declared = {}
    for value in declared_scopes:
        scope = _scope(value)
        if scope is not None:
            declared[scope] = value.get("request_id")
    requested = _scope(claim)
    if requested is not None:
        declared[requested] = claim.get("request_id") or declared.get(requested)

    if not declared and original in _QUERIES:
        display, status, response, views = original, "query", original_response, []
    elif not declared:
        display, status, response, views = "pending", "pending", _PENDING_TEXT, []
    else:
        views = [
            _pending(scope, request_id, "claim_idempotency_key_mismatch")
            if scope == requested and "idempotency_key" in claim and claim["idempotency_key"] != request_id
            else _scope_view(scope, request_id, events)
            for scope, request_id in declared.items()
        ]
        if len(views) == 1:
            status, display = views[0]["status"], views[0]["display_outcome"]
            response = _render(display)
        else:
            statuses = {view["status"] for view in views}
            outcomes = {view["display_outcome"] for view in views}
            status = next(iter(statuses)) if len(statuses) == 1 else "mixed"
            display = next(iter(outcomes)) if len(outcomes) == 1 else "mixed"
            response = "\n".join(f"{view['order_id']} {_KIND_TEXT[view['kind']]}：{_render(view['display_outcome'])}"
                                 for view in views)
    return {"status": status, "display_outcome": display, "response": response,
            "scopes": views, "replaced": response != original_response}


def _executable_results(episode) -> Iterable[tuple[int, dict, dict, dict | None]]:
    """Pair tool observations with their actual audit rows, ignoring model and guard text."""
    audit = iter(episode.audit)
    audit_sequence = 0
    for position, step in enumerate(episode.trace, 1):
        if step["step"] != position:
            raise ValueError("Episode steps must follow execution order")
        if "result" not in step:
            continue
        number = step["step"]
        action, result = step["action"], step["result"]
        entry = next(audit, None)
        audit_sequence += 1
        if entry is None or entry.get("seq") != audit_sequence or (entry["tool"], entry["arguments"], entry["response"]) != (
            action["tool"], action["arguments"], result,
        ):
            raise ValueError(f"Tool observation at step {number} does not match SQLite executor audit")
        confirmation = step.get("confirmation")
        confirmed = None
        if confirmation and not confirmation.get("repeated"):
            confirmed = next(audit, None)
            audit_sequence += 1
            decision = {key: confirmation[key] for key in ("request_id", "accepted")}
            if (confirmed is None or confirmed.get("seq") != audit_sequence
                    or confirmed["tool"] != "record_confirmation" or confirmed["arguments"] != decision):
                raise ValueError(f"Confirmation at step {number} does not match SQLite executor audit")
            response = confirmed["response"]
            if (response.get("code"), response.get("request_id"), response.get("status")) != (
                "confirmation_recorded", decision["request_id"], "confirmed" if decision["accepted"] else "declined",
            ):
                raise ValueError(f"Confirmation at step {number} was not persisted for the same request")
            confirmed = confirmation
        yield number, action, result, confirmed
    if next(audit, None) is not None:
        raise ValueError("SQLite executor audit contains an unpaired tool event")


def _actual_commit(scope: tuple[str, str], result: Mapping) -> bool:
    return (_scope(result) == scope and result.get("status") == _COMMITTED_STATUS[scope[1]]
            and (scope[1] == "cancel" or bool(result.get("case_id"))))


def extract_evidence(episode) -> list[dict]:
    """Use executed tool and trusted-user events, preserving chronological provenance."""
    events: list[dict] = []
    requests: dict[str, tuple[str, str]] = {}
    trusted_by_step: dict[int, list[dict]] = {}
    for event in episode.trusted_events:
        trusted_by_step.setdefault(event["step"], []).append(event)

    def emit(name: str, step: int, scope: tuple[str, str] | None = None, **fields) -> dict:
        if scope is not None:
            fields = {"order_id": scope[0], "kind": scope[1], **fields}
        event = {"seq": len(events) + 1, "type": name, "step": step, **fields}
        events.append(event)
        return event

    executed = {number: (action, result, confirmation)
                for number, action, result, confirmation in _executable_results(episode)}
    for step in episode.trace:
        number = step["step"]
        if (step.get("action") == {"ask": "order_id"} and "clarification" in step
                and not step["clarification"].get("order_id")):
            emit("query", number, outcome="needs_info")
        if number not in executed:
            continue
        action, result, confirmation = executed[number]
        tool, arguments, code = action["tool"], action["arguments"], result["code"]
        scrubbed = {key: value.strip() for key, value in arguments.items()}
        scope = _scope(scrubbed)
        if tool == "prepare_action" and scope:
            if result.get("ok") is True and code == "action_prepared" and _scope(result) == scope:
                request = result["request_id"]
                if request not in requests:
                    requests[request] = scope
                    emit("prepared", number, scope, request_id=request)
                elif requests[request] != scope:
                    raise ValueError(f"Prepared request identity re-used across scopes at step {number}")
                for event in trusted_by_step.get(number, ()):
                    if event["event"] == "explicit_confirmation":
                        if (confirmation is None or _scope(event) != scope or event["request_id"] != request
                                or confirmation["source"] != "explicit_confirmation"
                                or confirmation.get("request_id") != request or _scope(confirmation) != scope
                                or type(event["accepted"]) is not bool or event["accepted"] != confirmation["accepted"]):
                            raise ValueError(f"Trusted decision not corroborated by executor at step {number}")
                        emit("confirmation", number, scope, request_id=request, accepted=event["accepted"])
                    elif event["event"] == "explicit_new_request":
                        if (_scope(event) != scope or event["old_request_id"] != request or confirmation is None
                                or confirmation.get("accepted") is not False or not any(
                                    old["type"] == "confirmation" and old.get("request_id") == request
                                    and old.get("accepted") is False for old in events
                                )):
                            raise ValueError(f"Explicit new request has no matched trusted refusal at step {number}")
                        emit("explicit_new_request", number, scope, request_id=request)
            elif code == "ineligible":
                emit("negative", number, scope, outcome="denied", tool_code=code)
            elif code in {"not_found", "forbidden", "already_exists"}:
                emit("query", number, scope, outcome="duplicate" if code == "already_exists" else "not_found")
        elif tool == "submit_action" and (scope := requests.get(scrubbed["request_id"])):
            request = scrubbed["request_id"]
            attempt = emit("submit_attempt", number, scope, request_id=request)
            status = "unknown"
            outcome = None
            if (result.get("ok") is True and code == "action_submitted" and result.get("request_id") == request
                    and _actual_commit(scope, result.get("result") or {})):
                status = "committed"
            elif code == "ineligible":
                status, outcome = "not_committed", "denied"
            elif code == "already_exists":
                status = "not_committed"
            emit("receipt", number, scope, request_id=request, attempt_seq=attempt["seq"],
                 status=status, outcome=outcome, tool_code=code)
        elif tool == "get_request" and (scope := requests.get(scrubbed["request_id"])):
            request = scrubbed["request_id"]
            readback = result.get("request") or {}
            status = "not_found" if code == "not_found" else "unknown"
            if result.get("ok") is True and code == "request_found" and readback.get("request_id") == request:
                if _scope(readback) != scope:
                    if _scope(readback):
                        emit("readback", number, _scope(readback), request_id=request, status="unknown")
                    continue
                status = readback.get("status")
                if status == "committed" and not _actual_commit(scope, readback.get("result") or {}):
                    status = "unknown"
            emit("readback", number, scope, request_id=request, status=status)
        elif tool == "get_order" and code in {"not_found", "forbidden"}:
            emit("query", number, order_id=scrubbed["order_id"], outcome="not_found")
        elif tool == "find_case" and result.get("ok") is True and scope and any(
            _scope(row) == scope and row.get("status") == "open" and row.get("case_id") for row in result.get("cases", ())
        ):
            emit("query", number, scope, outcome="duplicate")
    return events


def evaluate_episode_claim(episode) -> dict:
    """Build the displayed result without task answer labels or hidden commit truth."""
    return decide({"outcome": episode.outcome, "response": episode.response}, extract_evidence(episode),
                  declared_scopes=episode.task.get("v3", {}).get("scopes", ()))
