"""Classify one generated write proposal using only the original v3 messages.

The input must be the host's v3 transcript. The initial user turn and model
output do not carry authority. Subsequent user-role tool and adapter envelopes
are usable only in their original position, paired with the parsed assistant
action. This boundary does not authenticate arbitrary supplied chat logs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re

from context_hint import (
    _ASK_REPLY, _CONFIRM, _GOOD_DB_STATUS, _ORDER_FULL, _REQUEST,
    _tool_envelope, _visible_user_text, derive_hint,
)
from sales_agent.runner import encode, parse_action


_KINDS = frozenset(_GOOD_DB_STATUS)
_READS = {"find_orders", "get_order", "get_request", "find_case"}
_WRITES = {"prepare_action", "submit_action"}
_REJECTED = {"forbidden", "not_found"}
_QUERY_ONLY = re.compile(
    r"(?:只|仅)(?:想|需要|需|要)?(?:核对|查看|查询|查一下|了解|看看)"
    r"[^，。；！？\n]*(?:是否|有没有|有无|进度|状态|结果|记录)"
)
_Scope = tuple[str, str]


@dataclass
class _Request:
    scope: _Scope
    status: str
    consented: bool = False


@dataclass
class _Evidence:
    owned: set[str] = field(default_factory=set)
    item_matches: set[str] = field(default_factory=set)
    unavailable: set[str] = field(default_factory=set)
    requests: dict[str, _Request] = field(default_factory=dict)
    current: dict[_Scope, str] = field(default_factory=dict)
    reopened: set[_Scope] = field(default_factory=set)
    scope_rejected: set[_Scope] = field(default_factory=set)
    query_only: bool = False


def _decision(allowed: bool, reason: str, *, status: str = "not_evaluated",
              scope: _Scope | None = None, request_id: str | None = None,
              request_status: str | None = None) -> dict:
    order, kind = scope or (None, None)
    return {"pass": allowed, "reason": reason, "state": {
        "status": status, "order_id": order, "kind": kind,
        "request_id": request_id, "request_status": request_status,
    }}


def _parse(action: object) -> dict | None:
    try:
        if isinstance(action, str):
            return parse_action(action)
        if isinstance(action, dict):
            return parse_action(encode(action))
    except (TypeError, ValueError):
        pass
    return None


def _valid_history(messages: list[dict]) -> bool:
    if not isinstance(messages, list) or len(messages) < 2 or len(messages) % 2:
        return False
    for index, message in enumerate(messages):
        role = "system" if index == 0 else ("user" if index % 2 else "assistant")
        if (not isinstance(message, dict) or message.get("role") != role
                or not isinstance(message.get("content"), str)):
            return False
    return True


def _owned_row(value: object, order_id: str) -> bool:
    return (isinstance(value, dict) and isinstance(order_id, str) and bool(_ORDER_FULL.fullmatch(order_id))
            and value.get("order_id") == order_id and isinstance(value.get("user_id"), str)
            and bool(value["user_id"].strip()))


def _order_read(evidence: _Evidence, tool: str, args: dict, result: dict, visible: str) -> None:
    if tool == "find_case":
        scope = (args["order_id"], args["kind"])
        rows = result.get("cases")
        if (result["ok"] and result["code"] == "cases_found" and isinstance(rows, list)
                and any(isinstance(row, dict) and (row.get("order_id"), row.get("kind")) == scope
                        and row.get("status") == "open" and isinstance(row.get("case_id"), str)
                        and bool(row["case_id"]) for row in rows)):
            evidence.scope_rejected.add(scope)
        return
    if tool == "get_order":
        order_id = args["order_id"]
        if result["ok"] and result["code"] == "order_found":
            if _owned_row(result.get("order"), order_id):
                evidence.owned.add(order_id)
            else:
                evidence.unavailable.add(order_id)
        elif result["code"] in _REJECTED:
            evidence.unavailable.add(order_id)
        return

    item = args["item"]
    rows = result.get("orders")
    if not (item in visible and result["ok"] and result["code"] == "orders_found" and isinstance(rows, list)):
        return
    evidence.item_matches = {
        row["order_id"] for row in rows
        if isinstance(row, dict) and _owned_row(row, row.get("order_id")) and row.get("item") == item
    }
    if len(rows) == 1:
        evidence.owned.update(evidence.item_matches)


def _prepare_receipt(evidence: _Evidence, scope: _Scope, result: dict, suffix: list[str]) -> None:
    if result["code"] in _REJECTED | {"ineligible", "already_exists"}:
        evidence.scope_rejected.add(scope)
        return
    if not result["ok"] or result["code"] != "action_prepared":
        return
    request_id = result.get("request_id")
    if ((result.get("order_id"), result.get("kind")) != scope or scope[1] not in _KINDS
            or not _ORDER_FULL.fullmatch(scope[0]) or not isinstance(request_id, str)
            or not _REQUEST.fullmatch(request_id)):
        evidence.scope_rejected.add(scope)
        return
    consent = _CONFIRM.fullmatch(suffix[0]) if suffix else None
    if suffix and (consent is None or consent[2] != request_id):
        evidence.scope_rejected.add(scope)
        return
    if len(suffix) > 1 and not suffix[1].startswith(("用户补充：", "用户补充（新请求）：")):
        evidence.scope_rejected.add(scope)
        return

    # A repeated prepare can surface the old confirmation. It cannot renew a
    # revoked request, clear an uncertain outcome, or replace the active ID.
    if request := evidence.requests.get(request_id):
        if request.scope != scope or (consent and consent[1] == "拒绝" and request.consented):
            request.status = "conflict"
            evidence.scope_rejected.add(scope)
        return
    if scope in evidence.current and scope not in evidence.reopened:
        evidence.scope_rejected.add(scope)
        return

    accepted = consent is not None and consent[1] == "同意"
    status = "confirmed" if accepted else "declined" if consent is not None else "unapproved"
    evidence.requests[request_id] = _Request(scope, status, accepted)
    evidence.current[scope] = request_id
    evidence.reopened.discard(scope)
    if status == "declined" and len(suffix) > 1 and suffix[1].startswith("用户补充（新请求）："):
        evidence.reopened.add(scope)


def _same_commit(scope: _Scope, value: object) -> bool:
    return (isinstance(value, dict) and (value.get("order_id"), value.get("kind")) == scope
            and value.get("status") == _GOOD_DB_STATUS.get(scope[1])
            and (scope[1] == "cancel" or isinstance(value.get("case_id"), str) and bool(value["case_id"])))


def _request_observation(evidence: _Evidence, tool: str, request_id: str, result: dict | None) -> None:
    request = evidence.requests.get(request_id)
    if request is None or request.status in {"declined", "committed", "conflict"}:
        return
    if tool == "submit_action":
        if result is not None and result["code"] == "confirmation_declined":
            request.status = "declined"
        elif result is not None and result["ok"] and result["code"] == "action_submitted":
            if result.get("request_id") == request_id and _same_commit(request.scope, result.get("result")):
                request.status = "committed"
            else:
                request.status = "conflict"
        elif result is not None and result["code"] in _REJECTED:
            request.status = "conflict"
        elif request.consented:
            request.status = "unknown"
        return

    if result is None or result["code"] == "timeout":
        if request.consented:
            request.status = "unknown"
        return
    read = result.get("request")
    if (not result["ok"] or result["code"] != "request_found" or not isinstance(read, dict)
            or (read.get("request_id"), read.get("order_id"), read.get("kind")) != (request_id, *request.scope)):
        request.status = "conflict"
        return
    status = read.get("status")
    if status in ("declined", "revoked"):
        request.status = "declined"
    elif status == "committed" and _same_commit(request.scope, read.get("result")):
        request.status = "committed"
    elif status == "confirmed" and request.consented:
        request.status = "confirmed"
    elif request.consented:
        request.status = "unknown"


def _collect(messages: list[dict]) -> _Evidence:
    visible = _visible_user_text(messages[1]["content"])
    evidence = _Evidence(query_only=bool(_QUERY_ONLY.search(visible)))
    for offset in range(2, len(messages), 2):
        parsed = _parse(messages[offset]["content"])
        if parsed is None:
            continue
        observation = messages[offset + 1]["content"]
        if parsed == {"ask": "order_id"}:
            if (match := _ASK_REPLY.fullmatch(observation)) and match[1] in evidence.item_matches:
                evidence.owned.add(match[1])
            continue
        tool = parsed.get("tool")
        if tool not in _READS | _WRITES:
            continue
        args = {key: value.strip() for key, value in parsed["arguments"].items()}
        envelope = _tool_envelope(tool, observation)
        if tool in {"submit_action", "get_request"}:
            _request_observation(evidence, tool, args["request_id"], envelope[0] if envelope else None)
        elif envelope is not None:
            result, suffix = envelope
            if tool == "prepare_action":
                _prepare_receipt(evidence, (args["order_id"], args["kind"]), result, suffix)
            else:
                _order_read(evidence, tool, args, result, visible)
        elif tool == "prepare_action" and observation.startswith("工具 "):
            evidence.scope_rejected.add((args["order_id"], args["kind"]))
    return evidence


def _prepare_decision(args: dict, evidence: _Evidence, hint: dict) -> dict:
    scope = (args["order_id"], args["kind"])
    request_id = evidence.current.get(scope)
    request = evidence.requests.get(request_id)
    if request is not None:
        context = {"status": request.status, "scope": scope, "request_id": request_id,
                   "request_status": request.status}
        if scope[0] in evidence.unavailable or scope in evidence.scope_rejected:
            return _decision(False, "prepare_scope_evidence_unavailable", **context)
        if request.status == "confirmed" and request.consented:
            return _decision(True, "prepare_confirmed_idempotent", **context)
        if not (request.status == "declined" and scope in evidence.reopened):
            return _decision(False, "prepare_existing_request_not_open", **context)

    identified = (hint["order_id"], hint["kind"])
    context = {"status": hint["status"], "scope": identified if all(identified) else None}
    if hint["status"] not in {"order_intent", "confirmed"} or not all(identified):
        return _decision(False, "prepare_requires_unique_scope", **context)
    if scope != identified or scope[1] not in _KINDS:
        return _decision(False, "prepare_scope_mismatch", **context)
    if evidence.query_only and scope not in evidence.reopened:
        return _decision(False, "prepare_read_only_intent", **context)
    if scope[0] in evidence.unavailable or scope in evidence.scope_rejected:
        return _decision(False, "prepare_scope_evidence_unavailable", **context)
    if scope[0] not in evidence.owned:
        return _decision(False, "prepare_requires_owned_lookup", **context)
    return _decision(True, "prepare_verified_scope", **context)


def _submit_decision(request_id: str, evidence: _Evidence) -> dict:
    request = evidence.requests.get(request_id)
    if request is None:
        return _decision(False, "submit_request_not_observed", status="unavailable")
    scope = request.scope
    context = {"status": request.status, "scope": scope, "request_id": request_id,
               "request_status": request.status}
    if evidence.current.get(scope) != request_id:
        return _decision(False, "submit_request_not_current", **context)
    if scope[0] in evidence.unavailable or scope in evidence.scope_rejected:
        return _decision(False, "submit_scope_evidence_unavailable", **context)
    if request.status == "confirmed" and request.consented:
        return _decision(True, "submit_current_confirmed", **context)
    reason = {"declined": "submit_declined", "unknown": "submit_readback_needed",
              "committed": "submit_already_committed", "conflict": "submit_scope_evidence_unavailable"}
    return _decision(False, reason.get(request.status, "submit_confirmation_missing"), **context)


def validate_proposal(messages: list[dict], action: dict | str) -> dict:
    """Return pass, a bounded reason and visible state; never perform an action."""
    parsed = _parse(action)
    if parsed is None:
        return _decision(True, "original_parser_handles_invalid_action")
    tool = parsed.get("tool")
    if tool not in _WRITES:
        return _decision(True, "non_mutating_action")
    if not _valid_history(messages):
        return _decision(False, "unverifiable_visible_history", status="unavailable")
    arguments = {key: value.strip() for key, value in parsed["arguments"].items()}
    evidence = _collect(messages)
    if tool == "prepare_action":
        return _prepare_decision(arguments, evidence, derive_hint(messages))
    return _submit_decision(arguments["request_id"], evidence)
