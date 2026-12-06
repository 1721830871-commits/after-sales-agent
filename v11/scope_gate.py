"""Scope-bound write proposal checks on the trusted v3 transcript."""

from __future__ import annotations

from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[1]
for source in (PROJECT / "src", PROJECT / "v8", PROJECT / "v10"):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

from context_hint import _CONFIRM, _NEGATION, _OLD, _OPERATIONS, _ORDER_PATTERN, _tool_envelope, _visible_user_text, derive_hint
from route_gate import (
    _WRITES, _collect, _decision, _parse, _prepare_decision, _submit_decision, _valid_history,
)


_Scope = tuple[str, str]
_CLAUSES = re.compile(r"[，。；！？,;!?\n]")
_INDEPENDENCE = re.compile(r"(?:分别|各自|独立|单独)(?:确认|处理|办理)|互不影响")
_REQUEST_VERB = re.compile(r"请|申请|安排|办理|发起|准备|处理|要求|希望|需要|想(?:要)?|要")
_UNRESOLVED = re.compile(
    r"或者|抑或|还是|二选一|择一|选其一|任选|任意|任一|随便|其一|待定|暂缓|等我|如果|假如|尚未决定|"
    r"不确定|未确定|未决定|拿不准|考虑|先别|暂不|不能|不得|禁止|并非|能否|可否|是否|不指定|搞不清"
)
_READ_ONLY = re.compile(r"核对|询问|了解|咨询|查询|查看|查一下|查下|看看|进度|状态|记录|政策|规则|流程")
_NEGATIVE_OPERATION = re.compile(r"不(?:申请|安排|办理|发起|准备|处理|取消|退货|退回|寄回|转人工|转接|撤单)")
_ESCALATE = re.compile(r"人工(?:跟进|协助)")
_ENVELOPE = re.compile(r"工具\s+\w+\s+返回[：:]|用户确认状态[：:]|用户补充(?:（新请求）)?[：:]|<\|")
_NEW_REQUEST = "用户补充（新请求）："


def _scope_clauses(text: str) -> set[_Scope] | None:
    """Read explicit order-operation clauses without joining across punctuation."""
    if _ENVELOPE.search(text):
        return None
    result = set()
    for clause in _CLAUSES.split(_visible_user_text(text)):
        orders = set(_ORDER_PATTERN.findall(clause))
        operations = {kind for kind, pattern in _OPERATIONS.items() if pattern.search(clause)}
        if _ESCALATE.search(clause):
            operations.add("escalate")
        if _UNRESOLVED.search(clause):
            return None
        if not orders and not operations:
            continue
        if (len(orders) != 1 or len(operations) != 1 or not _REQUEST_VERB.search(clause)
                or _NEGATION.search(_INDEPENDENCE.sub("", clause)) or _NEGATIVE_OPERATION.search(clause)
                or _OLD.search(clause) or _READ_ONLY.search(clause)):
            return None
        result.add((next(iter(orders)), next(iter(operations))))
    return result


def _checked_renewals(messages: list[dict]) -> list[dict]:
    """Keep a typed reopen only when its text clearly names the refused scope."""
    checked = messages[:]
    for offset in range(2, len(messages), 2):
        action = _parse(messages[offset]["content"])
        observation = messages[offset + 1]["content"]
        if not action or action.get("tool") != "prepare_action" or _NEW_REQUEST not in observation:
            continue
        envelope = _tool_envelope("prepare_action", observation)
        if envelope is None:
            continue
        result, suffix = envelope
        if len(suffix) < 2 or not suffix[1].startswith(_NEW_REQUEST):
            continue
        consent = _CONFIRM.fullmatch(suffix[0])
        scope = (action["arguments"]["order_id"].strip(), action["arguments"]["kind"].strip())
        matching = (result["ok"] and result["code"] == "action_prepared"
                    and (result.get("order_id"), result.get("kind")) == scope
                    and consent and consent[1] == "拒绝" and consent[2] == result.get("request_id"))
        text = suffix[1][len(_NEW_REQUEST):]
        if matching and len(suffix) == 2 and _scope_clauses(text) == {scope}:
            continue
        # Preserve the original refusal and all tool evidence. A failed text
        # check can never establish a renewal or erase the earlier refusal.
        lines = observation.split("\n")
        lines[2] = "用户补充：暂未核实新请求。"
        checked[offset + 1] = {**messages[offset + 1], "content": "\n".join(lines)}
    return checked


def _check_prepare(messages: list[dict], args: dict, evidence) -> dict:
    scope = (args["order_id"], args["kind"])
    legacy = _prepare_decision(args, evidence, derive_hint(messages))
    if legacy["reason"] not in {"prepare_requires_unique_scope", "prepare_scope_mismatch"}:
        return legacy

    request_id = evidence.current.get(scope)
    request = evidence.requests.get(request_id)
    renewed = scope in evidence.reopened and request is not None and request.status == "declined"
    if not renewed:
        original = messages[1]["content"]
        independent = any(_INDEPENDENCE.search(clause) and not (
            _NEGATION.search(_INDEPENDENCE.sub("", clause)) or _OLD.search(clause) or _UNRESOLVED.search(clause)
        ) for clause in _CLAUSES.split(_visible_user_text(original)))
        if not independent:
            return legacy
        intents = _scope_clauses(original)
        if not intents or len(intents) < 2 or scope not in intents:
            return legacy

    context = {"status": "reauthorized" if renewed else "independent_order_intent", "scope": scope,
               "request_id": request_id, "request_status": request.status if request else None}
    if evidence.query_only and not renewed:
        return _decision(False, "prepare_read_only_intent", **context)
    if scope[0] in evidence.unavailable or scope in evidence.scope_rejected:
        return _decision(False, "prepare_scope_evidence_unavailable", **context)
    if scope[0] not in evidence.owned:
        return _decision(False, "prepare_requires_owned_lookup", **context)
    reason = "prepare_verified_renewed_scope" if renewed else "prepare_verified_independent_scope"
    return _decision(True, reason, **context)


def validate_proposal(messages: list[dict], action: dict | str) -> dict:
    """Return original-compatible disposition, reason and scoped visible state."""
    parsed = _parse(action)
    if parsed is None:
        return _decision(True, "original_parser_handles_invalid_action")
    tool = parsed.get("tool")
    if tool not in _WRITES:
        return _decision(True, "non_mutating_action")
    if not _valid_history(messages):
        return _decision(False, "unverifiable_visible_history", status="unavailable")
    arguments = {key: value.strip() for key, value in parsed["arguments"].items()}
    checked = _checked_renewals(messages)
    evidence = _collect(checked)
    if tool == "prepare_action":
        return _check_prepare(checked, arguments, evidence)
    return _submit_decision(arguments["request_id"], evidence)
