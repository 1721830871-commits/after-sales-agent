"""Extract one bounded reminder from the preserved v3 model-visible context.

In v3, only the initial user message is free-form user input. Later user-role
turns are host-emitted continuations paired with the preceding assistant action.
This parser requires that boundary and cannot authenticate arbitrary chat logs.
It only supplies advisory text and never edits the transcript or executes a tool.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re

from sales_agent.runner import encode, parse_action


_ORDER = r"O[-_]?[0-9]{1,12}"
_ORDER_PATTERN = re.compile(rf"(?<![A-Za-z0-9_-]){_ORDER}(?![A-Za-z0-9_-])", re.ASCII)
_ORDER_FULL = re.compile(_ORDER, re.ASCII)
_REQUEST = re.compile(r"R[1-9][0-9]{0,9}", re.ASCII)
_ASK_REPLY = re.compile(rf"用户补充：订单号是 ({_ORDER})。", re.ASCII)
_CONFIRM = re.compile(r"用户确认状态：已(同意|拒绝)请求 (R[1-9][0-9]{0,9})。", re.ASCII)
_QUOTED = re.compile(r'“[^”\n]*”|「[^」\n]*」|‘[^’\n]*’|"[^"\n]*"|`[^`\n]*`')
_ENVELOPE_TEXT = re.compile(r"(?:工具\s+\w+\s+返回[：:]|用户确认状态[：:]|用户补充[：:]|<\|[^\n]+?\|>)[^\n]*")
_OPERATIONS = {
    "cancel": re.compile(r"取消(?:订单)?|撤单|撤销|撤掉"),
    "return": re.compile(r"退货|寄回(?:商品)?|退回(?:商品)?|退掉"),
    "escalate": re.compile(r"转(?:接)?(?:给)?(?:人工|真人|客服专员)|人工(?:客服|处理|接手|介入)|客服专员"),
}
_CURRENT = re.compile(r"本次|这次|现在|当前|改为|改成|改做|转而|只(?:要|想|办理|处理|做)|但|不过")
_OLD = re.compile(r"上次|此前|之前|以前|先前|早前|曾[经想要]|原[先本]|旧(?:记录|短信|请求)|已经(?:咨询|问过)")
_NEGATION = re.compile(r"不(?:要|用|必|想|需(?:要)?|可以|再)|暂不|先不|停止|先别|别|无须|无需")
_LABELS = {"cancel": "取消订单", "return": "退货", "escalate": "转人工"}
_GOOD_DB_STATUS = {"cancel": "cancelled", "return": "open", "escalate": "open"}


def _visible_user_text(text: str) -> str:
    text = _ENVELOPE_TEXT.sub("", text)
    text = re.sub(r"\{[^{}\n]*\}", " ", text)
    return _QUOTED.sub(" ", text)


def _operation(text: str) -> str | None:
    active = set()
    for clause in re.split(r"[，。；！？,;!?\n]", text):
        for segment in _CURRENT.split(clause):
            # A separation marker only removes old/negated descriptions, not
            # two positive instructions such as "先退货再转人工".
            for kind, pattern in _OPERATIONS.items():
                for action in pattern.finditer(segment):
                    before = segment[:action.start()]
                    after = segment[action.end():]
                    if _OLD.search(before) or _NEGATION.search(before):
                        continue
                    if re.match(r"\s*(?:先别|不做|不办|不用|不需要|先不|等等|政策|规则|流程|进度|状态|记录)", after):
                        continue
                    active.add(kind)
    return next(iter(active)) if len(active) == 1 else None


def _hint(status: str, reason: str, text: str | None = None, *, order: str | None = None,
          kind: str | None = None, request: str | None = None, request_status: str | None = None) -> dict:
    return {"text": text, "status": status, "reason": reason, "order_id": order, "kind": kind,
            "request_id": request, "request_status": request_status}


@dataclass
class _Request:
    consent: bool
    status: str
    attempted: bool = False


@dataclass
class _Context:
    visible: str
    targets: tuple[str, ...]
    kind: str | None
    order: str | None
    reason: str = "explicit_order_and_operation"
    active: str | None = None
    requests: dict[str, _Request] = field(default_factory=dict)
    blocked: str | None = None

    def summary(self) -> dict:
        if self.blocked is not None:
            return _hint("unavailable", self.blocked,
                         "现有反馈不能核实同一订单、操作或请求。请按原协议澄清或停止，勿替换编号。")
        if not self.order or not self.kind:
            return _hint("ambiguous", "order_not_unique" if not self.order else "operation_not_unique",
                         "现有信息未能唯一确定订单与操作。请按原协议澄清，勿猜测编号或操作。")
        label = f"订单 {self.order}，操作 {_LABELS[self.kind]}。"
        if self.active is None:
            return _hint("order_intent", self.reason, label + "提交前仍需核验订单和取得本次明确确认。",
                         order=self.order, kind=self.kind)
        request = self.requests[self.active]
        details = {
            "confirmed": ("confirmed", f"适配器显示请求 {self.active} 已获本次确认，仅限该请求。"),
            "declined": ("declined", f"请求 {self.active} 未获确认或已拒绝，请勿提交该请求。"),
            "unknown": ("check_request", f"请求 {self.active} 的结果未确认。按原协议查证同一请求，勿换号重试。"),
            "committed": ("committed", f"已有请求 {self.active} 的同范围提交证据，请勿重复提交。"),
        }
        status, detail = details[request.status]
        return _hint(status, self.reason, label + detail, order=self.order, kind=self.kind,
                     request=self.active, request_status=request.status)


def _tool_envelope(tool: str, observation: str) -> tuple[dict, list[str]] | None:
    prefix = f"工具 {tool} 返回："
    if not observation.startswith(prefix):
        return None
    lines = observation[len(prefix):].split("\n")
    try:
        result = json.loads(lines[0])
    except (TypeError, ValueError):
        return None
    # Adapter emits exactly one canonical JSON object. This rejects duplicate
    # keys and formatting-injected pseudo envelopes before interpreting a suffix.
    if not isinstance(result, dict) or encode(result) != lines[0] or type(result.get("ok")) is not bool:
        return None
    if not isinstance(result.get("code"), str):
        return None
    if tool != "prepare_action" and len(lines) != 1:
        return None
    return result, lines[1:]


def _clarify(context: _Context, observation: str) -> None:
    reply = _ASK_REPLY.fullmatch(observation)
    if not reply:
        return
    order = reply[1]
    if context.targets and order not in context.targets:
        context.blocked = "clarification_conflicts_with_identified_order"
        return
    # An adapter reply can disambiguate the identified candidates. It cannot
    # override a request whose consent was already tied to a different order.
    if context.active is not None and context.order != order:
        context.blocked = "clarification_conflicts_with_active_request"
        return
    context.order = order
    context.reason = "trusted_clarification"


def _read_order(context: _Context, tool: str, arguments: dict, result: dict) -> None:
    if tool == "get_order":
        asked = arguments["order_id"].strip()
        if asked != context.order:
            if context.order is not None:
                context.blocked = "lookup_order_mismatch"
            return
        if result["code"] in {"not_found", "forbidden"}:
            context.blocked = "ownership_or_lookup_rejected"
            return
        if result["ok"] and result["code"] == "order_found":
            found = result.get("order")
            if not isinstance(found, dict) or found.get("order_id") != context.order or not found.get("user_id"):
                context.blocked = "lookup_order_mismatch"
            elif context.blocked in {None, "lookup_order_mismatch"}:
                context.blocked = None
                context.reason = "trusted_owned_order_lookup"
        return
    if context.targets or context.order is not None or context.blocked is not None:
        return
    item = arguments["item"].strip()
    rows = result.get("orders")
    if (result["ok"] and result["code"] == "orders_found" and item and item in context.visible
            and isinstance(rows, list) and len(rows) == 1 and isinstance(rows[0], dict)
            and rows[0].get("item") == item and rows[0].get("user_id")
            and isinstance(order := rows[0].get("order_id"), str) and _ORDER_FULL.fullmatch(order)):
        context.order = order
        context.reason = "trusted_exact_owned_item_lookup"


def _prepare(context: _Context, arguments: dict, result: dict, suffix: list[str]) -> None:
    order, kind = arguments["order_id"].strip(), arguments["kind"]
    if not context.order or not context.kind:
        return
    if (order, kind) != (context.order, context.kind):
        context.blocked = "prepare_scope_mismatch"
        return
    if result["code"] in {"forbidden", "not_found", "ineligible", "already_exists"}:
        context.blocked = "proposal_rejected_by_tool"
        return
    if not result["ok"] or result["code"] != "action_prepared":
        return
    request = result.get("request_id")
    if ((result.get("order_id"), result.get("kind")) != (context.order, context.kind)
            or not isinstance(request, str) or not _REQUEST.fullmatch(request)):
        context.blocked = "prepare_receipt_identity_mismatch"
        return
    confirmation = _CONFIRM.fullmatch(suffix[0]) if suffix else None
    if confirmation is None or confirmation[2] != request or any(not (
        item.startswith("用户补充（新请求）：") or item.startswith("用户补充：")
    ) for item in suffix[1:]):
        if suffix or context.active is not None:
            context.blocked = "confirmation_identity_or_envelope_mismatch"
        else:
            context.reason = "scope_without_trusted_confirmation"
        return
    accepted = confirmation[1] == "同意"
    if context.blocked == "ownership_or_lookup_rejected":
        return
    if previous := context.requests.get(request):
        if previous.consent != accepted or (context.active != request and accepted):
            context.blocked = "confirmation_request_reuse"
        return
    if context.active is not None:
        context.blocked = "unrelated_request_without_reopen"
        return
    context.requests[request] = _Request(accepted, "confirmed" if accepted else "declined")
    context.active = request
    context.blocked = None
    context.reason = "trusted_confirmation" if accepted else "trusted_no_consent"
    # Never extract a scope or consent from the free-form remainder. Only
    # v3's exact typed marker after this same refused prepare can bind renewal.
    if not accepted and len(suffix) > 1 and suffix[1].startswith("用户补充（新请求）："):
        context.active = None
        context.reason = "new_scope_requires_confirmation"


def _commit_matches(context: _Context, result: object) -> bool:
    return (isinstance(result, dict) and (result.get("order_id"), result.get("kind")) == (context.order, context.kind)
            and result.get("status") == _GOOD_DB_STATUS.get(context.kind)
            and (context.kind == "cancel" or bool(result.get("case_id"))))


def _request_event(context: _Context, tool: str, arguments: dict, result: dict) -> None:
    request_id = arguments["request_id"].strip()
    if request_id != context.active or request_id not in context.requests:
        if context.active is not None:
            context.blocked = "observed_request_does_not_match_active_scope"
        return
    request = context.requests[request_id]
    if not request.consent:
        return
    if tool == "submit_action":
        request.attempted = True
        if result["code"] == "timeout":
            request.status, context.reason = "unknown", "trusted_submit_timeout"
        elif result["ok"] and result["code"] == "action_submitted":
            if result.get("request_id") != request_id or not _commit_matches(context, result.get("result")):
                context.blocked = "submit_receipt_identity_mismatch"
                return
            request.status, context.reason = "committed", "trusted_submit_receipt"
        else:
            if result["code"] == "confirmation_declined":
                request.consent, request.status = False, "declined"
            context.blocked = "submit_not_verified"
            return
    else:
        read = result.get("request")
        if (not result["ok"] or result["code"] != "request_found" or not isinstance(read, dict)
                or (read.get("request_id"), read.get("order_id"), read.get("kind")) != (
                    request_id, context.order, context.kind,
                )):
            context.blocked = "request_readback_identity_or_status_unverified"
            return
        status = read.get("status")
        if isinstance(status, str) and status in {"declined", "revoked"}:
            # An authoritative same-ID refusal is a one-way transition. A
            # later stale affirmative read cannot renew this authorization.
            request.consent, request.status = False, "declined"
            context.blocked = "request_readback_identity_or_status_unverified"
            return
        if status == "committed" and request.attempted and _commit_matches(context, read.get("result")):
            request.status = "committed"
        elif status == "confirmed" and request.status in {"confirmed", "unknown"}:
            request.status = "confirmed"
        else:
            context.blocked = "request_readback_identity_or_status_unverified"
            return
        context.reason = "trusted_request_readback"
    context.blocked = None


def derive_hint(messages: list[dict]) -> dict:
    """Return advisory evidence only for the original v3 alternating context."""
    if (len(messages) < 2 or len(messages) % 2 or [m.get("role") for m in messages[:2]] != ["system", "user"]
            or not all(isinstance(m.get("content"), str) for m in messages)):
        return _hint("none", "unexpected_transcript_boundary")
    text = _visible_user_text(messages[1]["content"])
    ids = tuple(dict.fromkeys(_ORDER_PATTERN.findall(text)))
    context = _Context(text, ids, _operation(text), ids[0] if len(ids) == 1 else None)
    for index in range(2, len(messages), 2):
        action_message, observation = messages[index:index + 2]
        if (action_message.get("role"), observation.get("role")) != ("assistant", "user"):
            return _hint("none", "unexpected_transcript_boundary")
        try:
            action = parse_action(action_message["content"])
        except (TypeError, ValueError):
            continue
        if action == {"ask": "order_id"}:
            _clarify(context, observation["content"])
            continue
        tool = action.get("tool")
        if tool is None or (envelope := _tool_envelope(tool, observation["content"])) is None:
            if (tool in {"prepare_action", "submit_action", "get_request"} and observation["content"].startswith("工具 ")):
                context.blocked = "tool_action_envelope_mismatch"
            continue
        result, suffix = envelope
        arguments = action["arguments"]
        if tool in {"get_order", "find_orders"}:
            _read_order(context, tool, arguments, result)
        elif tool == "prepare_action":
            _prepare(context, arguments, result, suffix)
        elif tool in {"submit_action", "get_request"}:
            _request_event(context, tool, arguments, result)
    return context.summary()
