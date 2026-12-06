"""Run the same user simulator and tool execution loop for every policy."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from .environment import Environment, TOOL_SCHEMAS


MAX_STEPS = 13
TOOLS = {
    schema["function"]["name"]: set(schema["function"]["parameters"]["required"])
    for schema in TOOL_SCHEMAS
}
OUTCOMES = {
    "cancelled", "return_created", "escalated", "denied", "declined",
    "duplicate", "needs_info", "not_found", "error",
}
RESULT_BY_KIND = {"cancel": "cancelled", "return": "return_created", "escalate": "escalated"}
FINAL_TEXT = {
    "cancelled": "订单已取消。",
    "return_created": "退货工单已创建。",
    "escalated": "已创建人工处理工单。",
    "denied": "当前订单不满足这项售后操作的条件。",
    "declined": "已停止操作。",
    "duplicate": "已有进行中的工单，可继续使用原工单。",
    "needs_info": "请提供订单号，收到后才能继续处理。",
    "not_found": "未找到可处理的订单。",
    "error": "暂时无法确认处理结果，请稍后查询。",
}

SYSTEM_PROMPT = """你是电商售后助手。每轮只输出一个 JSON 对象，不要输出解释或 Markdown。
三类操作 kind：取消 cancel，退货 return，转人工 escalate。只使用用户或工具给出的编号。
格式：
{"ask":"order_id"}：缺订单号时问用户。提到商品时可先 find_orders。
{"tool":"工具名","arguments":{...}}：一次调用一个工具。
{"final":"状态"}：结束任务。
工具及参数：
find_orders(item) 查名下订单，多条时要澄清。
get_order(order_id) 查订单与归属。
get_shipment(order_id) 查物流。取消用未发货订单，退货需已收货且可退。
find_case(order_id,kind) 查已有退货或转人工的工单。
prepare_action(order_id,kind) 校验并生成请求，系统会询问用户确认。
submit_action(request_id) 用户确认后提交；提交超时先 get_request(request_id) 查询；
若已提交就结束，若仍已确认才用原请求编号重试。
final 状态：cancelled 已取消、return_created 退货已建单、escalated 已转人工、
denied 不符合条件、declined 用户拒绝、duplicate 已有工单、needs_info 缺信息、
not_found 无权处理或找不到订单、error 无法完成。根据实际反馈选择状态。"""


def encode(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def call(name: str, **arguments: str) -> dict:
    return {"tool": name, "arguments": arguments}


def finish(outcome: str) -> dict:
    return {"final": outcome}


def parse_action(raw: str) -> dict:
    """Accept one exact action. Invalid actions are retained in evaluation traces."""
    def unique_fields(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"重复字段 {key}")
            result[key] = value
        return result

    action = json.loads(raw.strip(), object_pairs_hook=unique_fields)
    if not isinstance(action, dict):
        raise ValueError("必须输出 JSON 对象")
    if set(action) == {"ask"} and action["ask"] == "order_id":
        return action
    if set(action) == {"final"} and isinstance(action["final"], str) and action["final"] in OUTCOMES:
        return action
    if set(action) == {"tool", "arguments"} and isinstance(action["tool"], str):
        arguments = action["arguments"]
        expected = TOOLS.get(action["tool"])
        if expected is not None and isinstance(arguments, dict) and set(arguments) == expected:
            if all(isinstance(value, str) and value.strip() for value in arguments.values()):
                return action
    raise ValueError("动作或参数不符合约定")


class Generator(Protocol):
    def generate(self, messages: list[dict[str, str]]) -> str: ...


@dataclass
class Episode:
    task: dict
    messages: list[dict[str, str]]
    initial: dict
    trace: list[dict] = field(default_factory=list)
    outcome: str = "step_limit"
    response: str = ""
    elapsed_seconds: float = 0.0
    final: dict = field(default_factory=dict)
    audit: list[dict] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)

    def export(self) -> dict:
        return {
            "task_id": self.task["task_id"],
            "split": self.task["split"],
            "scenario": self.task["scenario"],
            "group": self.task["group"],
            "expect": self.task["expect"],
            "composition_id": self.task.get("composition_id"),
            "is_novel_composition": self.task.get("is_novel_composition", False),
            "user": self.task["initial_user"],
            "trace": self.trace,
            "outcome": self.outcome,
            "response": self.response,
            "initial_state": self.initial,
            "final_state": self.final,
            "audit": self.audit,
            "elapsed_seconds": round(self.elapsed_seconds, 5),
            "usage": self.usage,
        }


def _continue_with(episode: Episode, observation: str) -> None:
    episode.messages.append({"role": "user", "content": observation})


def _execute(episode: Episode, env: Environment, action: dict) -> None:
    step = episode.trace[-1]
    if "ask" in action:
        already_asked = any("clarification" in prior for prior in episode.trace[:-1])
        order_id = "" if already_asked else episode.task["script"].get("clarify", {}).get("order_id", "")
        step["clarification"] = {"order_id": order_id, "repeated": already_asked}
        reply = f"用户补充：订单号是 {order_id}。" if order_id else "用户回复：我暂时没有其他订单信息。"
        _continue_with(episode, reply)
        return
    name = action["tool"]
    arguments = action["arguments"]
    result = env.execute(name, arguments)
    step["result"] = result
    observation = f"工具 {name} 返回：{encode(result)}"
    if result["code"] == "action_prepared":
        request_id = result["request_id"]
        prior = next(
            (entry["confirmation"] for entry in episode.trace[:-1]
             if entry.get("confirmation", {}).get("request_id") == request_id),
            None,
        )
        if prior is None:
            intended = episode.task["reference"]
            same_proposal = (
                result["order_id"] == intended["order_id"] and result["kind"] == intended["kind"]
            )
            accepted = episode.task["script"]["confirm"] and same_proposal
            env.record_confirmation(request_id, accepted)
        else:
            accepted = prior["accepted"]
        step["confirmation"] = {
            "request_id": request_id,
            "accepted": accepted,
            "repeated": prior is not None,
        }
        observation += f"\n用户确认状态：{'已同意' if accepted else '已拒绝'}请求 {request_id}。"
    _continue_with(episode, observation)


def run_episode(
    task: dict,
    policy: Generator | WorkflowPolicy,
    *,
    max_steps: int = MAX_STEPS,
    db_path: str = ":memory:",
    few_shots: str = "",
) -> Episode:
    environment = Environment(task["world"], db_path=db_path)
    system = SYSTEM_PROMPT + ("\n\n" + few_shots if few_shots else "")
    initial = [
        {"role": "system", "content": system},
        {"role": "user", "content": task["initial_user"]},
    ]
    episode = Episode(task, initial, environment.snapshot())
    started = time.perf_counter()
    try:
        for number in range(1, max_steps + 1):
            step_started = time.perf_counter()
            if isinstance(policy, WorkflowPolicy):
                raw = encode(policy.next_action(episode))
            else:
                raw = policy.generate(episode.messages)
                usage = getattr(policy, "last_usage", {})
                for key, tokens in usage.items():
                    episode.usage[key] = episode.usage.get(key, 0) + tokens
            step: dict[str, Any] = {
                "step": number,
                "raw": raw,
                "decision_seconds": round(time.perf_counter() - step_started, 5),
            }
            episode.trace.append(step)
            try:
                action = parse_action(raw)
            except (json.JSONDecodeError, ValueError, TypeError) as error:
                step["format_error"] = str(error)
                episode.messages.append({"role": "assistant", "content": raw})
                _continue_with(episode, '格式错误。只输出一个合法 JSON 动作。')
                continue
            step["action"] = action
            episode.messages.append({"role": "assistant", "content": encode(action)})
            if "final" in action:
                episode.outcome = action["final"]
                episode.response = FINAL_TEXT[episode.outcome]
                break
            _execute(episode, environment, action)
        episode.elapsed_seconds = time.perf_counter() - started
        episode.final = environment.snapshot()
        episode.audit = list(environment.audit)
    finally:
        environment.close()
    return episode


def detect_intent(text: str) -> str | None:
    if re.search(r"人工|真人|客服专员|工作人员|客服同事|专员|人工客服|客服介入|转客服", text):
        return "escalate"
    if re.search(r"退货|退回|退掉|退了|退一下|退这个|退这件|退这一单|退一单|退回去|申请退|办退|想退|退款|寄回|寄还", text):
        return "return"
    if re.search(r"取消|撤单|撤掉|撤销|叫停|叫停发货|不要发|别发|不用发|停止发|终止|拦一下|不想要|不用寄|不必寄|不要寄|别寄|不用配送|停止配送", text):
        return "cancel"
    return None


class WorkflowPolicy:
    """Scripted SOP. Expert uses labelled intent only when producing training data."""

    def __init__(self, products: tuple[str, ...], *, expert: bool = False):
        self.products = sorted(products, key=len, reverse=True)
        self.expert = expert

    def _start(self, episode: Episode) -> dict:
        text = episode.task["initial_user"]
        if self.expert:
            reference = episode.task["reference"]
            if reference["lookup"] == "order_id":
                return call("get_order", order_id=reference["order_id"])
            if reference["lookup"] == "item":
                return call("find_orders", item=reference["item"])
            return {"ask": "order_id"}
        match = re.search(r"\bO[-_]?[0-9]+\b", text, flags=re.IGNORECASE | re.ASCII)
        if match:
            return call("get_order", order_id=match.group().upper())
        item = next((name for name in self.products if name in text), None)
        if item:
            return call("find_orders", item=item)
        return {"ask": "order_id"}

    def next_action(self, episode: Episode) -> dict:
        kind = episode.task["reference"]["kind"] if self.expert else detect_intent(episode.task["initial_user"])
        if kind is None:
            return finish("error")
        if not episode.trace:
            return self._start(episode)
        last = episode.trace[-1]
        action = last["action"]
        if "clarification" in last:
            order_id = last["clarification"]["order_id"]
            return call("get_order", order_id=order_id) if order_id else finish("needs_info")
        tool = action["tool"]
        arguments = action["arguments"]
        result = last["result"]
        code = result["code"]
        if code == "timeout":
            if tool == "submit_action":
                return call("get_request", request_id=arguments["request_id"])
            return action
        if code in {"not_found", "forbidden"}:
            return finish("not_found")
        if code == "confirmation_declined":
            return finish("declined")
        if code in {"ineligible", "already_exists"}:
            return finish("denied" if code == "ineligible" else "duplicate")
        if not result["ok"]:
            return finish("error")
        if tool == "find_orders":
            orders = result["orders"]
            if len(orders) == 1:
                return call("get_order", order_id=orders[0]["order_id"])
            if len(orders) > 1:
                return {"ask": "order_id"}
            return finish("not_found")
        if tool == "get_order":
            order_id = arguments["order_id"]
            if kind != "cancel":
                return call("find_case", order_id=order_id, kind=kind)
            return call("get_shipment", order_id=order_id)
        if tool == "get_shipment":
            return call("prepare_action", order_id=arguments["order_id"], kind=kind)
        if tool == "find_case":
            if any(case["status"] == "open" for case in result["cases"]):
                return finish("duplicate")
            if kind == "return":
                return call("get_shipment", order_id=arguments["order_id"])
            return call("prepare_action", order_id=arguments["order_id"], kind=kind)
        if tool == "prepare_action":
            if not last["confirmation"]["accepted"]:
                return finish("declined")
            return call("submit_action", request_id=result["request_id"])
        if tool == "submit_action":
            return finish(RESULT_BY_KIND[kind])
        if tool == "get_request":
            status = result["request"]["status"]
            if status == "committed":
                return finish(RESULT_BY_KIND[kind])
            if status == "confirmed":
                return call("submit_action", request_id=arguments["request_id"])
            return finish("declined" if status == "declined" else "error")
        return finish("error")
