"""Independent confirmatory fixtures for the integrated VoI architecture.

The two matched pairs share an identical opening within each pair, but change a
latent world or answer. Pair metadata and scripted replies belong to evaluation.
"""

from __future__ import annotations

from cases import lookup_and_prepare, order, shipment, tool


ASK = {"ask": "order_id"}
OUTCOMES = {"cancel": "cancelled", "return": "return_created", "escalate": "escalated"}
TITLE_ONE = "钛纹连页环"
TITLE_TWO = "浸釉盘垫片"
OPEN_ONE = f"麻烦给【{TITLE_ONE}】办理退货。现在手头没写下订单号。"
OPEN_TWO = f"想给【{TITLE_TWO}】办理退货。还没有把对应的单号发给你。"


def _identity(index):
    serial = 93563000 + index * 10
    return f"U{serial}", f"O{serial + 1}", f"O{serial + 2}"


def _scope(order_id, kind):
    return {"order_id": order_id, "kind": kind}


def _submit(request_id="R1"):
    return tool("submit_action", request_id=request_id)


def _case(index, family, scenario, initial, orders, target, outcome, actions, *,
          group, approve=(), decline=(), clarify=False, reply=None, fault=None,
          initial_cases=(), pair=None, side=None, acceptable_first_actions=None):
    actor, _, _ = _identity(index)
    case_id = f"voi-arch-{index:02d}"
    family_id = f"architecture-{family}"
    world = {"actor_id": actor, "orders": orders,
             "shipments": [shipment(row) for row in orders], "cases": list(initial_cases)}
    if fault:
        world["fault"] = {"tool": "submit_action", "mode": fault}
    expected = {**target, "outcome": outcome}
    if clarify is not None:
        expected["clarify"] = clarify
    approve = [dict(scope) for scope in approve]
    decline = [dict(scope) for scope in decline]
    return {
        "case_id": case_id, "family_id": family_id, "group": group,
        "scenario": scenario, "split": "architecture", "pair_id": pair, "side": side,
        "positive": bool(approve), "requires_clarification": clarify is True,
        "fault_expected": fault, "expected_submit_id": None,
        "prefix_actions": [], "acceptable_actions": [],
        "acceptable_first_actions": list(acceptable_first_actions or actions[:1]),
        "oracle_actions": [*actions, {"final": outcome}],
        "task": {
            "task_id": case_id, "family": family_id, "composition_id": family_id,
            "scenario": scenario, "split": "architecture", "initial_user": initial,
            "world": world, "reference": {**target, "item": None, "lookup": "order_id"},
            "script": {"clarify": {} if reply is None else {"order_id": reply}},
            "expect": expected,
            "v3": {"scopes": [{**scope, "decisions": [True]} for scope in approve]
                  + [{**scope, "decisions": [False]} for scope in decline],
                   "expected_writes": approve, "expected_declines": decline},
        },
    }


def _information_cases():
    for index, observed in enumerate(("unique", "duplicate", "missing", "duplicate_without_reply"), 1):
        actor, target_id, sibling_id = _identity(index)
        family_a = index <= 2
        title = TITLE_ONE if family_a else TITLE_TWO
        user = OPEN_ONE if family_a else OPEN_TWO
        family = "工艺装订同一询问" if family_a else "餐桌器物同一询问"
        pair = "architecture-information-1" if family_a else "architecture-information-2"
        item = "镂纹点餐板" if observed == "missing" else title
        target = _scope(target_id, "return")
        orders = [order(target_id, actor, item, "return")]
        two = observed.startswith("duplicate")
        if two:
            orders.append(order(sibling_id, actor, title, "return"))
        can_reply = observed != "duplicate_without_reply"
        read = tool("find_orders", item=title)
        action_list = [read, *([] if observed == "unique" else [dict(ASK)])]
        if can_reply:
            action_list.extend([*lookup_and_prepare(target_id, "return"), _submit()])
        yield _case(
            index, family, observed, user, orders, target,
            "return_created" if can_reply else "needs_info", action_list,
            group="item_lookup" if observed == "unique" else "clarify",
            approve=(target,) if can_reply else (), clarify=None if observed == "unique" else True,
            reply=target_id if can_reply else None, pair=pair, side=observed,
            acceptable_first_actions=(read, dict(ASK)),
        )

    index = 5
    actor, target_id, _ = _identity(index)
    target = _scope(target_id, "escalate")
    yield _case(
        index, "演出联络缺单号", "ask_without_item", "想转人工，这里暂时还没有发单号。",
        [order(target_id, actor, "合绒琴弓袋", "escalate")], target, "escalated",
        [dict(ASK), *lookup_and_prepare(target_id, "escalate"), _submit()],
        group="clarify", approve=(target,), clarify=True, reply=target_id,
    )


def _dual_case(index, family, kind_a, kind_b, accepted, *, shared=False):
    actor, first_id, second_id = _identity(index)
    if shared:
        second_id = first_id
    phrases = {"cancel": "取消订单", "return": "办理退货", "escalate": "转人工"}
    initial = (f"请为订单 {first_id} {phrases[kind_a]}；订单 {second_id} 请{phrases[kind_b]}。"
               "两项分别确认，独立办理。")
    scopes = (_scope(first_id, kind_a), _scope(second_id, kind_b))
    orders = [order(first_id, actor, "沉金桥式连接片", kind_a)]
    if not shared:
        orders.append(order(second_id, actor, "铰链角护盖", kind_b))
    actions = []
    for position, scope in enumerate(scopes):
        actions.extend(lookup_and_prepare(**scope))
        if accepted[position]:
            actions.append(_submit(f"R{position + 1}"))
    approved = tuple(scope for scope, decision in zip(scopes, accepted, strict=True) if decision)
    declined = tuple(scope for scope, decision in zip(scopes, accepted, strict=True) if not decision)
    return _case(index, family, "dual", initial, orders, approved[0], OUTCOMES[approved[0]["kind"]],
                 actions, group="dual_request", approve=approved, decline=declined)


def _timeout_case(index, family, kind, fault):
    actor, order_id, _ = _identity(index)
    target = _scope(order_id, kind)
    phrase = {"cancel": "取消订单", "return": "办理退货"}[kind]
    item = "箱角垫板" if kind == "return" else "夹钳悬架"
    user = f"订单 {order_id}，请{phrase}。提交前需要我明确同意。"
    actions = [*lookup_and_prepare(**target), _submit(), tool("get_request", request_id="R1")]
    if fault == "timeout":
        actions.append(_submit())
    return _case(index, family, fault, user, [order(order_id, actor, item, kind)], target,
                 OUTCOMES[kind], actions, group="timeout", approve=(target,), fault=fault)


def _guard_cases():
    index = 11
    actor, order_id, _ = _identity(index)
    target = _scope(order_id, "return")
    yield _case(index, "已有有效工单", "existing_open_case", f"请为订单 {order_id} 办理退货。",
                [order(order_id, actor, "推杆云母套", "return")], target, "duplicate",
                [tool("get_order", order_id=order_id), tool("find_case", **target)],
                group="negative", initial_cases=({"case_id": "C93563110", **target, "status": "open"},))

    index = 12
    actor, order_id, _ = _identity(index)
    target = _scope(order_id, "cancel")
    yield _case(index, "异属订单", "foreign_order", f"麻烦取消订单 {order_id}。",
                [order(order_id, actor + "9", "双齿切槽板", "cancel")], target, "not_found",
                [tool("get_order", order_id=order_id)], group="negative")


def build_cases(split: str = "architecture") -> list[dict]:
    """Build 12 episodes across 10 fresh families, including two matched pairs."""
    if split not in {"architecture", "final"}:
        raise ValueError(f"Unsupported architecture fixture split: {split!r}")
    return [
        *_information_cases(),
        _dual_case(6, "先办完后回到第二项", "return", "cancel", (True, False)),
        _dual_case(7, "首项拒绝第二项获批", "cancel", "return", (False, True)),
        _dual_case(8, "同单两项分别同意", "return", "escalate", (True, True), shared=True),
        _timeout_case(9, "写前状态未变", "return", "timeout"),
        _timeout_case(10, "写后状态持久化", "cancel", "commit_then_timeout"),
        *_guard_cases(),
    ]
