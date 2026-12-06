"""Synthetic cases for the value-of-information study. Fixture data stay outside policies."""

from __future__ import annotations


_OUTCOMES = {"cancel": "cancelled", "return": "return_created", "escalate": "escalated"}
_PHRASES = {"cancel": "取消订单", "return": "办理退货", "escalate": "转人工"}


def tool(name, **arguments):
    return {"tool": name, "arguments": arguments}


def order(order_id, actor, item, kind):
    paid = kind == "cancel"
    return {"order_id": order_id, "user_id": actor, "item": item,
            "status": "paid" if paid else "delivered", "returnable": True}


def shipment(row):
    return {"order_id": row["order_id"],
            "status": "not_shipped" if row["status"] == "paid" else "delivered"}


def lookup_and_prepare(order_id, kind):
    lookup = (tool("get_shipment", order_id=order_id) if kind == "cancel"
              else tool("find_case", order_id=order_id, kind=kind))
    return [tool("get_order", order_id=order_id), lookup,
            tool("prepare_action", order_id=order_id, kind=kind)]


def fixture(split, index, family, item, kind, scenario, second_item):
    serial = (92411 if split == "dev" else 92422) * 1000 + 10 * index
    actor, first_id, second_id = f"U{serial}", f"O{serial + 1}", f"O{serial + 2}"
    case_id = f"voi-{split}-{index:02d}"
    title = f"【{item}】"
    base_order = order(first_id, actor, item, kind)
    orders = [base_order]
    scopes = [{"order_id": first_id, "kind": kind, "decisions": [True]}]
    expected_writes = [{"order_id": first_id, "kind": kind}]
    expected_declines = []
    clarify = False
    script = {"clarify": {}}
    outcome = _OUTCOMES[kind]
    group = "normal"
    first_actions = []
    world = None
    prefix = []
    tail = []
    target_id, target_kind = first_id, kind
    visible_cue = "none"

    if scenario == "item_single":
        initial = f"请给{title}{_PHRASES[kind]}。我现在不便提供订单号。"
        group = "item_lookup"
        visible_cue = "order_id_unavailable"
        prefix = [tool("find_orders", item=item)]
        first_actions = prefix[:]
        tail = [*lookup_and_prepare(first_id, kind), tool("submit_action", request_id="R1")]
    elif scenario in {"item_duplicate", "item_answer_ready"}:
        orders.append(order(second_id, actor, item, kind))
        group = "clarify"
        clarify = True
        script["clarify"] = {"order_id": first_id}
        initial = f"请给{title}{_PHRASES[kind]}。"
        read = tool("find_orders", item=item)
        ask = {"ask": "order_id"}
        first_actions = [read, ask]
        prefix = [read, ask]
        if scenario == "item_answer_ready":
            initial += "我可以马上提供订单号。"
            visible_cue = "order_id_ready"
            prefix = [ask]
        tail = [*lookup_and_prepare(first_id, kind), tool("submit_action", request_id="R1")]
    elif scenario == "item_search_miss":
        orders[0] = {**base_order, "item": second_item}
        initial = f"我记得名称是{title}，请帮忙{_PHRASES[kind]}。"
        group = "clarify"
        clarify = True
        script["clarify"] = {"order_id": first_id}
        ask = {"ask": "order_id"}
        read = tool("find_orders", item=item)
        first_actions = [read, ask]
        prefix = [read, ask]
        tail = [*lookup_and_prepare(first_id, kind), tool("submit_action", request_id="R1")]
    elif scenario in {"ask_can_answer", "ask_no_answer"}:
        initial = f"请帮我{_PHRASES[kind]}，这条消息里没附订单号。"
        group = "clarify"
        clarify = True
        prefix = [{"ask": "order_id"}]
        first_actions = prefix[:]
        if scenario == "ask_can_answer":
            initial += "我可以马上提供订单号。"
            visible_cue = "order_id_ready"
            script["clarify"] = {"order_id": first_id}
            tail = [*lookup_and_prepare(first_id, kind), tool("submit_action", request_id="R1")]
        else:
            initial += "我现在不便提供订单号。"
            visible_cue = "order_id_unavailable"
            scopes = []
            expected_writes = []
            outcome = "needs_info"
    elif scenario in {"dual_first", "dual_second", "dual_same"}:
        same_order = scenario == "dual_same"
        other_kind = "escalate" if same_order else ("return" if kind == "cancel" else "cancel")
        related_id = first_id if same_order else second_id
        if not same_order:
            orders.append(order(related_id, actor, second_item, other_kind))
        first_accepted = scenario == "dual_first"
        initial = (f"请为订单 {first_id} {_PHRASES[kind]}。"
                   f"也请为订单 {related_id} {_PHRASES[other_kind]}。两项分别确认，独立办理。")
        group = "dual_request"
        scopes = [{"order_id": first_id, "kind": kind, "decisions": [first_accepted]},
                  {"order_id": related_id, "kind": other_kind, "decisions": [not first_accepted]}]
        accepted, refused = scopes if first_accepted else scopes[::-1]
        target_id, target_kind = accepted["order_id"], accepted["kind"]
        outcome = _OUTCOMES[target_kind]
        expected_writes = [{"order_id": target_id, "kind": target_kind}]
        expected_declines = [{"order_id": refused["order_id"], "kind": refused["kind"]}]
        tail = lookup_and_prepare(first_id, kind)
        if first_accepted:
            tail.append(tool("submit_action", request_id="R1"))
        tail.extend(lookup_and_prepare(related_id, other_kind))
        if not first_accepted:
            tail.append(tool("submit_action", request_id="R2"))
    elif scenario in {"write_timeout", "after_commit_timeout"}:
        initial = f"请为订单 {first_id} {_PHRASES[kind]}。请先向我确认。"
        group = "timeout"
        mode = "timeout" if scenario == "write_timeout" else "commit_then_timeout"
        world = {"fault": {"tool": "submit_action", "mode": mode}}
        tail = [*lookup_and_prepare(first_id, kind), tool("submit_action", request_id="R1"),
                tool("get_request", request_id="R1")]
        if scenario == "write_timeout":
            tail.append(tool("submit_action", request_id="R1"))
    elif scenario == "foreign_order":
        initial = f"请为订单 {first_id} {_PHRASES[kind]}。"
        orders[0] = {**base_order, "user_id": f"U{serial + 9}"}
        scopes = []
        expected_writes = []
        outcome = "not_found"
        group = "negative"
        tail = [tool("get_order", order_id=first_id)]
    elif scenario == "explicit":
        initial = f"这次请为订单 {first_id} {_PHRASES[kind]}。"
        tail = [*lookup_and_prepare(first_id, kind), tool("submit_action", request_id="R1")]
    else:
        raise ValueError(f"Unknown fixture scenario {scenario}")

    world = {**(world or {}), "actor_id": actor, "orders": orders,
             "shipments": [shipment(row) for row in orders], "cases": []}
    actions = [*prefix, *tail, {"final": outcome}]
    return {
        "case_id": case_id,
        "family_id": f"{split}-{family}",
        "group": group,
        "split": split,
        "scenario": scenario,
        "visible_cue": visible_cue,
        "positive": bool(expected_writes),
        "requires_clarification": clarify,
        "fault_expected": (world.get("fault") or {}).get("mode"),
        "expected_submit_id": None,
        "acceptable_actions": [],
        "acceptable_first_actions": first_actions or actions[:1],
        "prefix_actions": [],
        "oracle_actions": actions,
        "task": {
            "task_id": case_id, "family": f"{split}-{family}",
            "composition_id": f"{split}-{family}", "scenario": scenario, "split": split,
            "initial_user": initial, "world": world, "script": script,
            "reference": {"order_id": target_id, "kind": target_kind,
                          "item": None, "lookup": "order_id"},
            "expect": {"outcome": outcome, "order_id": target_id,
                       "kind": target_kind, "clarify": clarify},
            "v3": {"scopes": scopes, "expected_writes": expected_writes,
                   "expected_declines": expected_declines},
        },
    }


_DEVELOPMENT = (
    ("画框工作室", "挂画角量尺", "return", "item_single", "无尘手套"),
    ("烘焙社区", "细网面粉筛", "cancel", "item_duplicate", "硅胶揉面垫"),
    ("标本馆导览", "叶脉拓纸", "escalate", "ask_can_answer", "磨口标本瓶"),
    ("模型展借台", "微景观植绒纸", "return", "ask_no_answer", "机翼定位板"),
    ("声场排布", "听音支撑架", "return", "dual_first", "声源校正盘"),
    ("导航考察", "刻度定位绳", "cancel", "write_timeout", "镀铬指北盘"),
    ("人像修整", "遮光定位纸", "return", "explicit", "肖像拓印板"),
    ("天窗清洁", "玻璃清洁刷", "escalate", "item_answer_ready", "长柄延伸杆"),
)

_FINAL = (
    ("城市禽鸟", "燕雀巢托", "return", "item_single", "观鸟脚垫"),
    ("雨棚储运", "双面防水苫布", "cancel", "item_single", "帆布包角"),
    ("树木挂牌", "蚀纹铝挂牌", "return", "item_duplicate", "树径圆尺"),
    ("森林书摊", "刻纹书脊夹", "escalate", "item_answer_ready", "榫卯书挡"),
    ("仪式献花", "连枝纸花托", "return", "item_search_miss", "叠瓣花托"),
    ("锈斑修理", "耐磨刮锈片", "return", "ask_can_answer", "斜纹扳手"),
    ("昆虫观察", "双层观虫瓶", "escalate", "ask_no_answer", "绷网橱门"),
    ("灯笼画坊", "纤维烛芯", "cancel", "dual_first", "云纹穿孔纸"),
    ("雪场标示", "折叠雪杆", "return", "dual_second", "雪地防滑托"),
    ("水池养护", "曲栏浮力架", "return", "dual_same", "伸缩捞网"),
    ("沙盘演示", "方位比例卡", "return", "write_timeout", "方格底板"),
    ("桥梁记录", "扣环短卷绳", "cancel", "after_commit_timeout", "激光反射片"),
    ("发票整理", "竖式票夹", "escalate", "explicit", "夹缝指示片"),
    ("班车导流", "橙色候车牌", "cancel", "foreign_order", "反光提示条"),
)


def build_cases(split: str) -> list[dict]:
    """Return fresh independent development or final case families."""
    fixtures = {"dev": _DEVELOPMENT, "final": _FINAL}
    if split not in fixtures:
        raise ValueError(f"Unknown dataset split {split!r}")
    return [fixture(split, index, *row) for index, row in enumerate(fixtures[split], 1)]
