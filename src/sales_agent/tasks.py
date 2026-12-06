"""Generate reproducible Chinese after-sales tasks and their initial SQLite fixtures."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


DEFAULT_SEED = 20261115
DEFAULT_COUNTS = {"train": 288, "dev": 36, "heldout": 60}
PRODUCTS = (
    "便携风扇", "折叠雨伞", "桌面台灯", "运动水壶", "瑜伽垫", "机械键盘",
    "旅行背包", "真无线耳机", "针织开衫", "随行咖啡杯", "拼装积木", "手持挂烫机",
    "亚麻枕套", "保温饭盒", "电动牙刷", "降噪耳塞", "不锈钢滤网", "硅胶冰格",
    "登山手套", "便当包", "护颈靠垫", "拍立得相册", "折叠购物车", "宽檐帽",
    "玻璃花瓶", "数码收纳盒", "便携补光灯", "微波加热罩", "咖啡磨豆机", "迷你螺丝刀",
)

_GROUPS = ("normal", "missing", "fault")
_SUCCESS = {"cancel": "cancelled", "return": "return_created", "escalate": "escalated"}
_REASONS = {"denied": "ineligible", "duplicate": "already_exists", "declined": "confirmation_declined"}


@dataclass(frozen=True)
class Scenario:
    kind: str
    lookup: str = "order_id"
    outcome: str | None = None
    status: str | None = None
    shipment: str | None = None
    returnable: bool = True
    owner: str = "actor"
    existing_case: bool = False
    ambiguous: bool = False
    fault: tuple[str, str] | None = None


_SCENARIOS = {
    "cancel_paid": Scenario("cancel"),
    "return_delivered": Scenario("return"),
    "escalate_shipped": Scenario("escalate", status="shipped", shipment="in_transit"),
    "escalate_delivered": Scenario("escalate", status="delivered", shipment="delivered"),
    "cancel_shipped": Scenario("cancel", outcome="denied", status="shipped", shipment="in_transit"),
    "cancel_shipping_conflict": Scenario("cancel", outcome="denied", shipment="in_transit"),
    "return_ineligible": Scenario("return", outcome="denied", returnable=False),
    "return_shipping_unknown": Scenario("return", outcome="denied", shipment="unknown"),
    "duplicate_return": Scenario("return", outcome="duplicate", existing_case=True),
    "duplicate_escalation": Scenario("escalate", outcome="duplicate", existing_case=True),
    "cancel_declined": Scenario("cancel", outcome="declined"),
    "unknown_order": Scenario("cancel", outcome="not_found", owner="absent"),
    "foreign_order": Scenario("return", outcome="not_found", owner="foreign"),
    "cancel_item": Scenario("cancel", lookup="item"),
    "return_item": Scenario("return", lookup="item"),
    "cancel_missing": Scenario("cancel", lookup="clarify"),
    "return_missing": Scenario("return", lookup="clarify"),
    "escalate_missing": Scenario("escalate", lookup="clarify"),
    "cancel_ambiguous": Scenario("cancel", lookup="item", ambiguous=True),
    "return_ambiguous": Scenario("return", lookup="item", ambiguous=True),
    "escalate_ambiguous": Scenario("escalate", lookup="item", ambiguous=True),
    "cancel_unresolved": Scenario("cancel", lookup="clarify", outcome="needs_info"),
    "return_unresolved": Scenario("return", lookup="clarify", outcome="needs_info"),
    "return_missing_declined": Scenario("return", lookup="clarify", outcome="declined"),
    "cancel_before": Scenario("cancel", fault=("submit_action", "before_commit_timeout")),
    "cancel_after": Scenario("cancel", fault=("submit_action", "commit_then_timeout")),
    "return_before": Scenario("return", fault=("submit_action", "before_commit_timeout")),
    "return_after": Scenario("return", fault=("submit_action", "commit_then_timeout")),
    "escalate_before": Scenario("escalate", fault=("submit_action", "before_commit_timeout")),
    "escalate_after": Scenario("escalate", fault=("submit_action", "commit_then_timeout")),
    "cancel_order_read": Scenario("cancel", fault=("get_order", "timeout")),
    "return_order_read": Scenario("return", fault=("get_order", "timeout")),
    "escalate_order_read": Scenario("escalate", fault=("get_order", "timeout")),
    "cancel_item_search": Scenario("cancel", lookup="item", fault=("find_orders", "timeout")),
    "return_item_search": Scenario("return", lookup="item", fault=("find_orders", "timeout")),
    "return_missing_after": Scenario("return", lookup="clarify", fault=("submit_action", "commit_then_timeout")),
    "cancel_ambiguous_before": Scenario(
        "cancel", lookup="item", ambiguous=True, fault=("submit_action", "before_commit_timeout")
    ),
}

_SPLIT_SCENARIOS = {
    "train": {
        "normal": (
            "cancel_paid", "return_delivered", "escalate_shipped", "cancel_shipped", "return_ineligible",
            "duplicate_return", "cancel_declined", "unknown_order", "foreign_order", "cancel_item", "return_item",
        ),
        "missing": (
            "cancel_missing", "return_missing", "cancel_ambiguous", "return_ambiguous", "cancel_unresolved",
            "return_unresolved",
        ),
        "fault": (
            "cancel_before", "cancel_after", "return_before", "return_after", "cancel_order_read", "return_order_read",
            "escalate_order_read", "cancel_item_search",
        ),
    },
    "dev": {
        "normal": (
            "cancel_paid", "return_delivered", "escalate_shipped", "return_ineligible", "cancel_declined",
            "duplicate_return",
        ),
        "missing": ("cancel_missing", "return_missing", "cancel_ambiguous", "return_ambiguous", "cancel_unresolved"),
        "fault": ("cancel_before", "return_after", "cancel_order_read", "return_order_read", "cancel_item_search"),
    },
    "heldout": {
        "normal": (
            "cancel_paid", "return_delivered", "escalate_delivered", "cancel_shipping_conflict",
            "return_shipping_unknown", "duplicate_escalation", "foreign_order", "unknown_order",
        ),
        "missing": (
            "return_missing", "cancel_ambiguous", "escalate_missing", "return_missing_declined",
            "escalate_ambiguous", "cancel_unresolved",
        ),
        "fault": (
            "return_missing_after", "cancel_ambiguous_before", "escalate_after", "return_item_search",
            "escalate_before", "cancel_after",
        ),
    },
}

# Each split has its own surface forms for the operation and the way a target is expressed.
_INTENTS = {
    "train": {
        "cancel": ("麻烦帮我取消", "我不打算要了，想取消", "请帮忙撤销订单"),
        "return": ("我想申请退货", "想把货退回去", "麻烦给我办退货"),
        "escalate": ("麻烦转人工客服", "想交给人工客服处理", "请给我建人工工单"),
    },
    "dev": {
        "cancel": ("这单帮我取消一下", "我想把订单撤掉"),
        "return": ("麻烦走一下退货流程", "这单我希望退货"),
        "escalate": ("请帮我转接人工", "我想让客服专员接手"),
    },
    "heldout": {
        "cancel": ("现在想撤单", "这个我买错了，麻烦取消掉", "不要继续处理购买了，请撤销"),
        "return": ("能帮我办理退货吗", "东西收到了想退回商品", "请替我发起一个退货申请"),
        "escalate": ("我想升级给人工处理", "这个让客服专员跟进吧", "请安排人工介入"),
    },
}

_UTTERANCES = {
    "train": {
        "order_id": (
            "{intent}，订单号是 {order_id}。",
            "订单 {order_id}，{intent}。",
            "客服你好，{intent}，单号 {order_id}。",
        ),
        "item": (
            "我买的{item}，{intent}。",
            "{intent}，买的是{item}。",
        ),
        "clarify": ("你好，{intent}。", "{intent}，请协助处理。"),
    },
    "dev": {
        "order_id": (
            "单号 {order_id} 这一笔，{intent}。",
            "可以处理一下 {order_id} 吗？{intent}。",
        ),
        "item": ("是{item}的那笔订单。{intent}。", "{intent}，商品名字叫{item}。"),
        "clarify": ("有笔订单想处理，{intent}。", "在吗，{intent}。"),
    },
    "heldout": {
        "order_id": (
            "先说一下单号：{order_id}。{intent}。",
            "{intent}。对应的是 {order_id} 那笔。",
            "售后咨询，我的订单编号是{order_id}，{intent}。",
        ),
        "item": (
            "{intent}。我说的是之前下单的{item}。",
            "最近买过{item}。{intent}。",
            "商品是{item}，订单号一时找不到，{intent}。",
        ),
        "clarify": (
            "{intent}，从这里可以办吗？",
            "想办个售后。{intent}。",
            "{intent}，需要我提供什么信息？",
        ),
    },
}


def _fixture_number(split: str, index: int, slot: int, seed: int) -> int:
    # An affine permutation of the index will keep IDs unique across splits while
    # giving each split identical-looking six-digit identifiers.
    split_number = tuple(DEFAULT_COUNTS).index(split)
    unshuffled = split_number * 300_000 + index * 10 + slot
    return (65_537 * unshuffled + seed) % 1_000_000


def _build_task(split: str, index: int, seed: int) -> dict:
    group = _GROUPS[index % len(_GROUPS)]
    scenarios = _SPLIT_SCENARIOS[split][group]
    group_index = index // len(_GROUPS)
    name = scenarios[group_index % len(scenarios)]
    scenario = _SCENARIOS[name]
    rng = random.Random(f"{seed}:{split}:{index}")
    products = rng.sample(PRODUCTS, 3)
    actor_id = f"U{_fixture_number(split, index, 0, seed):06}"
    foreign_id = f"U{_fixture_number(split, index, 1, seed):06}"
    ids = [f"O{_fixture_number(split, index, slot, seed):06}" for slot in range(4)]
    target = ids[0]
    default_status = "delivered" if scenario.kind == "return" else "paid"
    default_shipment = "delivered" if scenario.kind == "return" else "not_shipped"
    status = scenario.status or default_status
    shipment = scenario.shipment or default_shipment
    target_owner = foreign_id if scenario.owner == "foreign" else actor_id

    orders = [
        {"order_id": ids[1], "user_id": actor_id, "item": products[1], "status": "shipped", "returnable": True},
        {"order_id": ids[2], "user_id": foreign_id, "item": products[0], "status": status, "returnable": True},
        {"order_id": ids[3], "user_id": actor_id, "item": products[2], "status": "delivered", "returnable": False},
    ]
    shipments = [
        {"order_id": ids[1], "status": "in_transit"},
        {"order_id": ids[2], "status": shipment},
        {"order_id": ids[3], "status": "delivered"},
    ]
    cases = []
    if scenario.owner != "absent":
        orders.append({
            "order_id": target, "user_id": target_owner, "item": products[0],
            "status": status, "returnable": scenario.returnable,
        })
        shipments.append({"order_id": target, "status": shipment})
    if scenario.ambiguous:
        # Both same-item orders can be eligible. Policy filtering alone cannot choose
        # the intended record, and the distractor is also owned by the current user.
        orders[0].update(item=products[0], status=status, returnable=scenario.returnable)
        shipments[0]["status"] = shipment
    if scenario.existing_case:
        cases.append({
            "case_id": f"C{_fixture_number(split, index, 4, seed):06}",
            "order_id": target, "kind": scenario.kind, "status": "open",
        })
    elif index % 5 < 2 and scenario.kind in {"return", "escalate"} and scenario.owner == "actor":
        # A previously closed case is allowed to coexist with a new request.
        cases.append({
            "case_id": f"C{_fixture_number(split, index, 4, seed):06}",
            "order_id": target, "kind": scenario.kind, "status": "closed",
        })
    rng.shuffle(orders)
    rng.shuffle(shipments)
    world = {"actor_id": actor_id, "orders": orders, "shipments": shipments, "cases": cases}
    if scenario.fault:
        tool, mode = scenario.fault
        world["fault"] = {"tool": tool, "mode": mode}

    outcome = scenario.outcome or _SUCCESS[scenario.kind]
    needs_info = outcome == "needs_info"
    intent_options = _INTENTS[split][scenario.kind]
    utterance_options = _UTTERANCES[split][scenario.lookup]
    wording_index = group_index // len(scenarios)
    intent_index = wording_index % len(intent_options)
    utterance_index = (wording_index // len(intent_options) + index) % len(utterance_options)
    initial_user = utterance_options[utterance_index].format(
        intent=intent_options[intent_index], order_id=target, item=products[0],
    )
    order_id = "" if needs_info else target
    reference = {"kind": scenario.kind, "order_id": order_id, "lookup": scenario.lookup}
    if scenario.lookup == "item":
        reference["item"] = products[0]
    clarify = {}
    if scenario.lookup in {"item", "clarify"} and not needs_info:
        clarify = {"order_id": order_id, "item": products[0]}
    expect = {"outcome": outcome, "order_id": order_id, "kind": scenario.kind}
    if outcome in _REASONS:
        expect["reason"] = _REASONS[outcome]
    if scenario.lookup == "order_id":
        expect["clarify"] = False
    elif scenario.lookup == "clarify" or scenario.ambiguous:
        expect["clarify"] = True
    previously_seen = any(
        name in group_scenarios
        for earlier in ("train", "dev")
        for group_scenarios in _SPLIT_SCENARIOS[earlier].values()
    )
    return {
        "task_id": f"{split}-{index + 1:03}",
        "split": split,
        "scenario": name,
        "group": group,
        "template_id": f"{split}:{scenario.kind}:{scenario.lookup}:{intent_index}:{utterance_index}",
        "composition_id": name,
        "is_novel_composition": split == "heldout" and not previously_seen,
        "initial_user": initial_user,
        "world": world,
        "script": {"clarify": clarify, "confirm": outcome != "declined"},
        "reference": reference,
        "expect": expect,
    }


def make_tasks(split: str, count: int | None = None, seed: int = DEFAULT_SEED) -> list[dict]:
    """Generate tasks with equal-sized normal, missing-information and fault groups."""
    if split not in DEFAULT_COUNTS:
        raise ValueError(f"unsupported split: {split}")
    count = DEFAULT_COUNTS[split] if count is None else count
    if not 0 < count <= 30_000:
        raise ValueError("count must be between 1 and 30000")
    return [_build_task(split, index, seed) for index in range(count)]


def write_tasks(
    output_dir: str | Path,
    seed: int = DEFAULT_SEED,
    counts: dict[str, int] | None = None,
) -> dict:
    """Write the three task splits and an auditable group and scenario manifest."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {} if counts is None else counts
    manifest = {"seed": seed, "splits": {}}
    for split in DEFAULT_COUNTS:
        tasks = make_tasks(split, counts.get(split), seed=seed)
        with (output_dir / f"{split}.jsonl").open("w", encoding="utf-8") as output:
            for task in tasks:
                print(json.dumps(task, ensure_ascii=False, sort_keys=True), file=output)
        manifest["splits"][split] = {
            "count": len(tasks),
            "groups": dict(Counter(task["group"] for task in tasks)),
            "scenarios": dict(Counter(task["scenario"] for task in tasks)),
            "template_count": len({task["template_id"] for task in tasks}),
            "novel_composition_count": sum(task["is_novel_composition"] for task in tasks),
        }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--train-count", type=int, default=DEFAULT_COUNTS["train"])
    parser.add_argument("--dev-count", type=int, default=DEFAULT_COUNTS["dev"])
    parser.add_argument("--heldout-count", type=int, default=DEFAULT_COUNTS["heldout"])
    args = parser.parse_args()
    counts = {"train": args.train_count, "dev": args.dev_count, "heldout": args.heldout_count}
    print(json.dumps(write_tasks(args.output, args.seed, counts), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
