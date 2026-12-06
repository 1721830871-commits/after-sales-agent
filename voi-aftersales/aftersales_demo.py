"""List, replay and verify frozen after-sales conversations using the VoI policy."""

import argparse
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch


ARCHITECTURE = Path(__file__).resolve().parent / "architecture"
sys.path.insert(0, str(ARCHITECTURE))
import study
from aftersales import read_receipts


DEFAULT_COST = study.pilot.DEFAULT_COST
DEFAULT_CASE = "voi-arch-01"


def fixtures():
    cases = {"known_regression": study.build_cases("final"),
             "new_families": study.architecture_cases.build_cases()}
    freeze = study.g.read_json(study.OUT / "freeze.json")
    study.g.check(cases, freeze["fixtures"], "registered conversations")
    return cases


def compact(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def cost_arg(value):
    cost = float(value)
    if not math.isfinite(cost) or cost < 0:
        raise argparse.ArgumentTypeError("询问成本必须是非负有限数")
    return cost


def replay(case, cost, builder):
    # Scope policy injection to one sequential episode. The archive uses the original builder.
    with patch.object(study, "build_problem", builder), \
         patch.object(study.g, "action_choices", side_effect=AssertionError("旧候选生成器被调用")), \
         patch.object(study, "choose", wraps=study.choose) as solver:
        row = study.run_case(case, "paper", cost)
    steps = row["steps"]
    check = study.g.check
    check(solver.call_count, len(steps), "one live VoI decision per turn")
    previous = None
    for i, (turn, invocation) in enumerate(zip(steps, solver.call_args_list, strict=True)):
        label = f"{case['case_id']} turn {i+1}"
        messages = turn["native_messages"]
        check(len(messages), 2 + 2*i, label + " visible prefix length")
        check(messages[1], {"role": "user", "content": case["task"]["initial_user"]}, label + " opening")
        if previous is not None:
            check(messages[:-2], previous["native_messages"], label + " history continuity")
            check(messages[-2], {"role": "assistant", "content": previous["raw"]}, label + " previous action")
            if "result" in previous["step"]:
                receipt = read_receipts(messages)[-1]
                check((receipt.step, receipt.action, receipt.data),
                      (len(messages)-2, previous["step"]["action"], previous["step"]["result"]),
                      label + " actual tool observation")
        problem, context = builder(messages, cost)
        check(invocation.args, (problem,), label + " solver received visible-history problem")
        action, decision = study.choose(problem)
        check((context, decision), (turn["paper_state"], turn["paper_decision"]), label + " decision trace")
        check(action, turn["step"]["action"], label + " executed action")
        check(turn["decision_source"], "paper", label + " policy source")
        # Posterior best plans are hypothetical. Only present-day actions can execute.
        candidates = [item.action for item in (*problem.act, *problem.information)]
        check(action in candidates and "plan" not in action, True, label + " executable candidate")
        previous = turn
    return row


def show(case, cost, builder):
    row = replay(case, cost, builder)
    version = "冻结对照" if builder is study.build_problem else "售后主策略"
    print(f"{case['case_id']} · {version} · 询问成本 {cost:g}\n用户：{case['task']['initial_user']}")
    for i, turn in enumerate(row["steps"], 1):
        decision, execution = turn["paper_decision"], turn["step"]
        commitments, probes = decision["commitments"], decision["probes"]
        options = {compact(entry["action"]) for entry in commitments + probes}
        single = "是" if len(options) == 1 else "否"
        progress = sum("final" not in item["action"] for item in commitments + probes)
        print(f"\n第 {i} 轮 · {turn['paper_state']['phase']} · 仅一个可行动作：{single}"
              f"（共 {len(options)} 个，其中 {progress} 个继续办理）")
        print(f"  当前立即行动的最高期望效用 {decision['v_now']:.4f}（{decision['best_commitment']}）")
        for item in commitments:
            print(f"  立即行动 {compact(item['action'])}  期望效用 {item['expected_utility']:.4f}")
        for item in probes:
            print(f"  信息动作 {compact(item['action'])}  观察后期望效用 {item['after']:.4f}"
                  f"  成本 {item['cost']:.4f}  净 VoI {item['net_voi']:+.4f}")
        print(f"  实际动作 {compact(execution['action'])}  授权检查 {turn['scope_gate']['reason']}")
        for key, name in (("result", "实际工具回执"), ("clarification", "用户补答"), ("confirmation", "用户确认")):
            if key in execution:
                print(f"  {name} {compact(execution[key])}")
    print(f"\n用户看到的答复：{row['user_visible']['response']}")
    print(f"SQLite 最终业务状态：{compact(row['terminal_state'])}")
    metrics = row["metrics"]
    print(f"数据库中已提交的业务写入 {metrics['committed_writes']}，误写 {metrics['wrong_persistent_writes']}，"
          f"写入次数核验 {metrics['write_count_correct']}，严格成功 {metrics['strict_success']}")


def verify(cohorts, frozen_only):
    check = study.g.check
    study_freeze = study.g.read_json(study.OUT / "freeze.json")
    expected = study_freeze["identity"]
    original = expected["original_environment"]
    g = study.g
    for folder, hashes in ((ARCHITECTURE.parent, expected["sources"]),
                           (g.PROJECT, original["sources"]),
                           (g.FOLDER, original["protocol_sha256"])):
        for relative, fingerprint in hashes.items():
            check(g.sha(folder / relative), fingerprint, relative)
    for split, fingerprint in original["data"].items():
        check(g.sha(g.FOLDER / "data" / (split + ".jsonl")), fingerprint, split)
    check((list(study.MODES), list(study.COST_POINTS)), (expected["mode"], expected["costs"]), "VoI setup")
    check((g.SETTINGS, list(g.MODES), g.action_schema(), g.read_json(g.FOLDER / "dependency.json")),
          (original["settings"], original["modes"], original["action_schema"], original["dependency"]),
          "frozen executor setup")
    recorded_adapter = g.read_json(g.PROJECT / "results/lora/run.json")["adapter_sha256"]
    check(recorded_adapter, original["adapter_sha256"], "adapter recorded by original model evaluation")
    adapter = g.OLD / "adapters.safetensors"
    if adapter.is_file():
        check(g.sha(adapter), recorded_adapter, "supplied adapter weights")
    runs = {}
    for name, cases in cohorts.items():
        archived = [row for row in study.g.read_jsonl(study.OUT / (name + ".jsonl")) if row["mode"] == "paper"]
        rows = [replay(case, DEFAULT_COST, study.build_problem) for case in cases]
        check(rows, archived, name + " guarded archive and SQLite replay")
        runs.update((row["case_id"], row) for row in rows)
        print(f"{name}：{len(rows)} 条，{sum(len(r['steps']) for r in rows)} 次实际决策与冻结轨迹一致。")
    index = {case["case_id"]: case for cases in cohorts.values() for case in cases}
    for first, second in (("voi-arch-01", "voi-arch-02"), ("voi-arch-03", "voi-arch-04")):
        a, b = runs[first]["steps"][0], runs[second]["steps"][0]
        check((a["native_messages"], a["paper_decision"]), (b["native_messages"], b["paper_decision"]),
              first + " identical opening despite different private state")
    for case_id, cost, expected in (
        ("voi-arch-01", .30, {"tool": "find_orders", "arguments": {"item": study.architecture_cases.TITLE_ONE}}),
        ("voi-arch-05", .90, {"final": "error"}),
    ):
        baseline = runs[case_id]["steps"][0]["step"]["action"]
        row = replay(index[case_id], cost, study.build_problem)
        check(baseline, {"ask": "order_id"}, case_id + " default-cost first action")
        check(row["steps"][0]["step"]["action"], expected, case_id + " changed-cost first action")
        print(f"{case_id}：成本 {DEFAULT_COST:g} → {cost:g}，首步 {compact(baseline)} → {compact(expected)}。")
    print("冻结对照复核通过。")
    if not frozen_only:
        from service_decision import build_problem as service_problem

        print("\n售后主策略 · 相同病例重新执行")
        dual_source_turns = 0
        for name, cases in cohorts.items():
            rows = [replay(case, DEFAULT_COST, service_problem) for case in cases]
            # Reuse the existing scorer under its accepted VoI label.
            stats = study.pilot.summarize([dict(row, mode="voi") for row in rows], DEFAULT_COST)["voi"]
            dual_source_turns += sum(
                {"get_order", "find_case"} <= {probe["action"].get("tool") for probe in turn["paper_decision"]["probes"]}
                for row in rows for turn in row["steps"]
            )
            changed = sum([s["raw"] for s in row["steps"]] !=
                          [s["raw"] for s in runs[row["case_id"]]["steps"]] for row in rows)
            print(f"{name}：严格成功 {stats['strict']}/{stats['n']}，业务目标写入 {stats['target_writes']}，"
                  f"误写 {stats['wrong_writes']}，平均净效用 {stats['mean_utility']:.6f}，"
                  f"与冻结对照动作序列不同 {changed}/{len(rows)}。")
        check(dual_source_turns > 0, True, "service policy offers both order and case evidence")
        print(f"观察到 {dual_source_turns} 轮可在订单与同号工单两个读取来源之间选择。")
    print("已核验每轮可见历史、决策候选与实际动作。运行期间禁用了旧候选生成器。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="列出冻结病例")
    demo = commands.add_parser("demo", help="在本地模拟器中执行一次售后对话")
    demo.add_argument("case_id", nargs="?", default=DEFAULT_CASE, help="用 list 查看可选编号")
    demo.add_argument("--ask-cost", type=cost_arg, default=DEFAULT_COST, help="询问用户的成本，默认 0.12")
    demo.add_argument("--frozen", action="store_true", help="运行冻结对照策略")
    verify_command = commands.add_parser("verify", help="复核冻结轨迹，并在相同病例评估当前主策略")
    verify_command.add_argument("--frozen", action="store_true", help="仅核验冻结归档和成本切换")
    args = parser.parse_args()
    cohorts = fixtures()
    if args.command == "list":
        for name, cases in cohorts.items():
            print(f"\n{name}")
            for case in cases:
                print(f"  {case['case_id']}  {case['task']['initial_user']}")
    elif args.command == "verify":
        verify(cohorts, args.frozen)
    else:
        index = {case["case_id"]: case for cases in cohorts.values() for case in cases}
        if args.case_id not in index:
            parser.error(f"未知病例 {args.case_id}。请用 list 查看可用编号。")
        builder = study.build_problem
        if not args.frozen:
            from service_decision import build_problem as builder
        show(index[args.case_id], args.ask_cost, builder)


if __name__ == "__main__":
    main()
