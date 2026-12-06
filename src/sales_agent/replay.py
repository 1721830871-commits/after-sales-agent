"""Replay stored decisions against the original world and verify their effects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

from .environment import Environment
from .evaluation import score
from .experiment import read_jsonl
from .runner import Episode, encode, run_episode


class ReplayPolicy:
    def __init__(self, actions: list[str]) -> None:
        self._actions = iter(actions)

    def generate(self, _messages: list[dict[str, str]]) -> str:
        return next(self._actions)


def _one_record(path: Path, task_id: str) -> dict:
    rows = [row for row in read_jsonl(path) if row.get("task_id") == task_id]
    if len(rows) != 1:
        raise ValueError(f"{path} 应有且仅有一条 {task_id}，实际找到 {len(rows)} 条")
    return rows[0]


def _without_timing(trace: list[dict]) -> list[dict]:
    return [{k: v for k, v in step.items() if k != "decision_seconds"} for step in trace]


def replay_episode(task: dict, recorded: dict) -> Episode:
    actions = [step["raw"] for step in recorded["trace"]]
    if not actions or not all(isinstance(raw, str) for raw in actions):
        raise ValueError("轨迹必须包含原始模型或工作流动作")
    episode = run_episode(task, ReplayPolicy(actions), max_steps=len(actions))
    actual = {**episode.export(), "score": score(episode)}
    fields = (key for key in actual if key not in {"elapsed_seconds", "usage", "trace"})
    mismatches = [key for key in fields if key not in recorded or actual[key] != recorded[key]]
    if _without_timing(actual["trace"]) != _without_timing(recorded["trace"]):
        mismatches.append("trace")
    if mismatches:
        raise ValueError(f"回放与记录不一致 {'、'.join(mismatches)}")
    return episode


def verify_database_reopen(task: dict, recorded: dict) -> dict:
    fault = task["world"].get("fault") or {}
    if fault.get("tool") != "submit_action" or fault.get("mode") != "commit_then_timeout":
        raise ValueError("数据库恢复演示需要写入已提交但工具返回超时的任务")

    audit = recorded["audit"]
    timeout_events = [
        entry for entry in audit
        if entry["tool"] == "submit_action" and entry["committed"] and entry["response"]["code"] == "timeout"
    ]
    if len(timeout_events) != 1:
        raise ValueError("轨迹中需要恰好一次写入已提交但工具返回超时的事件")
    timeout = timeout_events[0]
    request_id = timeout["arguments"]["request_id"]
    followups = [
        entry for entry in audit if entry["seq"] > timeout["seq"] and entry["tool"] == "get_request"
        and entry["arguments"].get("request_id") == request_id
        and entry["response"].get("request", {}).get("status") == "committed"
    ]
    if not followups or not recorded["score"]["fault_recovered"]:
        raise ValueError("轨迹需要包含通过 get_request 查证已提交的成功恢复")

    with tempfile.TemporaryDirectory(prefix="sales-agent-replay-") as directory:
        db_path = Path(directory) / "episode.sqlite3"
        environment = Environment(task["world"], db_path)
        try:
            for entry in audit:
                tool, arguments = entry["tool"], entry["arguments"]
                if tool == "record_confirmation":
                    result = environment.record_confirmation(**arguments)
                else:
                    result = environment.execute(tool, arguments)
                if result != entry["response"]:
                    raise ValueError(f"第 {entry['seq']} 条审计的工具返回不一致")
                if entry["seq"] == timeout["seq"]:
                    before_reopen = environment.snapshot()
                    environment.close()
                    environment = Environment(task["world"], db_path)
                    if environment.snapshot() != before_reopen or environment.audit != audit[:entry["seq"]]:
                        raise ValueError("重新打开数据库后，业务状态或审计前缀发生变化")
            if environment.snapshot() != recorded["final_state"] or environment.audit != audit:
                raise ValueError("持久化回放的数据库终态或审计与原轨迹不一致")
        finally:
            environment.close()

    return {
        "request_id": request_id,
        "timeout_event": timeout["seq"],
        "lookup_event": followups[0]["seq"],
        "result": followups[0]["response"]["request"]["result"],
        "writes": sum(entry["committed"] for entry in audit),
    }


def _print_trace(episode: Episode, detail: dict) -> None:
    print(f"{episode.task['task_id']}  {episode.task['scenario']}")
    print(f"用户  {episode.task['initial_user']}")
    for step in episode.trace:
        print(f"{step['step']:02d}  {step['raw']}")
        if "result" in step:
            print(f"    工具返回  {encode(step['result'])}")
        if "clarification" in step:
            print(f"    用户补充  {encode(step['clarification'])}")
        if "confirmation" in step:
            print(f"    用户确认  {encode(step['confirmation'])}")
        if "format_error" in step:
            print(f"    格式错误  {step['format_error']}")
    print(f"最终回复  {episode.response or episode.outcome}")
    print(f"原任务评测  {'通过' if detail['success'] else '未通过'}  持久写入 {detail['committed_writes']} 次")
    if detail["failures"]:
        print(f"未通过原因  {'、'.join(detail['failures'])}")
    print("动作、工具返回、数据库终态、审计和评分均与原记录一致。")


def main() -> None:
    parser = argparse.ArgumentParser(description="在原售后数据库夹具上重放已保存的评测轨迹")
    parser.add_argument("--tasks", required=True, type=Path, help="包含目标任务的 JSONL")
    parser.add_argument("--trace", required=True, type=Path, help="包含原始动作的实验轨迹 JSONL")
    parser.add_argument("--task-id", required=True, help="目标任务编号")
    parser.add_argument("--resume-demo", action="store_true", help="在提交成功但超时后关闭并重开数据库")
    args = parser.parse_args()
    try:
        task = _one_record(args.tasks, args.task_id)
        recorded = _one_record(args.trace, args.task_id)
        episode = replay_episode(task, recorded)
        resumed = verify_database_reopen(task, recorded) if args.resume_demo else None
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"回放校验失败  {error}\n")
    _print_trace(episode, recorded["score"])
    if resumed:
        print(
            f"第 {resumed['timeout_event']} 条审计记录返回超时后关闭并重新打开数据库。"
            f"第 {resumed['lookup_event']} 条记录查到 {resumed['request_id']} 已提交，"
            f"写入 {resumed['writes']} 次，结果 {encode(resumed['result'])}。"
        )


if __name__ == "__main__":
    main()
