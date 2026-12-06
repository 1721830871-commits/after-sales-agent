"""Build data, run policies and compare paired results from the command line."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

from .evaluation import SCORING_VERSION, score, summarize
from .runner import Episode, MAX_STEPS, SYSTEM_PROMPT, WorkflowPolicy, encode, run_episode
from .tasks import DEFAULT_SEED, PRODUCTS, write_tasks


# Synthetic prompt demonstrations use separate, impossible-in-benchmark order IDs.
FEW_SHOTS = """几个独立的动作示例（其中编号仅为示例）：
用户说“撤掉 O999900”。你输出 {"tool":"get_order","arguments":{"order_id":"O999900"}}。
用户说“帮我退货”，未给编号或商品。你输出 {"ask":"order_id"}。
用户回复“同意请求 R7”。若工具创建了对应请求，你输出 {"tool":"submit_action","arguments":{"request_id":"R7"}}。
submit_action(R7) 返回 timeout。你输出 {"tool":"get_request","arguments":{"request_id":"R7"}}。
get_request 返回转人工请求 committed。你输出 {"final":"escalated"}。"""


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        output.writelines(encode(row) + "\n" for row in rows)
    temporary.replace(path)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _shots(mode: str) -> str:
    return FEW_SHOTS if mode == "few" else ""


def _export_sft(tasks: list[dict], mode: str) -> tuple[list[dict], dict]:
    expert = WorkflowPolicy(PRODUCTS, expert=True)
    examples = []
    for task in tasks:
        episode = run_episode(task, expert, few_shots=_shots(mode))
        result = score(episode)
        if not result["success"] or result["format_errors"] or result["wrong_parameters"]:
            raise RuntimeError(f"专家轨迹未通过执行校验 {task['task_id']} {result}")
        for i, message in enumerate(episode.messages):
            if message["role"] == "assistant":
                examples.append({"task_id": task["task_id"], "messages": episode.messages[:i + 1]})
    random.Random(DEFAULT_SEED).shuffle(examples)
    return examples, {"episodes": len(tasks), "examples": len(examples)}


def prepare(args: argparse.Namespace) -> None:
    write_tasks(args.tasks, seed=args.seed)
    statistics = {}
    for task_split, sft_split in (("train", "train"), ("dev", "valid")):
        examples, stats = _export_sft(read_jsonl(args.tasks / (task_split + ".jsonl")), args.prompt)
        out = args.data / (sft_split + ".jsonl")
        write_jsonl(out, examples)
        statistics[sft_split] = {**stats, "sha256": file_sha256(out)}
    write_json(args.data / "manifest.json", {
        "seed": args.seed,
        "prompt_mode": args.prompt,
        "supervision": "每个前缀只监督末尾一条 assistant 动作及 EOS",
        "splits": statistics,
        "tasks_sha256": {
            split: file_sha256(args.tasks / (split + ".jsonl")) for split in ("train", "dev", "heldout")
        },
    })
    print(json.dumps(statistics, ensure_ascii=False), flush=True)


def evaluate(args: argparse.Namespace) -> None:
    tasks = read_jsonl(args.tasks)
    if args.limit is not None:
        tasks = tasks[:args.limit]
    task_ids = [task["task_id"] for task in tasks]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("任务编号重复")
    args.output.mkdir(parents=True, exist_ok=True)
    meta_file = args.output / "run.json"
    trace_file = args.output / "traces.jsonl"
    meta = {
        "policy": args.policy,
        "task_file": args.tasks.name,
        "task_sha256": file_sha256(args.tasks),
        "task_count": len(tasks),
        "prompt_mode": args.prompt,
        "prompt_sha256": hashlib.sha256(
            (SYSTEM_PROMPT + ("\n\n" + _shots(args.prompt) if _shots(args.prompt) else "")).encode()
        ).hexdigest(),
        "max_steps": args.max_steps,
        "max_tokens_per_decision": args.max_tokens,
        "decode": "greedy" if args.policy == "model" else "deterministic_rules",
        "model": args.model.name if args.model else None,
        "model_source": (
            json.loads((args.model / "model_source.json").read_text(encoding="utf-8"))
            if args.model and (args.model / "model_source.json").is_file() else None
        ),
        "adapter": args.adapter.name if args.adapter else None,
        "adapter_sha256": file_sha256(args.adapter / "adapters.safetensors") if args.adapter else None,
    }
    if meta_file.exists():
        if json.loads(meta_file.read_text(encoding="utf-8")) != meta:
            raise ValueError("输出目录已有配置不同的运行记录")
    elif trace_file.exists():
        raise ValueError("轨迹存在但缺少运行配置")
    else:
        write_json(meta_file, meta)
    records = _read_resume_trace(trace_file)
    if [row["task_id"] for row in records] != task_ids[:len(records)]:
        raise ValueError("已完成任务与当前任务顺序不符")

    if len(records) < len(tasks):
        if args.policy == "fixed":
            policy = WorkflowPolicy(PRODUCTS)
        else:
            from .model import LocalModel
            policy = LocalModel(args.model, adapter_path=args.adapter, max_tokens=args.max_tokens)
        with trace_file.open("a", encoding="utf-8") as traces:
            for index, task in enumerate(tasks[len(records):], len(records) + 1):
                episode = run_episode(task, policy, few_shots=_shots(args.prompt), max_steps=args.max_steps)
                detail = score(episode)
                record = {**episode.export(), "score": detail}
                traces.write(encode(record) + "\n")
                traces.flush()
                records.append(record)
                print(
                    f"{index:02d}/{len(tasks)} {task['task_id']} {task['scenario']} "
                    f"{'PASS' if detail['success'] else 'FAIL'} {episode.outcome} "
                    f"{episode.elapsed_seconds:.2f}s",
                    flush=True,
                )
    summary = summarize(records)
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary["overall"], ensure_ascii=False), flush=True)


def _read_resume_trace(path: Path) -> list[dict]:
    if not path.exists():
        return []
    # If interrupted during a write, retain only complete newline-terminated records.
    contents = path.read_bytes()
    complete = contents.rfind(b"\n") + 1
    if complete != len(contents):
        with path.open("rb+") as stream:
            stream.truncate(complete)
    return [json.loads(line) for line in contents[:complete].splitlines()]


def rescore(args: argparse.Namespace) -> None:
    """Update the scorer version from stored observations without new inference."""
    meta = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
    if file_sha256(args.tasks) != meta["task_sha256"]:
        raise ValueError("任务与原始运行不一致")
    tasks = {task["task_id"]: task for task in read_jsonl(args.tasks)}
    trace = args.run / "traces.jsonl"
    rows = read_jsonl(trace)
    if len(rows) != meta["task_count"]:
        raise ValueError("只能重算完整运行")
    for row in rows:
        episode = Episode(
            task=tasks[row["task_id"]], messages=[], initial=row["initial_state"],
            trace=row["trace"], outcome=row["outcome"], final=row["final_state"], audit=row["audit"],
        )
        row["score"] = score(episode)
    write_jsonl(trace, rows)
    write_json(args.run / "summary.json", summarize(rows))


def _paired(baseline: list[dict], adapted: list[dict]) -> dict:
    improved = regressed = both_ok = neither = 0
    template_deltas: dict[str, list[int]] = {}
    for pre, post in zip(baseline, adapted, strict=True):
        old = pre["score"]["success"]
        new = post["score"]["success"]
        improved += bool(new and not old)
        regressed += bool(old and not new)
        both_ok += bool(old and new)
        neither += bool(not old and not new)
        template = pre.get("composition_id") or pre["scenario"]
        template_deltas.setdefault(template, []).append(int(new) - int(old))
    groups = list(template_deltas.values())
    random_draw = random.Random(DEFAULT_SEED)
    draws = []
    for _ in range(4000):
        sampled = random_draw.choices(groups, k=len(groups))
        draws.append(sum(sum(group) for group in sampled) / sum(len(group) for group in sampled))
    draws.sort()
    return {
        "improved": improved, "regressed": regressed, "both_succeeded": both_ok,
        "both_failed": neither,
        "delta": (improved - regressed) / len(baseline),
        "composition_bootstrap_95": [draws[100], draws[3899]],
        "composition_clusters": len(groups),
    }


def compare(args: argparse.Namespace) -> None:
    runs = {}
    for label, directory in {"fixed": args.fixed, "base": args.base, "lora": args.lora}.items():
        rows = read_jsonl(directory / "traces.jsonl")
        meta = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        if not rows or len(rows) != meta["task_count"]:
            raise ValueError(f"{label} 未完成评测")
        if any(row["score"].get("scoring_version") != SCORING_VERSION for row in rows):
            raise ValueError(f"{label} 需要使用当前评分器重算")
        runs[label] = (meta, rows)
    common_ids = [row["task_id"] for row in runs["base"][1]]
    for meta, rows in runs.values():
        if meta["task_sha256"] != runs["base"][0]["task_sha256"] or [
            row["task_id"] for row in rows
        ] != common_ids:
            raise ValueError("对照运行的任务不一致")
    pre, post = runs["base"][0], runs["lora"][0]
    if runs["fixed"][0]["policy"] != "fixed" or pre["policy"] != "model" or post["policy"] != "model":
        raise ValueError("三组运行的执行策略配置错误")
    if pre["adapter"] is not None or post["adapter"] is None:
        raise ValueError("基线和 LoRA 运行的适配器配置错误")
    for key in ("policy", "model", "model_source", "prompt_sha256", "max_steps", "max_tokens_per_decision", "decode"):
        if pre[key] != post[key]:
            raise ValueError(f"对照配置不一致 {key}")
    write_json(args.output, {
        "scoring_version": SCORING_VERSION,
        "policies": {label: summarize(rows) for label, (_, rows) in runs.items()},
        "lora_vs_base": _paired(runs["base"][1], runs["lora"][1]),
        "task_sha256": pre["task_sha256"],
        "prompt_sha256": pre["prompt_sha256"],
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("prepare")
    create.add_argument("--tasks", type=Path, required=True)
    create.add_argument("--data", type=Path, required=True)
    create.add_argument("--seed", type=int, default=DEFAULT_SEED)
    create.add_argument("--prompt", choices=("few", "zero"), default="few")
    create.set_defaults(function=prepare)
    run = commands.add_parser("evaluate")
    run.add_argument("--policy", choices=("fixed", "model"), required=True)
    run.add_argument("--tasks", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--model", type=Path)
    run.add_argument("--adapter", type=Path)
    run.add_argument("--prompt", choices=("few", "zero"), default="few")
    run.add_argument("--max-steps", type=int, default=MAX_STEPS)
    run.add_argument("--max-tokens", type=int, default=80)
    run.add_argument("--limit", type=int)
    run.set_defaults(function=evaluate)
    refresh = commands.add_parser("rescore")
    refresh.add_argument("--run", type=Path, required=True)
    refresh.add_argument("--tasks", type=Path, required=True)
    refresh.set_defaults(function=rescore)
    join = commands.add_parser("compare")
    for label in ("fixed", "base", "lora", "output"):
        join.add_argument("--" + label, type=Path, required=True)
    join.set_defaults(function=compare)
    args = parser.parse_args()
    if args.command == "evaluate":
        if args.policy == "model" and args.model is None:
            parser.error("--policy model 需要 --model")
        if args.policy == "fixed" and (args.model is not None or args.adapter is not None):
            parser.error("--policy fixed 只能使用固定规则")
        if min(args.max_steps, args.max_tokens, args.limit if args.limit is not None else 1) < 1:
            parser.error("步数和评测数量须为正整数")
    try:
        args.function(args)
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
