"""Read-only replay and live parity audit for the archived v2 LoRA raw baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable, Sequence
from importlib.metadata import version
from pathlib import Path

from sales_agent.evaluation import SCORING_VERSION, score
from sales_agent.experiment import FEW_SHOTS, file_sha256, read_jsonl, write_json
from sales_agent.replay import ReplayPolicy
from sales_agent.runner import SYSTEM_PROMPT, Episode, run_episode
from sales_agent_v2.diagnostics import diagnose, summarize_diagnostics
from sales_agent_v2.experiment import Metered


_ARCHIVED_TASKS = 24
_DEFAULT_LIVE_TASK_IDS = ("v2-final-01", "v2-final-18")
_USAGE_KEYS = ("prompt_tokens", "generated_tokens")
_MISSING = object()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _check_hashes(base: Path, expected: dict[str, str]) -> None:
    for name, digest in expected.items():
        if file_sha256(base / name) != digest:
            raise ValueError(f"Legacy fingerprint mismatch: {base / name}")


def _archived_inputs(v1_root: Path, v2_root: Path) -> tuple[dict, dict, list[dict], list[dict], str]:
    results = v2_root / "results"
    frozen = _read_json(results / "final_freeze.json")["lock"]
    registered = _read_json(results / "experiment.json")
    identity = frozen["identity"]
    if identity != registered["identity"]:
        raise ValueError("Legacy registered and frozen v2 identities differ")
    _check_hashes(v1_root / "src", identity["v1_source_sha256"])
    _check_hashes(v2_root / "src", frozen["v2_source_sha256"])
    _check_hashes(v2_root, {"configs/protocol.json": identity["protocol_sha256"]})
    _check_hashes(v2_root / "data", identity["data_sha256"])
    _check_hashes(v1_root / "results/adapter", {
        "adapters.safetensors": identity["adapter_sha256"],
        "adapter_config.json": identity["adapter_control_sha256"],
    })
    config = _read_json(v2_root / "configs/protocol.json")
    prompt_hash = hashlib.sha256((SYSTEM_PROMPT + "\n\n" + FEW_SHOTS).encode()).hexdigest()
    settings = {
        "prompt_mode": "few",
        "prompt_sha256": prompt_hash,
        "scoring_version": SCORING_VERSION,
        "decode": "greedy",
        "max_steps": 13,
        "max_tokens": 80,
    }
    if any(config[key] != value for key, value in settings.items()):
        raise ValueError("Legacy prompt, scoring, decoding or budget changed")
    for key in ("prompt_sha256", "scoring_version", "model_sha256", "adapter_sha256"):
        if config[key] != identity[key]:
            raise ValueError(f"Legacy config and recorded identity disagree on {key}")
    if registered["budget"] != {key: settings[key] for key in ("max_steps", "max_tokens")}:
        raise ValueError("Legacy inference budgets differ from the registered budgets")

    archive = results / "final/lora_raw"
    trace_path = archive / "traces.jsonl"
    trace_hash = file_sha256(trace_path)
    marker = _read_json(archive / "complete.json")
    if marker["trace_sha256"] != trace_hash:
        raise ValueError("Archived LoRA raw trace differs from its completion fingerprint")
    tasks = read_jsonl(v2_root / "data/final.jsonl")
    records = read_jsonl(trace_path)
    task_ids = [task["task_id"] for task in tasks]
    if (
        marker["tasks"] != _ARCHIVED_TASKS
        or len(set(task_ids)) != len(tasks)
        or len(tasks) != _ARCHIVED_TASKS
        or task_ids != [record["task_id"] for record in records]
        or identity["counts"]["final"] != _ARCHIVED_TASKS
    ):
        raise ValueError("Legacy LoRA raw trace does not contain the full ordered v2 final set")
    return config, identity, tasks, records, trace_hash


def _attach_generation(episode: Episode, generation: Sequence[dict]) -> None:
    for step, metadata in zip(episode.trace, generation, strict=True):
        step["generation"] = metadata


def _validate_generation(record: dict, max_tokens: int, max_steps: int) -> list[dict]:
    if not 1 <= len(record["trace"]) <= max_steps:
        raise ValueError("Invalid archived step budget")
    metadata = [step["generation"] for step in record["trace"]]
    for entry in metadata:
        if set(entry) != {*_USAGE_KEYS, "finish_reason", "max_tokens"}:
            raise ValueError("Archived raw generation fields differ from the raw protocol")
        if entry["max_tokens"] != max_tokens:
            raise ValueError("Archived step used a different token budget")
        length = entry["generated_tokens"]
        reason = entry["finish_reason"]
        if (
            not isinstance(length, int) or not 1 <= length <= max_tokens
            or reason not in {"stop", "length"}
            or (reason == "length" and length != max_tokens)
            or not isinstance(entry["prompt_tokens"], int) or entry["prompt_tokens"] < 1
        ):
            raise ValueError("Inconsistent archived generation accounting")
    if {key: sum(entry[key] for entry in metadata) for key in _USAGE_KEYS} != record["usage"]:
        raise ValueError("Summed archived decision token usage differs from episode usage")
    return metadata


def _compare_episode(episode: Episode, record: dict) -> None:
    actual = episode.export()
    mismatches = [
        key for key, value in actual.items()
        if key not in {"trace", "elapsed_seconds"} and value != record.get(key, _MISSING)
    ]
    if len(actual["trace"]) != len(record["trace"]):
        mismatches.append("trace length")
    for index, (live, archived) in enumerate(zip(actual["trace"], record["trace"]), 1):
        keys = (set(live) | set(archived)) - {"decision_seconds"}
        mismatches.extend(
            f"step {index} {key}" for key in sorted(keys)
            if live.get(key, _MISSING) != archived.get(key, _MISSING)
        )
    if score(episode) != record["score"]:
        mismatches.append("strict score")
    if diagnose(episode) != record["diagnostics"]:
        mismatches.append("v2 diagnostics")
    if mismatches:
        raise ValueError(f'{record["task_id"]}: parity mismatch in {", ".join(mismatches)}')


def _replay(
    task: dict, record: dict, max_steps: int, max_tokens: int,
    runner: Callable[..., Episode],
) -> Episode:
    archived_generation = _validate_generation(record, max_tokens, max_steps)
    raw_actions = [step["raw"] for step in record["trace"]]
    if not all(isinstance(action, str) for action in raw_actions):
        raise ValueError("Archived generation must contain string actions")
    try:
        episode = runner(
            task, ReplayPolicy(raw_actions), max_steps=max_steps, few_shots=FEW_SHOTS,
        )
    except StopIteration as error:
        raise ValueError(f'Archive ended before the v1 runner for {task["task_id"]}') from error
    if len(episode.trace) != len(raw_actions):
        raise ValueError(f'Archive contains actions after v1 stopped for {task["task_id"]}')
    # Replay verifies the environment, actions and scores. Token counts are archived
    # metadata here, with independent live generation coverage in the sentinel cases.
    _attach_generation(episode, archived_generation)
    episode.usage = dict(record["usage"])
    _compare_episode(episode, record)
    return episode


def verify_legacy_parity(
    v1_root: Path,
    v2_root: Path,
    model_path: Path | None,
    *,
    live_task_ids: Sequence[str] = (),
    replay_runner: Callable[..., Episode] | None = None,
) -> dict:
    """Check all archived decisions offline and optionally verify actual local generation."""
    config, identity, tasks, records, trace_hash = _archived_inputs(v1_root, v2_root)
    max_steps, max_tokens = config["max_steps"], config["max_tokens"]
    recomputed_rows = []
    live_rows = {}
    for task, record in zip(tasks, records, strict=True):
        episode = _replay(task, record, max_steps, max_tokens, run_episode)
        if replay_runner is not None:
            _replay(task, record, max_steps, max_tokens, replay_runner)
        recomputed_rows.append({**record, "score": score(episode), "diagnostics": diagnose(episode)})
        live_rows[task["task_id"]] = (task, record)
    original_summary = _read_json(v2_root / "results/final/lora_raw/summary.json")
    if summarize_diagnostics(recomputed_rows) != original_summary:
        raise ValueError("Recomputed diagnostics disagree with the published final LoRA raw summary")

    live = []
    if live_task_ids:
        if model_path is None:
            raise ValueError("A local model path is required for selected live sentinel IDs")
        if len(set(live_task_ids)) != len(live_task_ids) or set(live_task_ids) - live_rows.keys():
            raise ValueError("Live sentinel IDs must be unique existing v2 final task IDs")
        _check_hashes(model_path, {
            "model.safetensors": identity["model_sha256"],
            **identity["model_tokenizer_config_sha256"],
        })
        actual_runtime = {name: version(name) for name in identity["runtime"]}
        if actual_runtime != identity["runtime"]:
            raise ValueError("Installed local model runtime differs from the frozen v2 runtime")
        from sales_agent.model import LocalModel

        backend = LocalModel(
            model_path, adapter_path=v1_root / "results/adapter", max_tokens=max_tokens
        )
        for task_id in live_task_ids:
            task, record = live_rows[task_id]
            meter = Metered(backend, max_tokens)
            episode = run_episode(task, meter, max_steps=max_steps, few_shots=FEW_SHOTS)
            _attach_generation(episode, meter.steps)
            _compare_episode(episode, record)
            live.append({
                "task_id": task_id,
                "scenario": task["scenario"],
                "decisions": len(episode.trace),
                "outcome": episode.outcome,
                "strict_success": record["score"]["success"],
                "fault_exercised": record["score"]["fault_exercised"],
                "fault_recovered": record["score"]["fault_recovered"],
                "usage": episode.usage,
                "finish_reasons": [metadata["finish_reason"] for metadata in meter.steps],
                "exact": True,
            })

    return {
        "reference": "v2 final LoRA raw",
        "trace_sha256": trace_hash,
        "tasks_sha256": identity["data_sha256"]["final.jsonl"],
        "settings": {
            "prompt_sha256": identity["prompt_sha256"],
            "model_sha256": identity["model_sha256"],
            "adapter_sha256": identity["adapter_sha256"],
            "scoring_version": SCORING_VERSION,
            "decode": config["decode"],
            "max_steps": max_steps,
            "max_tokens": max_tokens,
            "registered_runtime": identity["runtime"],
        },
        "offline_replay": {
            "tasks": len(records),
            "decisions": sum(len(record["trace"]) for record in records),
            "strict_success": sum(record["score"]["success"] for record in records),
            "verified": [
                "raw and parsed decisions", "tool returns", "user clarification and confirmation",
                "initial and final database state", "audit", "outcome and response",
                "v1 strict score", "v2 diagnostics and published summary",
            ],
            "generation_metadata_source": "archives; accounting checked, not regenerated",
            "exact": True,
        },
        "replay_runner": {
            "tested": replay_runner is not None,
            "tasks": len(records) if replay_runner is not None else 0,
            "exact": True if replay_runner is not None else None,
        },
        "live": {
            "tasks": live,
            "tested": bool(live),
            "runner": "sales_agent.runner.run_episode",
            "additional_verified": ["per-decision raw generated text", "tokens", "EOS/budget finish reason"]
            if live else [],
        },
    }


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-root", type=Path, default=root)
    parser.add_argument("--v2-root", type=Path, default=root / "v2")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--task-id", action="append")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = verify_legacy_parity(
        args.v1_root, args.v2_root, args.model_path,
        live_task_ids=args.task_id or (_DEFAULT_LIVE_TASK_IDS if args.model_path else ()),
    )
    if args.out is None:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        if not args.out.resolve().is_relative_to(root / "v3"):
            parser.error("--out must be inside the v3 project")
        write_json(args.out, report)


if __name__ == "__main__":
    main()
