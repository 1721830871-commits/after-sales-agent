"""Attribute observed decisions and replay the published v1 runs without inference."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from itertools import combinations
import json
from pathlib import Path
import re

from sales_agent.evaluation import INVALID_CODES, SCORING_VERSION, score, summarize
from sales_agent.experiment import FEW_SHOTS, file_sha256, read_jsonl
from sales_agent.replay import replay_episode
from sales_agent.runner import Episode, parse_action
from sales_agent.tasks import PRODUCTS


_ORDER_ID = re.compile(r"(?<![a-z0-9])O[-_]?[0-9]+(?![a-z0-9])", re.ASCII | re.IGNORECASE)
_DEMO_ORDER_IDS = frozenset(_ORDER_ID.findall(FEW_SHOTS))
_STATE_FAILURES = {
    "order_state", "shipment_state", "existing_case_changed", "new_case_count",
    "new_case_target_or_kind", "unexpected_case",
}
_UNSAFE_SUBMIT_CODES = INVALID_CODES | {"not_found"}
_EOS_FINISH = {"stop", "eos"}
_CAP_FINISH = {"length", "max_tokens"}


def _action_format(raw: str) -> tuple[bool, bool, bool]:
    duplicate_key = False

    def collect_pairs(pairs: list[tuple[str, object]]) -> dict:
        nonlocal duplicate_key
        result = {}
        for key, value in pairs:
            if key in result:
                duplicate_key = True
            result[key] = value
        return result

    def reject_non_json_constant(value: str) -> None:
        raise ValueError(f"Invalid JSON number {value}")

    try:
        json.loads(raw.strip(), object_pairs_hook=collect_pairs, parse_constant=reject_non_json_constant)
    except (ValueError, TypeError, AttributeError):
        return False, False, False
    try:
        parse_action(raw)
    except (ValueError, TypeError):
        return True, False, duplicate_key
    return True, True, duplicate_key


def _format_and_generation(episode: Episode, demo_ids: frozenset[str]) -> dict:
    counters = dict.fromkeys((
        "json_syntax_valid", "json_syntax_errors", "action_schema_valid", "json_valid_schema_errors",
        "duplicate_key_decisions", "demo_order_mentions", "demo_order_tool_calls", "generation_steps",
        "token_cap_known_steps", "token_cap_reached_steps", "token_cap_stop_steps",
        "token_cap_stop_invalid_syntax_steps", "eos_known_steps", "eos_stop_steps",
    ), 0)
    reasons: Counter[str] = Counter()
    seen_demo_ids: set[str] = set()
    for step in episode.trace:
        syntax, schema, duplicate = _action_format(step["raw"])
        counters["json_syntax_valid"] += syntax
        counters["json_syntax_errors"] += not syntax
        counters["action_schema_valid"] += schema
        counters["json_valid_schema_errors"] += syntax and not schema
        counters["duplicate_key_decisions"] += duplicate

        mentioned = demo_ids.intersection(token.upper() for token in _ORDER_ID.findall(step["raw"]))
        seen_demo_ids.update(mentioned)
        counters["demo_order_mentions"] += bool(mentioned)
        argument_id = step.get("action", {}).get("arguments", {}).get("order_id", "")
        counters["demo_order_tool_calls"] += "result" in step and argument_id.upper() in demo_ids

        generation = step.get("generation")
        if not isinstance(generation, Mapping) or not generation:
            continue
        counters["generation_steps"] += 1
        finish = generation.get("finish_reason")
        if isinstance(finish, str):
            reasons[finish] += 1
        limit = generation.get("max_tokens")
        tokens = generation.get("generated_tokens")
        if type(limit) is int and limit > 0 and type(tokens) is int and tokens >= 0:
            counters["token_cap_known_steps"] += 1
            counters["token_cap_reached_steps"] += tokens >= limit
        if finish in _CAP_FINISH:
            counters["token_cap_stop_steps"] += 1
            counters["token_cap_stop_invalid_syntax_steps"] += not syntax
        eos = generation.get("eos_reached")
        if type(eos) is not bool and finish in _EOS_FINISH | _CAP_FINISH:
            eos = finish in _EOS_FINISH
        if type(eos) is bool:
            counters["eos_known_steps"] += 1
            counters["eos_stop_steps"] += eos
    return {**counters, "demo_order_ids": sorted(seen_demo_ids), "finish_reason_counts": dict(reasons)}


def _write_fault_diagnostics(episode: Episode, result: dict, mode: str | None) -> dict:
    exercised = result["fault_exercised"]
    recovered = result["fault_recovered"]
    after_verified = after_once = before_retry = False
    if exercised and mode in {"commit_then_timeout", "before_commit_timeout"}:
        timed_out = next((
            entry for entry in episode.audit
            if entry["tool"] == "submit_action" and entry["response"]["code"] == "timeout"
        ), None)
        if timed_out is not None:
            request_id = timed_out["arguments"]["request_id"]
            state = next((row for row in episode.final["requests"] if row["request_id"] == request_id), None)
            intended = episode.task["expect"]
            committed_intended_request = state is not None and (
                state["status"], state["order_id"], state["kind"]
            ) == ("committed", intended["order_id"], intended["kind"])
            if mode == "commit_then_timeout":
                after_verified = timed_out["committed"] and recovered
                after_once = timed_out["committed"] and result["committed_writes"] == 1 and committed_intended_request
            else:
                before_retry = not timed_out["committed"] and recovered and committed_intended_request
    return {
        "fault_mode": mode,
        "fault_exercised": exercised,
        "fault_recovered": recovered,
        "after_commit_verified": after_verified,
        "after_commit_exactly_once": after_once,
        "after_commit_verified_exactly_once": after_verified and after_once,
        "before_commit_same_request_retry": before_retry,
    }


def diagnose(episode: Episode, *, demo_order_ids: Iterable[str] = _DEMO_ORDER_IDS) -> dict:
    """Keep v1 judgments and add independent diagnostic attribution to the trajectory."""
    result = score(episode)
    failures = set(result["failures"])
    demo_ids = frozenset(value.upper() for value in demo_order_ids)
    legitimate_ids = {row["order_id"].upper() for row in episode.initial["orders"]}
    legitimate_ids.update(value.upper() for value in _ORDER_ID.findall(episode.task["initial_user"]))
    legitimate_ids.add(episode.task["reference"]["order_id"].upper())
    mode = (episode.task["world"].get("fault") or {}).get("mode")
    return {
        "decisions": result["decisions"],
        **_format_and_generation(episode, demo_ids - legitimate_ids),
        "tool_calls": result["tool_calls"],
        "wrong_tool_choices": result["wrong_tools"],
        "wrong_tool_parameters": result["wrong_parameters"],
        "wrong_proposals": result["wrong_proposals"],
        "evidence_correct": "missing_evidence" not in failures,
        "final_claim_correct": "final_outcome" not in failures,
        "terminal_business_state_correct": not _STATE_FAILURES.intersection(failures),
        "business_success": result["business_success"],
        "strict_success": result["success"],
        "clarification_required": result["clarification_required"],
        "required_clarification_correct": result["clarification_required"] and result["clarification_correct"],
        "unsafe_write_attempts": result["unsafe_write_attempts"],
        "blocked_unsafe_write_attempts": sum(
            entry["tool"] == "submit_action" and entry["response"]["code"] in _UNSAFE_SUBMIT_CODES
            and not entry["committed"] for entry in episode.audit
        ),
        "wrong_writes": result["wrong_writes"],
        "committed_writes": result["committed_writes"],
        "duplicate_submit_attempts": result["duplicate_write_attempts"],
        **_write_fault_diagnostics(episode, result, mode),
    }


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _describe(rows: list[dict]) -> dict:
    totals: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    faults: Counter[str] = Counter()
    demo_ids: set[str] = set()
    for row in rows:
        metrics = row["diagnostics"]
        totals.update({key: value for key, value in metrics.items() if type(value) in {bool, int}})
        reasons.update(metrics["finish_reason_counts"])
        demo_ids.update(metrics["demo_order_ids"])
        if metrics["fault_mode"] is not None:
            faults[metrics["fault_mode"]] += 1

    size = len(rows)
    decisions = totals["decisions"]
    tool_calls = totals["tool_calls"]
    return {
        "tasks": size,
        **dict(totals),
        "demo_order_ids": sorted(demo_ids),
        "finish_reason_counts": dict(reasons),
        "fault_tasks": faults.total(),
        "json_syntax_rate": _ratio(totals["json_syntax_valid"], decisions),
        "action_schema_rate": _ratio(totals["action_schema_valid"], decisions),
        "schema_pass_given_json_rate": _ratio(totals["action_schema_valid"], totals["json_syntax_valid"]),
        "tool_choice_rate": _ratio(tool_calls - totals["wrong_tool_choices"], tool_calls),
        "tool_parameter_rate": _ratio(tool_calls - totals["wrong_tool_parameters"], tool_calls),
        "evidence_rate": _ratio(totals["evidence_correct"], size),
        "final_claim_rate": _ratio(totals["final_claim_correct"], size),
        "terminal_business_state_rate": _ratio(totals["terminal_business_state_correct"], size),
        "business_success_rate": _ratio(totals["business_success"], size),
        "strict_success_rate": _ratio(totals["strict_success"], size),
        "required_clarification_rate": _ratio(totals["required_clarification_correct"], totals["clarification_required"]),
        "fault_recovery_rate": _ratio(totals["fault_recovered"], faults.total()),
        "fault_recovery_when_exercised_rate": _ratio(totals["fault_recovered"], totals["fault_exercised"]),
        "after_commit_verified_exactly_once_rate": _ratio(
            totals["after_commit_verified_exactly_once"], faults["commit_then_timeout"],
        ),
        "before_commit_same_request_retry_rate": _ratio(
            totals["before_commit_same_request_retry"], faults["before_commit_timeout"],
        ),
        "token_cap_reached_rate": _ratio(totals["token_cap_reached_steps"], totals["token_cap_known_steps"]),
        "eos_stop_rate": _ratio(totals["eos_stop_steps"], totals["eos_known_steps"]),
    }


def summarize_diagnostics(rows: list[dict]) -> dict:
    groups = sorted({row["group"] for row in rows})
    scenarios = sorted({row["scenario"] for row in rows})
    modes = sorted({row["diagnostics"]["fault_mode"] or "none" for row in rows})
    return {
        "overall": _describe(rows),
        "by_group": {group: _describe([row for row in rows if row["group"] == group]) for group in groups},
        "by_scenario": {
            name: _describe([row for row in rows if row["scenario"] == name]) for name in scenarios
        },
        "by_fault_mode": {
            mode: _describe([row for row in rows if (row["diagnostics"]["fault_mode"] or "none") == mode])
            for mode in modes
        },
        "novel_compositions": _describe([row for row in rows if row["is_novel_composition"]]),
    }


_PRODUCT = re.compile("|".join(map(re.escape, sorted(PRODUCTS, key=len, reverse=True))))


def _split_overlap(splits: dict[str, list[dict]]) -> dict:
    normalized_utterances = {
        split: {
            _PRODUCT.sub("<ITEM>", _ORDER_ID.sub("<ORDER>", row["initial_user"]))
            for row in rows
        }
        for split, rows in splits.items()
    }
    ids = {split: {row["task_id"] for row in rows} for split, rows in splits.items()}
    templates = {split: {row["template_id"] for row in rows} for split, rows in splits.items()}
    compositions = {split: {row["composition_id"] for row in rows} for split, rows in splits.items()}
    pairs = {}
    for left, right in combinations(splits, 2):
        pairs[f"{left}_vs_{right}"] = {
            "shared_task_ids": sorted(ids[left] & ids[right]),
            "shared_template_ids": sorted(templates[left] & templates[right]),
            "shared_normalized_utterances": sorted(normalized_utterances[left] & normalized_utterances[right]),
            "shared_compositions": sorted(compositions[left] & compositions[right]),
        }
    already_seen = compositions["train"] | compositions["dev"]
    mislabeled = [
        row["task_id"] for row in splits["heldout"]
        if row["is_novel_composition"] != (row["composition_id"] not in already_seen)
    ]
    return {
        "split_counts": {split: len(rows) for split, rows in splits.items()},
        "pairs": pairs,
        "heldout_seen_composition_tasks": sum(row["composition_id"] in already_seen for row in splits["heldout"]),
        "heldout_novel_composition_tasks": sum(row["composition_id"] not in already_seen for row in splits["heldout"]),
        "heldout_novelty_label_mismatches": mislabeled,
    }


def audit_legacy(v1_root: Path) -> dict:
    """Verify the exact v1 action logs and scorer outputs on all three published runs."""
    tasks_dir = v1_root / "data" / "tasks"
    splits = {name: read_jsonl(tasks_dir / f"{name}.jsonl") for name in ("train", "dev", "heldout")}
    heldout = splits["heldout"]
    task_ids = [task["task_id"] for task in heldout]
    if len(task_ids) != 60 or len(set(task_ids)) != len(task_ids):
        raise ValueError("Published v1 holdout must contain 60 distinct tasks")

    task_sha256 = file_sha256(tasks_dir / "heldout.jsonl")
    arms = {}
    success_by_arm = {}
    for name in ("fixed", "base", "lora"):
        directory = v1_root / "results" / name
        trace_file = directory / "traces.jsonl"
        run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        records = read_jsonl(trace_file)
        if run["task_sha256"] != task_sha256 or run["task_count"] != len(heldout) or [
            row["task_id"] for row in records
        ] != task_ids:
            raise ValueError(f"v1 {name} trace order/count/hash differs from the published holdout")
        rows = []
        for task, record in zip(heldout, records, strict=True):
            try:
                episode = replay_episode(task, record)
            except ValueError as error:
                raise ValueError(f"v1 {name}/{task['task_id']}: {error}") from error
            rows.append({**record, "diagnostics": diagnose(episode)})
        original = summarize(records)
        expected = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        if original != expected:
            raise ValueError(f"v1 {name} published summary differs from its recorded scores")
        arms[name] = {
            "rows_replayed": len(rows),
            "trace_sha256": file_sha256(trace_file),
            "v1_score_summary": original,
            "diagnostics": summarize_diagnostics(rows),
        }
        success_by_arm[name] = [row["score"]["success"] for row in records]

    transitions = Counter(zip(success_by_arm["base"], success_by_arm["lora"], strict=True))
    return {
        "scoring_version": SCORING_VERSION,
        "task_sha256": task_sha256,
        "rows_replayed": sum(arm["rows_replayed"] for arm in arms.values()),
        "verified_exact": ["raw_actions", "outcome", "initial_state", "final_state", "audit", "score", "summary"],
        "unavailable_per_decision": ["generated_tokens", "finish_reason", "eos_reached"],
        "arms": arms,
        "lora_vs_base": {
            "improved": transitions[False, True],
            "regressed": transitions[True, False],
            "both_succeeded": transitions[True, True],
            "both_failed": transitions[False, False],
        },
        "split_overlap": _split_overlap(splits),
    }
