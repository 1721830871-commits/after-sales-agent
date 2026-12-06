"""Reconstruct an actual next-model prefix through the archived v3 runner."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from typing import Sequence

from context_hint import derive_hint
from sales_agent.experiment import FEW_SHOTS
from sales_agent.runner import MAX_STEPS, encode, parse_action
from sales_agent_v3.runner import run_case


@dataclass(frozen=True)
class Proof:
    messages: list[dict]
    facts: dict
    prefix_steps: int
    remaining_steps: int
    prefix_trace: list[dict]
    trusted_events: list[dict]
    initial_state: dict
    terminal_state: dict
    audit: list[dict]
    messages_sha256: str
    prefix_sha256: str
    closed_by_refusal: bool

    def export(self) -> dict:
        return asdict(self)


def messages_hash(messages: list[dict]) -> str:
    return sha256(encode(messages).encode()).hexdigest()


def _digest(value: dict) -> str:
    blob = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)
    return sha256(blob.encode()).hexdigest()


def derive_facts(messages: list[dict]) -> dict:
    """Project earlier visible facts to the two allowed short fact slots.

    The old v8 extractor knows which v3 turns originated from the trusted
    tool/user adapter. v9 projects only order and operation and never carries
    any request ID, protocol recommendation, outstanding consent or hidden DB
    state into the experimental reminder.
    """
    previous = derive_hint(messages)
    safe_scope = (previous["status"] in {"order_intent", "confirmed", "check_request"}
                  and previous["reason"] != "new_scope_requires_confirmation"
                  and previous["order_id"] and previous["kind"])
    if safe_scope:
        return {"order_id": previous["order_id"], "kind": previous["kind"], "request_id": None,
                "status": "identified", "reason": previous["reason"]}
    status = "clarification_needed" if previous["status"] in {"none", "ambiguous"} else "unavailable"
    return {"order_id": None, "kind": None, "request_id": None, "status": status, "reason": previous["reason"]}


class _AtDecision(Exception):
    """Stop at the model callback without creating a synthetic next action."""


class _RecordingPolicy:
    def __init__(self, actions: Sequence[str]):
        self.actions = actions
        self.dispatched = 0
        self.boundary: list[dict] | None = None

    def generate(self, messages: list[dict]) -> str:
        if self.dispatched == len(self.actions):
            self.boundary = deepcopy(messages)
            raise _AtDecision
        raw = self.actions[self.dispatched]
        self.dispatched += 1
        return raw


def _authored_actions(case: dict, max_steps: int) -> tuple[list[dict], list[str]]:
    if "v3" not in case or not isinstance(case.get("v9", {}).get("prefix_actions"), list):
        raise ValueError("A v9 fixture requires v3 user-adapter state and a prefix action list")
    actions = case["v9"]["prefix_actions"]
    if type(max_steps) is not int or max_steps < 1 or len(actions) >= max_steps:
        raise ValueError("The authored prefix must leave room for one actual model decision")
    encoded = []
    for index, action in enumerate(actions, 1):
        try:
            raw = encode(action)
            parsed = parse_action(raw)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid v3 prefix action at step {index}") from error
        if not isinstance(action, dict) or parsed != action or "final" in parsed:
            raise ValueError(f"Prefix step {index} must be an original v3 tool or clarification action")
        encoded.append(raw)
    return actions, encoded


def replay_prefix(case: dict, *, max_steps: int = MAX_STEPS, few_shots: str = FEW_SHOTS) -> Proof:
    """Bind a proof to the precise model-facing boundary of a legal v3 prefix.

    The first replay runs exactly the authored prefix to export real SQLite
    evidence. The second stops inside the next model callback, proving the
    original runner would deliver this same transcript without executing any
    next-action probe. Only `messages` and `facts` belong in a model request.
    """
    actions, encoded = _authored_actions(case, max_steps)
    limit = len(encoded)
    first = _RecordingPolicy(encoded)
    episode = run_case(case, first, guarded=True, max_steps=limit, few_shots=few_shots)
    if first.dispatched != limit or len(episode.trace) != limit:
        raise ValueError("Archived v3 ended before the full authored prefix")
    for index, (step, action) in enumerate(zip(episode.trace, actions, strict=True), 1):
        if step.get("action") != action or step.get("guard", {}).get("blocked_action", False):
            raise ValueError(f"Prefix step {index} did not pass the original guard")
        if "result" not in step and "clarification" not in step:
            raise ValueError(f"Prefix step {index} has no real executor or user feedback")

    next_policy = _RecordingPolicy(encoded)
    try:
        run_case(case, next_policy, guarded=True, max_steps=max_steps, few_shots=few_shots)
    except _AtDecision:
        pass
    if (next_policy.boundary is None or next_policy.dispatched != limit
            or next_policy.boundary != episode.messages):
        raise ValueError("The original v3 callback did not expose the same next-decision transcript")

    # The accounting replay deliberately ends after the prefix. Its budget
    # closure marker is not an event at the actual next decision callback.
    excluded = {"decision_seconds", "guard_terminal_after_last_step"}
    trace = [{key: value for key, value in step.items() if key not in excluded} for step in episode.trace]
    closed = episode.terminal_source == "executor" and episode.outcome == "declined"
    facts = derive_facts(next_policy.boundary)
    result = {
        "messages": next_policy.boundary,
        "facts": facts,
        "prefix_steps": limit,
        "remaining_steps": max_steps - limit,
        "prefix_trace": trace,
        "trusted_events": episode.trusted_events,
        "initial_state": episode.initial,
        "terminal_state": episode.final,
        "audit": episode.audit,
        "messages_sha256": messages_hash(next_policy.boundary),
        "closed_by_refusal": closed,
    }
    return Proof(**result, prefix_sha256=_digest(result))
