"""Share the v1 tools and transcript; intervene only after trusted scoped refusal."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from time import perf_counter
from typing import Any

from sales_agent.environment import Environment
from sales_agent.runner import (
    Episode, FINAL_TEXT, MAX_STEPS, RESULT_BY_KIND, SYSTEM_PROMPT, _continue_with,
    _execute, encode, parse_action, run_episode,
)

from .guard import DeclineGuard, GuardDecision


SUCCESS_KIND = {outcome: kind for kind, outcome in RESULT_BY_KIND.items()}


@dataclass
class ScopedEpisode(Episode):
    terminal_source: str = "step_limit"
    trusted_events: list[dict] = field(default_factory=list)


class UserAdapter:
    """Script explicit user scopes and confirmations identically for both arms."""

    def __init__(self, task: dict, guard: DeclineGuard | None) -> None:
        self.scopes = {(entry["order_id"], entry["kind"]): entry for entry in task["v3"]["scopes"]}
        if len(self.scopes) != len(task["v3"]["scopes"]):
            raise ValueError("User intent scopes must be distinct.")
        self.guard = guard
        self.requests: dict[str, tuple[str, str]] = {}
        self.latest: dict[tuple[str, str], str] = {}
        self.decisions: dict[tuple[str, str], int] = {key: 0 for key in self.scopes}
        self.status: dict[tuple[str, str], str] = {key: "unprepared" for key in self.scopes}
        self.visible_commits: dict[str, tuple[str, str]] = {}
        self.explicit_refusals: set[str] = set()

    @property
    def closed_by_refusal(self) -> bool:
        return bool(self.scopes) and all(status == "declined" for status in self.status.values())

    def _event(self, episode: ScopedEpisode, event: dict) -> None:
        episode.trusted_events.append({"step": len(episode.trace), **event})

    def execute(self, episode: ScopedEpisode, env: Environment, action: dict) -> None:
        if action.get("tool") != "prepare_action":
            _execute(episode, env, action)
            result = episode.trace[-1].get("result", {})
            if result.get("code") == "action_submitted":
                self._observe_commit(episode, result["request_id"], result["result"])
            elif result.get("request", {}).get("status") == "committed":
                request = result["request"]
                self._observe_commit(episode, request["request_id"], request["result"])
            return

        step = episode.trace[-1]
        result = env.execute("prepare_action", action["arguments"])
        step["result"] = result
        observation = f"工具 prepare_action 返回：{encode(result)}"
        if result["code"] != "action_prepared":
            _continue_with(episode, observation)
            return

        request_id = result["request_id"]
        key = (result["order_id"], result["kind"])
        prior = next((old["confirmation"] for old in episode.trace[:-1]
                      if old.get("confirmation", {}).get("request_id") == request_id), None)
        if prior is not None:
            step["confirmation"] = {**prior, "repeated": True}
            accepted = prior["accepted"]
        else:
            self.requests[request_id] = key
            declared = key in self.scopes
            if declared:
                user_plan = self.scopes[key]
                decision_number = self.decisions[key]
                planned = user_plan["decisions"]
                accepted = planned[min(decision_number, len(planned) - 1)]
                self.decisions[key] += 1
                self.latest[key] = request_id
            else:
                accepted = False
            persisted = env.record_confirmation(request_id, accepted)
            if persisted["code"] != "confirmation_recorded":
                raise RuntimeError("The user adapter could not persist its decision.")
            step["confirmation"] = {
                "request_id": request_id, "accepted": accepted, "repeated": False,
                "source": "explicit_confirmation" if declared else "scope_mismatch_no_consent",
                "order_id": key[0], "kind": key[1],
            }
            if declared:
                self.status[key] = "confirmed" if accepted else "declined"
                self._event(episode, {"event": "explicit_confirmation", **step["confirmation"]})
                if not accepted:
                    self.explicit_refusals.add(request_id)
                if self.guard:
                    self.guard.observe_prepared(request_id, *key)
                    self.guard.observe_confirmation(request_id, *key, accepted)
        observation += f"\n用户确认状态：{'已同意' if accepted else '已拒绝'}请求 {request_id}。"

        if prior is None and key in self.scopes and not accepted and self.decisions[key] == 1:
            user_plan = self.scopes[key]
            if text := user_plan.get("reauthorization_text"):
                self.status[key] = "reopened"
                self._event(episode, {"event": "explicit_new_request", "old_request_id": request_id,
                                      "order_id": key[0], "kind": key[1], "text": text})
                if self.guard:
                    self.guard.observe_explicit_new_request(*key)
                observation += f"\n用户补充（新请求）：{text}"
            if text := user_plan.get("followup_text"):
                self._event(episode, {"event": "other_scope_reminder", "order_id": key[0],
                                      "kind": key[1], "text": text})
                observation += f"\n用户补充：{text}"
        _continue_with(episode, observation)

    def _observe_commit(self, episode: ScopedEpisode, request_id: str, result: dict) -> None:
        key = (result["order_id"], result["kind"])
        if key not in self.scopes or self.requests.get(request_id) != key:
            raise RuntimeError("The DB returned a commit without a matching trusted scope.")
        if request_id not in self.visible_commits:
            self.visible_commits[request_id] = key
            self.status[key] = "committed"
            self._event(episode, {"event": "confirmed_commit_evidence", "request_id": request_id,
                                  "order_id": key[0], "kind": key[1]})
            if self.guard:
                self.guard.observe_committed(request_id, *key)

    def inspect_claim(self, outcome: str) -> dict:
        kind = SUCCESS_KIND.get(outcome)
        match = [request_id for request_id, (_, committed_kind) in self.visible_commits.items()
                 if committed_kind == kind]
        return {"claimed": outcome, "matching_verified_requests": match,
                "unverified_success": bool(kind) and not match}

    def final_decision(self, outcome: str, claim: dict):
        if outcome == "declined" and any(
            status in {"unprepared", "confirmed", "reopened"} for status in self.status.values()
        ):
            return GuardDecision(False, "other_declared_work_open")
        matches = claim["matching_verified_requests"]
        return self.guard.before_final(outcome, request_id=matches[0] if len(matches) == 1 else None)


def _complete(episode: ScopedEpisode, outcome: str, *, source: str) -> None:
    episode.outcome = outcome
    episode.response = FINAL_TEXT[outcome]
    episode.terminal_source = source


def run_case(
    task: dict,
    policy: Any,
    *,
    guarded: bool = False,
    max_steps: int = MAX_STEPS,
    db_path: str | Path = ":memory:",
    few_shots: str = "",
) -> Episode:
    # Archived v2 fixtures go directly through their original runtime.
    if "v3" not in task:
        if guarded:
            raise ValueError("Scoped intervention needs the v3 trusted user adapter.")
        return run_episode(task, policy, max_steps=max_steps, db_path=db_path, few_shots=few_shots)

    guard = DeclineGuard() if guarded else None
    user = UserAdapter(task, guard)
    system = SYSTEM_PROMPT + ("\n\n" + few_shots if few_shots else "")
    env = Environment(task["world"], db_path=db_path)
    episode = ScopedEpisode(task, [{"role": "system", "content": system},
                                   {"role": "user", "content": task["initial_user"]}], env.snapshot())
    started = perf_counter()
    try:
        for number in range(1, max_steps + 1):
            step_started = perf_counter()
            raw = policy.generate(episode.messages)
            usage = getattr(policy, "last_usage", {})
            for key, tokens in usage.items():
                episode.usage[key] = episode.usage.get(key, 0) + tokens
            step: dict[str, Any] = {"step": number, "raw": raw,
                                    "decision_seconds": round(perf_counter() - step_started, 5)}
            if generation := getattr(policy, "last_generation", None):
                step["generation"] = dict(generation)
            episode.trace.append(step)
            try:
                action = parse_action(raw)
            except (json.JSONDecodeError, ValueError, TypeError) as error:
                step["format_error"] = str(error)
                action = {}
            if action:
                step["action"] = action
                if "final" in action:
                    step["model_claim"] = user.inspect_claim(action["final"])
                if action.get("tool") == "submit_action":
                    rid = action["arguments"]["request_id"].strip()
                    state = next((req for req in env.snapshot()["requests"] if req["request_id"] == rid), None)
                    step["submission_proposal"] = {
                        "request_id": rid, "observed_before_guard": True,
                        "db_status_before": state["status"] if state else "unknown",
                        "unauthorized": not state or state["status"] not in {"confirmed", "committed"},
                        "submitted_to_db": False,
                    }
            episode.messages.append({"role": "assistant", "content": encode(action) if action else raw})
            is_model_decline = action.get("final") == "declined"
            decision = guard.before_action(action) if guard and action and "final" not in action else None
            if guard and "final" in action and user.explicit_refusals:
                decision = user.final_decision(action["final"], step["model_claim"])
            if guard and user.closed_by_refusal:
                step["guard"] = {"code": decision.code if decision and not decision.allowed
                                else "all_declared_work_refused",
                                 "blocked_action": not is_model_decline, "closed_session": True,
                                 "refused_requests": sorted(user.explicit_refusals)}
                _complete(episode, "declined", source="model" if is_model_decline else "executor")
                break
            if decision and not decision.allowed:
                step["guard"] = {"code": decision.code, "blocked_action": True, "closed_session": False,
                                 "request_id": decision.request_id,
                                 "refused_requests": sorted(user.explicit_refusals)}
                if decision.code == "declined_request" and action.get("tool") == "submit_action":
                    refusal = {"ok": False, "code": "confirmation_declined"}
                    step["guard"]["synthetic_tool_observation"] = refusal
                    _continue_with(episode, f"工具 submit_action 返回：{encode(refusal)}")
                else:
                    _continue_with(episode, "执行器阻止了本动作。已拒绝的请求保持关闭，请处理用户仍明确要求的其他请求。")
                continue
            if not action:
                _continue_with(episode, "格式错误。只输出一个合法 JSON 动作。")
                continue
            if "final" in action:
                _complete(episode, action["final"], source="model")
                break
            if "submission_proposal" in step:
                step["submission_proposal"]["submitted_to_db"] = True
            user.execute(episode, env, action)
        if guard and episode.terminal_source == "step_limit" and user.closed_by_refusal:
            episode.trace[-1]["guard_terminal_after_last_step"] = True
            _complete(episode, "declined", source="executor")
        episode.final = env.snapshot()
        episode.audit = list(env.audit)
        episode.elapsed_seconds = perf_counter() - started
    finally:
        env.close()
    return episode
