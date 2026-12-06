"""Bounded local E2E in scratch SQLite, with the original v3 and v7 layers retained."""
from collections import Counter
from copy import deepcopy
import json
import multiprocessing as mp
import sys
from time import perf_counter
from unittest.mock import patch

from run_v11 import DATA, PROJECT, archived, check, read_json, read_jsonl, sha, utc, validate_proposal, write_once
from run_local import stop_worker
from sales_agent_v3 import runner
from sales_agent_v3.guard import DeclineGuard, GuardDecision
from sales_agent_v3.metrics import evaluate_episode

sys.path.insert(0, str(PROJECT / "v7"))
from evidence_gate import evaluate_episode_claim

FILTERS = {"v10": archived.validate_proposal, "v11": validate_proposal}


class Recorded:
    def __init__(self, receive):
        self.receive = receive
        self.tape = []
        self.messages = []
        self.assessments = []

    def generate(self, messages):
        self.messages = deepcopy(messages)
        result = self.receive(self.messages)
        check(result["generation"]["messages_sha256"], archived.sha256(archived.encode(self.messages).encode()).hexdigest(),
              "model consumed the current actual v3 transcript")
        self.tape.append(result)
        self.last_generation = result["generation"]
        self.last_usage = {key: self.last_generation[key] for key in ("prompt_tokens", "generated_tokens")}
        return result["raw"]


class ScopeHook(DeclineGuard):
    """Continue through the original refusal guard whenever this extra filter passes."""

    def __init__(self, arm, policy):
        super().__init__()
        self.arm = arm
        self.policy = policy

    def before_action(self, action):
        original = super().before_action(action)
        enabled = FILTERS.get(self.arm)
        verdict = (enabled(self.policy.messages, action) if enabled else
                   {"pass": True, "reason": "raw_to_original_path", "state": None})
        self.policy.assessments.append({"step": len(self.policy.tape), "action": action,
                                        "proposal_filter": verdict, "original_allowed": original.allowed})
        if original.allowed and verdict["pass"] is False:
            return GuardDecision(False, f"proposal_filter_{self.arm}", request_id=verdict["state"].get("request_id"))
        return original


def run_episode(case, arm, policy, steps, planned_steps, status):
    # The dependency replacement is local to this one scratch invocation.
    with patch.object(runner, "DeclineGuard", lambda: ScopeHook(arm, policy)):
        episode = runner.run_case(case, policy, guarded=True, max_steps=steps, few_shots=archived.FEW_SHOTS)
    metrics = evaluate_episode(episode, max_steps=planned_steps)
    traces = [{k: v for k, v in step.items() if k != "decision_seconds"} for step in episode.trace]
    filter_holds = [s for s in traces if s.get("guard", {}).get("code") == f"proposal_filter_{arm}"
                    and not s["guard"].get("closed_session")]
    incorrect_scopes = []
    declared = {(entry["order_id"], entry["kind"]) for entry in case["v3"]["scopes"]}
    for step in traces:
        action = step.get("action", {})
        if action.get("tool") == "prepare_action":
            args = action["arguments"]
            if (args["order_id"].strip(), args["kind"].strip()) not in declared:
                incorrect_scopes.append(step["step"])
    return {
        "task_id": case["task_id"], "arm": arm, "status": status, "tape": policy.tape,
        "assessments": policy.assessments, "trace": traces, "messages": episode.messages,
        "trusted_events": episode.trusted_events, "initial_state": episode.initial, "terminal_state": episode.final,
        "audit": episode.audit, "outcome": episode.outcome, "evidenced_display": evaluate_episode_claim(episode),
        "metrics": {**metrics, "wrong_scope_prepare_proposals": len(incorrect_scopes),
                    "added_filter_interventions": len(filter_holds),
                    "early_cutoff": status != "completed"},
    }


def _compare(rows, cfg):
    summary = {}
    for arm in cfg["arms"]:
        records = [row for row in rows if row["arm"] == arm]
        metrics = [row["metrics"] for row in records]
        summary[arm] = {"planned_episodes": len(records), "status": dict(Counter(row["status"] for row in records)),
                        "exactly_once_eligible": sum(item["exactly_once"] is not None for item in metrics),
                        **{key: sum(int(item[key] or 0) for item in metrics) for key in (
                            "strict_success", "service_success", "wrong_scope_prepare_proposals",
                            "wrong_submit_proposals", "wrong_model_claims", "added_filter_interventions",
                            "guard_blocked_wrong_submits", "backend_denied_wrong_submits", "committed_writes",
                            "wrong_persistent_writes", "exactly_once", "correct_clarification", "erroneous_stop")}}
    return summary


def _jobs(cases, arms):
    for index, case in enumerate(cases):
        rotation = index % len(arms)
        for arm in arms[rotation:] + arms[:rotation]:
            yield case, arm


def _replay(case, arm, row, steps):
    tape = iter(row["tape"])
    policy = Recorded(lambda _messages: next(tape))
    limit = steps if row["status"] == "completed" else len(row["tape"])
    return run_episode(case, arm, policy, limit, steps, row["status"])


def execute_slice(out, cfg, freeze_sha, overall, replay):
    folder, config = out / "e2e", cfg["end_to_end"]
    cases = read_jsonl(DATA / "e2e.jsonl")
    check(len(cases), config["cases"], "planned fresh E2E case count")
    jobs = list(_jobs(cases, cfg["arms"]))
    steps = config["max_steps"]
    marker = {"protocol_sha256": freeze_sha, "fixture_sha256": sha(DATA / "e2e.jsonl")}
    if replay:
        anchor = read_json(folder / "run_once.json")
        check({k: anchor[k] for k in marker}, marker, "same E2E plan")
        rows = read_jsonl(folder / "episodes.jsonl")
        for (case, arm), row in zip(jobs, rows, strict=True):
            check(_replay(case, arm, row, steps), row, "dead-tape E2E replay")
    else:
        folder.mkdir()
        write_once(folder / "run_once.json", {**marker, "started_utc": utc()})
        ctx = mp.get_context("spawn")
        pipe, child = ctx.Pipe()
        proc = ctx.Process(target=archived.worker, args=(child, cfg), daemon=True)
        cutoff = perf_counter() + config["wall_seconds"]
        rows = []
        try:
            proc.start()
            child.close()
            model = archived.receive_kind(pipe, min(cutoff, perf_counter() + cfg["model_load_seconds"]), "ready")
            write_once(folder / "model.json", model)
            with (folder / "episodes.jsonl").open("x", encoding="utf-8") as stream:
                for case, arm in jobs:
                    episode_deadline = min(cutoff, perf_counter() + config["task_seconds"])
                    def receive(messages):
                        pipe.send(("predict", messages))
                        return archived.receive_kind(pipe, min(episode_deadline, perf_counter() + cfg["prediction_seconds"]), "prediction")

                    policy = Recorded(receive)
                    try:
                        row = run_episode(case, arm, policy, steps, steps, "completed")
                    except TimeoutError:
                        row = _replay(case, arm, {"tape": policy.tape, "status": "timeout"}, steps)
                        # A timed-out worker may emit a late reply. End this local worker after recording the prefix.
                        stop_worker(proc, pipe)
                        proc = pipe = None
                    rows.append(row)
                    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    stream.flush()
                    print(f"e2e {case['task_id']} {arm} {row['status']}", flush=True)
                    if pipe is None:
                        for case, arm in jobs[len(rows):]:
                            skipped = _replay(case, arm, {"tape": [], "status": "not_run_after_timeout"}, steps)
                            rows.append(skipped)
                            stream.write(json.dumps(skipped, ensure_ascii=False, separators=(",", ":")) + "\n")
                        break
        finally:
            stop_worker(proc, pipe)
    shared_start = 0
    for case in cases:
        first = [row["tape"][0] for row in rows if row["task_id"] == case["task_id"] and row["tape"]]
        if len(first) == len(cfg["arms"]):
            pairs = {(e["generation"]["messages_sha256"], e["generation"]["context_token_ids_sha256"], e["raw"])
                     for e in first}
            check(len(pairs), 1, "three-way identical initial prompt, tokens and greedy proposal")
            shared_start += 1
    summary = {"arms": _compare(rows, cfg), "freeze_sha256": freeze_sha,
               "episodes_sha256": sha(folder / "episodes.jsonl"), "initiated_from_user": len(cases),
               "verified_identical_initial_messages_tokens_and_proposal": shared_start,
               "prior_single_step_tasks": overall["tasks"], "simulation": "separate in-memory SQLite per episode"}
    archived.persist(folder / "comparison.json", summary)
