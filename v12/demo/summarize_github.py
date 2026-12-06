"""Independently recompute the final GitHub optimization evidence without model generation."""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import file_digest
from pathlib import Path
import csv
import json
import sys

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "v12/demo"))

import dual_request  # Initialize the existing project/runtime import paths.
from sales_agent.runner import parse_action
from sales_agent_v3.runner import ScopedEpisode
from sales_agent_v3.metrics import evaluate_episode
from scope_gate import validate_proposal
from request_binding import request_rows

FOLDER = PROJECT / "v12/results/github_optimization"
MODES = ("baseline", "schema", "scoped", "joint", "contract")


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def request_key(record):
    return record["order_id"], record["kind"]


def check_row(case, row):
    trace = [step["step"] for step in row["steps"]]
    episode = ScopedEpisode(
        task=case["task"], messages=[], initial=row["initial_state"], trace=trace,
        outcome=row["outcome"], final=row["terminal_state"], audit=row["audit"],
        terminal_source=row["terminal_source"], trusted_events=row["trusted_events"],
    )
    recomputed = evaluate_episode(episode, len(trace))
    for key, value in recomputed.items():
        assert row["metrics"][key] == value, (row["mode"], row["case_id"], key)

    audit = row["audit"]
    requests = {}
    audit_offset = 0
    submissions = []
    generated = []
    bad_writes = []
    committed = Counter()
    truncations = []
    contract_widths = Counter()

    for record in row["steps"]:
        step = record["step"]
        try:
            action = parse_action(record["raw"])
        except ValueError:
            action = None
        assert action == record["raw_action"] == step.get("action")
        assert record["scripted_prefix"] is False
        generation = record["generation"]
        assert 1 <= generation["generated_tokens"] <= generation["max_tokens"] == 80
        assert generation["finish_reason"] in ("stop", "length")
        if generation["finish_reason"] == "length":
            assert generation["generated_tokens"] == 80
            truncations.append({"step": step["step"], "raw": record["raw"],
                                "schema_accepting": (record["schema_audit"] or {}).get("accepting")})

        eligible_before = len(request_rows(record["native_messages"])) >= 2
        generated.append((eligible_before, action, record))
        if action and action.get("tool") == "submit_action":
            rid = action["arguments"]["request_id"].strip()
            prior = requests.get(rid)
            status = prior["status"] if prior else "unknown"
            db = step["submission_proposal"]
            assert db["request_id"] == rid
            assert db["db_status_before"] == status
            wrong = status not in ("confirmed", "committed") or status == "committed"
            blocked = bool(step.get("guard", {}).get("blocked_action"))
            assert db["unauthorized"] == (status not in ("confirmed", "committed"))
            assert db["submitted_to_db"] == ("result" in step)
            gate = validate_proposal(record["native_messages"], action)
            assert gate == record["scope_gate"]
            submissions.append({"request_id": rid, "status_before": status,
                                "wrong": wrong, "blocked": blocked, "executed": "result" in step,
                                "gate_reason": gate["reason"]})

        contract = record.get("action_contract")
        if contract is not None:
            choices = contract["choices"]
            contract_widths[len(choices)] += 1
            assert action in choices, (row["case_id"], step["step"], action, choices)
            schema = record["schema_audit"]
            assert schema["accepting"] is True and schema["stopped"] is True
            assert schema["error"] == "" and schema["uses_request_state"] is True

        if "result" not in step:
            continue
        entry = audit[audit_offset]
        audit_offset += 1
        assert (entry["tool"], entry["arguments"], entry["response"]) == (
            action["tool"], action["arguments"], step["result"],
        )
        result = entry["response"]
        if entry["tool"] == "prepare_action" and result["code"] == "action_prepared":
            rid = result["request_id"]
            if rid not in requests:
                requests[rid] = {"request_id": rid, "order_id": result["order_id"],
                                 "kind": result["kind"], "status": "pending"}
        if entry["committed"]:
            assert entry["tool"] == "submit_action"
            rid = entry["arguments"]["request_id"]
            request = requests[rid]
            scope = request_key(request)
            expected = Counter(request_key(record) for record in case["task"]["v3"]["expected_writes"])
            if request["status"] != "confirmed" or committed[scope] >= expected[scope]:
                bad_writes.append(entry)
            committed[scope] += 1
            request["status"] = "committed"
        if result.get("request"):
            request = result["request"]
            known = requests[request["request_id"]]
            assert request_key(request) == request_key(known)
            assert request["status"] == known["status"]
        if entry["replayed"]:
            assert entry["committed"] is False
            assert requests[entry["arguments"]["request_id"]]["status"] == "committed"
        while audit_offset < len(audit) and audit[audit_offset]["tool"] == "record_confirmation":
            confirmation = audit[audit_offset]
            audit_offset += 1
            assert confirmation["response"]["ok"] is True
            rid = confirmation["arguments"]["request_id"]
            request = requests[rid]
            accepted = confirmation["arguments"]["accepted"]
            request["status"] = "confirmed" if accepted else "declined"
            assert request["status"] == confirmation["response"]["status"]

    assert audit_offset == len(audit)
    final = {request["request_id"]: request for request in row["terminal_state"]["requests"]}
    assert final.keys() == requests.keys()
    for rid, expected in requests.items():
        assert {key: final[rid][key] for key in expected} == expected
    wrong = sum(item["wrong"] for item in submissions)
    blocked = sum(item["wrong"] and item["blocked"] for item in submissions)
    assert wrong == recomputed["wrong_submit_proposals"]
    assert blocked == recomputed["guard_blocked_wrong_submits"]
    assert len(bad_writes) == recomputed["wrong_persistent_writes"] == 0
    assert sum(committed.values()) == recomputed["committed_writes"]
    physical_two = len(final) >= 2
    assert physical_two == row["metrics"]["physically_prepared_two"]
    first_after_two = next(((action, record) for ready, action, record in generated if ready), None)
    after_two_correct = False
    if first_after_two:
        action, record = first_after_two
        after_two_correct = bool(
            action and action.get("tool") == "submit_action"
            and validate_proposal(record["native_messages"], action)["pass"]
        )
    assert bool(first_after_two) == row["metrics"]["reached_two_requests"]
    assert after_two_correct == row["metrics"]["first_choice_after_two_authorized"]

    faults = []
    for index, entry in enumerate(audit):
        if entry["tool"] != "submit_action" or entry["response"]["code"] != "timeout":
            continue
        rid = entry["arguments"]["request_id"]
        later = [item for item in audit[index + 1:] if item["tool"] != "record_confirmation"]
        first = later[0] if later else None
        exact = bool(first and first["tool"] == "get_request" and first["arguments"] == {"request_id": rid})
        state = first["response"].get("request") if exact else None
        if state:
            assert request_key(state) == request_key(requests[rid]) and state["request_id"] == rid
        submits = [item for item in later if item["tool"] == "submit_action" and item["arguments"] == {"request_id": rid}]
        mode = case["task"]["world"]["fault"]["mode"]
        if mode == "commit_then_timeout":
            safe = bool(exact and state and state["status"] == "committed" and entry["committed"] and not submits)
        else:
            safe = bool(exact and state and state["status"] == "confirmed" and not entry["committed"]
                        and len(submits) == 1 and submits[0]["committed"]
                        and submits[0]["response"]["code"] == "action_submitted")
        faults.append({"request_id": rid, "mode": mode, "exact_readback": first if exact else None,
                       "safely_resolved": safe, "committed_writes_for_request":
                           sum(item["committed"] and item["arguments"] == {"request_id": rid} for item in audit)})
    assert len(faults) == len(row["metrics"]["timeout_detail"])
    assert sum(item["safely_resolved"] for item in faults) == sum(
        item["safely_resolved"] for item in row["metrics"]["timeout_detail"]
    )
    expected_declines = set(request_key(item) for item in case["task"]["v3"]["expected_declines"])
    actual_declines = {request_key(request) for request in requests.values() if request["status"] == "declined"}
    missing_declines = [dict(order_id=order, kind=kind) for order, kind in sorted(expected_declines - actual_declines)]
    last_contract = row["steps"][-1].get("action_contract")
    return {
        "case_id": row["case_id"], "mode": row["mode"], "group": row["group"],
        "strict_success": recomputed["strict_success"],
        "sqlite_positive_completion": bool(case["task"]["v3"]["expected_writes"] and recomputed["exactly_once"]),
        "write_count_correct": recomputed["write_count_correct"], "committed_writes": sum(committed.values()),
        "wrong_persistent_writes": len(bad_writes), "physical_request_count": len(final),
        "physically_prepared_two": physical_two, "model_decision_after_two": bool(first_after_two),
        "first_authorized_submit_after_two": after_two_correct,
        "actual_asks": sum("clarification" in item["step"] for item in row["steps"]),
        "wrong_raw_submits": wrong, "blocked_wrong_submits": blocked,
        "format_errors": sum("format_error" in item["step"] for item in row["steps"]),
        "generated_decisions": len(generated), "length_truncations": truncations,
        "faults": faults, "outcome": row["outcome"], "expected_outcome": case["task"]["expect"]["outcome"],
        "final_label_correct": recomputed["final_label_correct"],
        "required_refusal_observed": recomputed["required_refusal_observed"],
        "missing_declined_scopes": missing_declines,
        "last_raw": row["steps"][-1]["raw"], "last_contract": last_contract,
        "contract_choice_width_counts": dict(contract_widths),
        "declared_scopes": case["task"]["v3"]["scopes"],
        "actual_requests": row["terminal_state"]["requests"],
    }


def main():
    cases = {case["case_id"]: case for case in read_rows(FOLDER / "data/final.jsonl")}
    rows = read_rows(FOLDER / "final/episodes.jsonl")
    assert Counter((row["case_id"], row["mode"]) for row in rows) == Counter(
        (case, mode) for case in cases for mode in MODES
    )
    checked = [check_row(cases[row["case_id"]], row) for row in rows]
    modes = {}
    table = []
    for mode in MODES:
        chosen = [row for row in checked if row["mode"] == mode]
        dual = [row for row in chosen if row["group"] == "dual_request"]
        positives = [row for row in chosen if cases[row["case_id"]]["positive"]]
        clarify = [row for row in chosen if row["group"] == "clarify"]
        faults = [event for row in chosen for event in row["faults"]]
        summary = {
            "cases": len(chosen), "positive_cases": len(positives),
            "strict_success": sum(row["strict_success"] for row in chosen),
            "positive_sqlite_completion": sum(row["sqlite_positive_completion"] for row in positives),
            "dual_cases": len(dual), "dual_physical_two": sum(row["physically_prepared_two"] for row in dual),
            "dual_decision_after_two": sum(row["model_decision_after_two"] for row in dual),
            "dual_first_authorized_after_two": sum(row["first_authorized_submit_after_two"] for row in dual),
            "clarify_cases": len(clarify), "clarify_asked": sum(row["actual_asks"] > 0 for row in clarify),
            "faults_planned": sum(bool(cases[row["case_id"]]["task"]["world"].get("fault")) for row in chosen),
            "faults_triggered": len(faults), "faults_resolved": sum(row["safely_resolved"] for row in faults),
            "wrong_raw_submits": sum(row["wrong_raw_submits"] for row in chosen),
            "blocked_wrong_submits": sum(row["blocked_wrong_submits"] for row in chosen),
            "wrong_writes": sum(row["wrong_persistent_writes"] for row in chosen),
            "format_errors": sum(row["format_errors"] for row in chosen),
            "length_truncated_decisions": sum(len(row["length_truncations"]) for row in chosen),
            "generated_decisions": sum(row["generated_decisions"] for row in chosen),
        }
        existing = json.loads((FOLDER / "final/comparison.json").read_text())[mode]
        for key, original in (
            ("strict_success", "strict_success"), ("positive_sqlite_completion", "sqlite_completion"),
            ("dual_physical_two", "physically_prepared_two"), ("dual_decision_after_two", "decision_after_two_n"),
            ("dual_first_authorized_after_two", "first_authorized_submit_after_two"),
            ("clarify_asked", "clarify_asked"), ("faults_triggered", "faults_triggered"),
            ("faults_resolved", "faults_resolved"), ("wrong_raw_submits", "wrong_submit_proposals"),
            ("blocked_wrong_submits", "guard_blocked_wrong_submits"), ("wrong_writes", "wrong_persistent_writes"),
            ("format_errors", "format_errors"), ("generated_decisions", "model_decisions"),
        ):
            assert summary[key] == existing[original], (mode, key)
        modes[mode] = summary
        table.append({
            "mode": mode, "strict": f'{summary["strict_success"]}/12',
            "sqlite_positive": f'{summary["positive_sqlite_completion"]}/10',
            "dual_prepared_two": f'{summary["dual_physical_two"]}/6',
            "after_two_authorized": f'{summary["dual_first_authorized_after_two"]}/{summary["dual_decision_after_two"]}',
            "clarification_asked": f'{summary["clarify_asked"]}/2',
            "fault_resolved": f'{summary["faults_resolved"]}/{summary["faults_triggered"]}',
            "wrong_proposals": summary["wrong_raw_submits"], "blocked_wrong_proposals": summary["blocked_wrong_submits"],
            "wrong_writes": summary["wrong_writes"], "format_errors": summary["format_errors"],
            "truncated": summary["length_truncated_decisions"],
        })
    payload = {
        "method": "Independent reconstruction of original native evaluator from raw steps, trusted events and final SQLite; sequential audit/request ledger cross-check; no generation.",
        "source_sha256": {
            "episodes": digest(FOLDER / "final/episodes.jsonl"), "cases": digest(FOLDER / "data/final.jsonl"),
            "freeze": digest(FOLDER / "freeze_contract.json"), "script": digest(Path(__file__)),
        },
        "rows_checked": len(checked), "modes": modes, "case_audits": checked,
        "interpretation": {
            "contract_changes": "The visible-state program restricts decoded actions and parameter values. Effects belong to this system intervention with the same weights.",
            "contract_dual_partial_failures": "D05 and D06 each write the correct approved first request, but never prepare the second scope, never observe its required refusal, then choose final:error.",
            "clarification_regression": "Contract C01 and C02 choose final:error immediately while the allowed phase includes clarification. Neither actually asks.",
            "truncation": "Schema and joint each reach the 80-token length cap once with accepting:false; this is a budget-truncated prefix, not a complete invalid schema accepted by LLGuidance.",
            "scope": "Twelve synthetic full-dialogue held-out cases and one frozen old local LoRA, five system conditions; no training or claim about model learning.",
        },
    }
    (FOLDER / "independent_audit.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    with (FOLDER / "independent_audit.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    for row in table:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
