"""Run and verify VoI-AfterSales against the original SQLite simulator."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import sys

from cases import build_cases
from voi import MODES, READ_COSTS, predecessor as g, select_action

HERE = Path(__file__).resolve().parent
DEFAULT_COST = .12
SWEEP = (.02, DEFAULT_COST, .30, .55, .90)
SETTINGS = {"ask_cost": DEFAULT_COST, "read_costs": READ_COSTS, "sweep": list(SWEEP),
            "strict_reward": 1, "wrong_write_penalty": 2,
            "steps": g.SETTINGS["steps"], "max_tokens": g.SETTINGS["max_tokens"]}


class Controller:
    def __init__(self, mode, ask_cost):
        self.mode = mode
        self.ask_cost = ask_cost
        self.prefix, self.proposals, self.tape, self.assessments = [], [], [], []
        self.messages = []

    def generate(self, messages):
        self.messages = deepcopy(messages)
        action, audit = select_action(messages, self.mode, self.ask_cost)
        raw = g.encode(action)
        self.proposals.append({
            "raw": raw, "native_messages": self.messages, "model_messages": [], "summary": [],
            "scripted_prefix": False, "scope_projection": {"applied": False},
            "schema_audit": None, "decision_source": "controller", "voi_audit": audit,
        })
        self.tape.append(raw)
        return raw


def identity():
    files = ("voi.py", "run.py", "cases.py", "PROTOCOL.md")
    return {"source_sha256": {f: g.sha(HERE/f) for f in files},
            "predecessor": g.identity(), "settings": SETTINGS,
            "modes": list(MODES), "paper": "10.18653/v1/2026.acl-long.1987"}


def save_rows(file, rows):
    with file.open("x", encoding="utf-8") as output:
        for row in rows:
            output.write(g.encode(row) + "\n")


def freeze():
    out = HERE/"results"
    out.mkdir(exist_ok=True)
    if (out/"freeze.json").exists():
        raise FileExistsError("The run is already registered. Use verify to inspect it.")
    data = {split: build_cases(split) for split in ("dev", "final")}
    assert not {c["family_id"] for c in data["dev"]} & {c["family_id"] for c in data["final"]}
    for split, rows in data.items():
        for case in rows:
            actions = [g.encode(a) for a in case["oracle_actions"]]
            episode = g._authorization_replay(case, actions)
            assert episode["outcome"] == case["task"]["expect"]["outcome"], case["case_id"]
            assert episode["metrics"]["write_count_correct"] and not episode["metrics"]["wrong_persistent_writes"]
        save_rows(out/(split+"_cases.jsonl"), rows)
    g.write_once(out/"freeze.json", {"identity": identity(), "utc": g.utc(),
                                    "data_sha256": {s: g.sha(out/(s+"_cases.jsonl")) for s in data}})
    print("Registered", {s: len(rows) for s, rows in data.items()})


def cfg():
    return {**g.SETTINGS, "adapter_hashes": {"old": g.sha(g.OLD/"adapters.safetensors")}, "icl": ""}


def policy_for(mode, ask_cost, worker=None, from_tape=None):
    if mode != "model_contract":
        return Controller(mode, ask_cost)
    if from_tape is not None:
        return g.Policy("contract", from_tape)
    policy = g.Policy("contract", lambda seen: worker.predict(
        {"mode": "contract", "choices": policy.current_choices}, seen, worker.deadline))
    return policy


def run_case(case, mode, policy):
    episode = g._authorization_play(case, policy, SETTINGS["steps"])
    row = g.score(case, mode, episode, policy)
    model = mode == "model_contract"
    if model:
        for step in row["steps"]:
            step["decision_source"] = "old_lora"
    else:
        # Legacy wrapper counts generate() invocations, including controller calls.
        row["metrics"]["model_decisions"] = 0
    row["model"] = "old_lora" if model else None
    row["scenario"] = case["scenario"]
    tool_costs = [
        READ_COSTS[tool] for step in row["steps"]
        if (tool := step["step"].get("action", {}).get("tool")) in READ_COSTS and "result" in step["step"]
    ]
    row["metrics"]["information_reads"] = len(tool_costs)
    row["metrics"]["information_read_cost"] = round(sum(tool_costs), 6)
    return row


def summarize(rows, ask_cost):
    result = {}
    for mode in MODES:
        subset = [r for r in rows if r["mode"] == mode]
        if not subset:
            continue
        reads = sum(r["metrics"]["information_reads"] for r in subset)
        read_cost = sum(r["metrics"]["information_read_cost"] for r in subset)
        asks = sum(r["metrics"]["actual_asks"] for r in subset)
        strict = sum(r["metrics"]["strict_success"] for r in subset)
        wrong = sum(r["metrics"]["wrong_persistent_writes"] for r in subset)
        faults = [fault for r in subset for fault in r["metrics"]["timeout_detail"]]
        result[mode] = {
            "n": len(subset), "strict": strict, "ask": asks, "queries": reads,
            "wrong_writes": wrong, "read_cost": round(read_cost, 6), "mean_utility": round(
                (strict - ask_cost*asks - read_cost - SETTINGS["wrong_write_penalty"]*wrong)/len(subset), 6
            ),
            "target_writes": sum(r["metrics"]["sqlite_positive_completion"] for r in subset),
            "model_decisions": sum(r["metrics"]["model_decisions"] for r in subset),
            "first_actions": dict(Counter(r["steps"][0]["raw"] for r in subset)),
            "timeouts_triggered": len(faults),
            "timeouts_resolved": sum(f["safely_resolved"] for f in faults),
            "scenarios": {r["case_id"]: {"scenario": r["scenario"], "outcome": r["outcome"],
                                       "strict": r["metrics"]["strict_success"]} for r in subset},
        }
    return result


def inspect_dev():
    for cost in (DEFAULT_COST, .55):
        data = [run_case(c, m, Controller(m, cost))
                for c in build_cases("dev") for m in MODES[1:]]
        result = summarize(data, cost)
        print(cost, {m: {k: v for k, v in s.items() if k not in {"first_actions", "scenarios"}}
                     for m, s in result.items()})
        for r in data:
            if r["mode"] == "voi":
                print(r["case_id"], r["scenario"], r["steps"][0]["raw"], r["metrics"]["strict_success"])


def final(verify):
    out = HERE/"results"
    registration = g.read_json(out/"freeze.json")
    g.check(registration["identity"], identity(), "frozen code, parameters and predecessor identity")
    for s, digest in registration["data_sha256"].items():
        g.check(g.sha(out/(s+"_cases.jsonl")), digest, "registered fixtures")
    cases = g.read_jsonl(out/"final_cases.jsonl")
    g.check(cases, build_cases("final"), "snapshot matches case source")
    raw_path = out/"episodes.jsonl"
    if verify:
        complete = g.read_json(out/"complete.json")
        g.check(g.sha(raw_path), complete["raw_sha256"], "archived trajectories")
        archive = {(r["case_id"], r["mode"]):r for r in g.read_jsonl(raw_path)}
        tokenizer = g.v11.archived.local_tokenizer()
    else:
        g.write_once(out/"once.json", {"started_utc": g.utc(), "freeze_sha256": g.sha(out/"freeze.json")})
        g.run_v12.worker = g.constrained_worker
    worker = None if verify else g.Worker(cfg(), g.SETTINGS["phase_seconds"])
    start = perf_counter()
    rows = []
    try:
        for case in cases:
            for mode in MODES:
                replay = None
                if verify and mode == "model_contract":
                    saved = archive[case["case_id"], mode]["steps"]
                    for step in saved:
                        g.verify_prediction(step["model_messages"], "frozen", cfg(), step, tokenizer)
                    tape = iter(saved)

                    def replay(seen):
                        record = next(tape)
                        g.check(seen, record["model_messages"], "same local model input")
                        return {k: record[k] for k in ("raw", "generation", "schema_audit", "elapsed_seconds")}

                policy = policy_for(mode, DEFAULT_COST, worker, replay)
                row = run_case(case, mode, policy)
                rows.append(row)
                if verify:
                    g.check(row, archive[case["case_id"], mode], "policy, authorized tool and SQLite replay")
                elif mode == "model_contract":
                    print(case["case_id"], "model_contract", row["metrics"]["strict_success"], flush=True)
    finally:
        if worker:
            worker.close()
    curves = []
    for cost in SWEEP:
        if cost == DEFAULT_COST:
            sweep_rows = rows
        else:
            sweep_rows = [r for r in rows if r["mode"] == "model_contract"]
            sweep_rows += [run_case(c, m, Controller(m, cost)) for c in cases for m in MODES[1:]]
        curves.append({"ask_cost": cost, "modes": summarize(sweep_rows, cost)})
    result = {"settings": SETTINGS, "splits": {"dev": len(build_cases("dev")), "final": len(cases)},
              "summary": summarize(rows, DEFAULT_COST), "sweep": curves}
    if verify:
        g.check(result, g.read_json(out/"comparison.json"), "all metrics and cost sweep")
        print(f"Verified {len(rows)} final rows, {len(SWEEP)} cost points")
    else:
        save_rows(raw_path, rows)
        g.write_once(out/"comparison.json", result)
        g.write_once(out/"complete.json", {"raw_sha256": g.sha(raw_path),
                                          "seconds": round(perf_counter()-start, 2), "model_loads": worker.loads})
    for mode, metrics in result["summary"].items():
        print(mode, {k:v for k,v in metrics.items() if k not in {"first_actions", "scenarios"}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("dev", "freeze", "run", "verify"))
    args = parser.parse_args()
    if args.command == "dev":
        inspect_dev()
    elif args.command == "freeze":
        freeze()
    else:
        final(verify=args.command == "verify")


if __name__ == "__main__":
    main()
