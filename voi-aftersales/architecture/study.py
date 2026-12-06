"""Compare the paper-first architecture to the prior pilot and a fixed-priority policy."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import sys

from decision import choose
from aftersales import build_problem

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import architecture_cases
from cases import build_cases
import run as pilot
from run import g

MODES = ("paper", "fixed_read", "prototype")
OUT = HERE/"results"
COST_POINTS = (.02, .12, .30, .55, .90)


class Policy:
    def __init__(self, mode, ask_cost):
        self.mode = mode
        self.ask_cost = ask_cost
        self.prefix, self.proposals, self.tape, self.assessments = [], [], [], []
        self.messages = []

    def generate(self, messages):
        self.messages = deepcopy(messages)
        problem, context = build_problem(self.messages, self.ask_cost)
        action, decision = choose(problem)
        if self.mode == "fixed_read" and problem.information:
            probe = next((p for p in problem.information if "tool" in p.action), problem.information[0])
            action = probe.action
            decision.update(selection="fixed_priority", action=action)
        raw = g.encode(action)
        self.tape.append(raw)
        self.proposals.append({"raw": raw, "native_messages": self.messages, "model_messages": [],
                               "summary": [], "scripted_prefix": False,
                               "scope_projection": {"applied": False}, "schema_audit": None,
                               "decision_source": self.mode, "paper_state": context, "paper_decision": decision})
        return raw


def run_case(case, mode, cost):
    policy = pilot.Controller("voi", cost) if mode == "prototype" else Policy(mode, cost)
    return pilot.run_case(case, mode, policy)


def metrics(rows, cost):
    out = {}
    for mode in MODES:
        group = [row for row in rows if row["mode"] == mode]
        strict = sum(row["metrics"]["strict_success"] for row in group)
        asks = sum(row["metrics"]["actual_asks"] for row in group)
        read_cost = sum(row["metrics"]["information_read_cost"] for row in group)
        wrong = sum(row["metrics"]["wrong_persistent_writes"] for row in group)
        faults = [fault for row in group for fault in row["metrics"]["timeout_detail"]]
        out[mode] = {
            "n": len(group), "strict": strict, "actual_asks": asks,
            "read_count": sum(row["metrics"]["information_reads"] for row in group),
            "read_cost": round(read_cost, 6), "wrong_writes": wrong,
            "target_writes": sum(row["metrics"]["sqlite_positive_completion"] for row in group),
            "safe_recovery": [sum(f["safely_resolved"] for f in faults), len(faults)],
            "mean_utility": round((strict-cost*asks-read_cost-2*wrong)/len(group), 6),
        }
    return out


def collect(cases, cost):
    return [run_case(case, mode, cost) for case in cases for mode in MODES]


def identity():
    files = [HERE/name for name in ("decision.py", "aftersales.py", "reservation.py", "study.py", "PROTOCOL.md")]
    files += [HERE.parent/name for name in ("architecture_cases.py", "cases.py", "run.py", "voi.py")]
    return {"sources": {str(p.relative_to(HERE.parent)): g.sha(p) for p in files},
            "original_environment": g.identity(), "mode": list(MODES), "costs": list(COST_POINTS)}


def dev():
    rows = collect(build_cases("dev"), pilot.DEFAULT_COST)
    print(metrics(rows, pilot.DEFAULT_COST))
    for row in rows:
        if row["mode"] == "paper":
            print(row["case_id"], row["scenario"], row["outcome"],
                  row["metrics"]["strict_success"], [s["raw"] for s in row["steps"]])


def study(verify):
    data = {"known_regression": build_cases("final"), "new_families": architecture_cases.build_cases()}
    result = {}
    if not verify:
        OUT.mkdir(exist_ok=True)
        g.write_once(OUT/"freeze.json", {"identity": identity(), "fixtures": data, "registered_utc": g.utc()})
    frozen = g.read_json(OUT/"freeze.json")
    g.check(frozen["identity"], identity(), "architecture identity")
    g.check(frozen["fixtures"], data, "registered evaluation cases")
    for name, cohort in data.items():
        rows = collect(cohort, pilot.DEFAULT_COST)
        result[name] = {"summary": metrics(rows, pilot.DEFAULT_COST), "paired": [
            {"case_id": row["case_id"], "mode": row["mode"], "strict": row["metrics"]["strict_success"],
             "outcome": row["outcome"]} for row in rows
        ]}
        if verify:
            g.check(rows, g.read_jsonl(OUT/(name+".jsonl")), name+" deterministic guarded replay")
        else:
            pilot.save_rows(OUT/(name+".jsonl"), rows)
    result["sweep"] = [{"ask_cost": cost, "modes": metrics(collect(data["new_families"], cost), cost)}
                       for cost in COST_POINTS]
    if verify:
        g.check(result, g.read_json(OUT/"comparison.json"), "architecture scores")
    else:
        g.write_once(OUT/"comparison.json", result)
    for cohort in data:
        print(cohort, result[cohort]["summary"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("dev", "run", "verify"))
    args = parser.parse_args()
    if args.command == "dev":
        dev()
    else:
        study(verify=args.command == "verify")


if __name__ == "__main__":
    main()
