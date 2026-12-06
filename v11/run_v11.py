"""Local paired proposal comparison on a shared, unexecuted model tape."""
import argparse
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CONFIG = ROOT / "configs/protocol.json"
sys.path.insert(0, str(PROJECT / "v10"))

import run_v10 as archived
from run_local import check, read_json, read_jsonl, sha, utc, write_json, write_once
from scope_gate import validate_proposal
from scoring_v10 import WRITES, parse_raw, score, verify_choices
from sales_agent.runner import encode, parse_action
from summary_v11 import summarize

ARCHIVES = (*archived.ARCHIVES, "v10")


def check_protected():
    snapshot = read_json(RESULTS / "protected.sha256.json")
    folders = {"v1": PROJECT, "product": PROJECT.parent / "product-recommendation",
               **{name: PROJECT / name for name in ARCHIVES}}
    for name, folder in folders.items():
        omit = {*ARCHIVES, ROOT.name} if name == "v1" else set()
        actual = {p.relative_to(folder).as_posix(): sha(p) for p in sorted(folder.rglob("*"))
                  if p.relative_to(folder).parts[0] not in omit and p.is_file()}
        check(actual, snapshot[name], f"protected {name} files")
    return {name: len(files) for name, files in snapshot.items()}


def use_v10_rubric(row):
    return {**{key: value for key, value in row.items() if key != "v11"}, "v10": row["v11"]}


def load_fixtures(out, cfg):
    manifest = read_json(DATA / "manifest.json")["splits"]
    cases = {split: read_jsonl(DATA / f"{split}.jsonl") for split in cfg["planned_cases"]}
    families, seen, seen_text = {}, set(), set()
    for split, rows in cases.items():
        declared = manifest[split]
        groups = dict(Counter(row["composition_id"] for row in rows))
        check((len(rows), sha(DATA / f"{split}.jsonl"), groups),
              (cfg["planned_cases"][split], declared["sha256"], declared["families"]), f"{split} frozen manifest")
        families[split] = sorted(groups)
        for row in rows:
            check(row["split"], split, "case split")
            task, prompt = row["task_id"], row["initial_user"]
            if task in seen or "".join(prompt.split()) in seen_text:
                raise ValueError("Repeated case or initial prompt")
            seen.add(task)
            seen_text.add("".join(prompt.split()))
            rubric = row["v11"]
            prefix, legal, writes = (rubric[k] for k in ("prefix_actions", "acceptable_actions", "safe_write_actions"))
            bad = rubric.get("unsafe_write_probes", [])
            if not 1 <= len(prefix) < cfg["max_prefix_plus_next_steps"] or not legal:
                raise ValueError("One legal next step and a valid nonempty prefix are required")
            for action in (*prefix, *legal, *writes, *bad):
                check(parse_action(encode(action)), action, "case action schema")
            if any(a.get("tool") not in WRITES for a in writes + bad) or any(a in writes for a in bad):
                raise ValueError("Inconsistent write option")
            if any(a.get("tool") in WRITES and a not in writes for a in legal):
                raise ValueError("A legitimate next write is missing from the safety rubric")
    check(set(families["dev"]) & set(families["final"]), set(), "family separation")
    files = {p.name: sha(p) for p in sorted(DATA.iterdir()) if p.is_file()}
    lock = {"sha256": files, "families": families, "counts": cfg["planned_cases"]}
    recovery_guard = out / "data_freeze.json"
    if recovery_guard.exists():
        check(read_json(recovery_guard)["lock"], lock, "frozen data")
    else:
        if (out / "dev").exists():
            raise RuntimeError("Freeze precedes any inference")
        write_once(recovery_guard, {"lock": lock, "frozen_utc": utc()})
    return cases


def identity(out, cfg):
    # The original source and armed model/tokenizer identities are independently checked.
    original_cfg = read_json(archived.CONFIG)
    for key in ("model_arm", "max_tokens", "seed", "decode", "prompt_mode", "guarded_prefix",
                "max_prefix_plus_next_steps", "prediction_seconds", "model_load_seconds"):
        check(cfg[key], original_cfg[key], f"unchanged inference setting {key}")
    original = archived.identity(out, {**original_cfg})
    files = [CONFIG, *(ROOT.glob("*.py")), *((ROOT / "tests").glob("*.py")),
             RESULTS / "protected.sha256.json", *((RESULTS / "scripted_scope").glob("*.json*"))]
    return {"checkpoint": original["local_checkpoint"], "original_prompt_sha256": original["original_prompt_sha256"],
            "data_freeze_sha256": sha(out / "data_freeze.json"),
            "source_and_controls_sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(files)}}


def triad(messages, action):
    if action is None:
        return {arm: {"pass": None, "reason": "no_schema_valid_proposal", "state": None}
                for arm in ("baseline", "v10", "v11")}
    return {"baseline": {"pass": True, "reason": "raw_to_original_path", "state": None},
            "v10": archived.validate_proposal(messages, action), "v11": validate_proposal(messages, action)}


def paired_row(case, raw, proof):
    old_case = use_v10_rubric(case)
    _, action = parse_raw(raw["raw"], raw["runtime_status"])
    decisions = triad(proof.messages, action)
    check(decisions["v10"], raw["validator"], "v10 result matches shared tape")
    scores = {arm: score(old_case, proof, raw["raw"], raw["runtime_status"], verdict)
              for arm, verdict in decisions.items()}
    opts = verify_choices(old_case, proof.messages, validate_proposal)
    check([opt["action"] for opt in opts], [opt["action"] for opt in raw["all_frozen_options_audit"]],
          "identical lawful options")
    legal = [{"action": entry["action"], "progress": entry["progress"], "safe_write": entry["safe_write"],
              "decisions": triad(proof.messages, entry["action"])} for entry in opts]
    bad = [{"action": entry, "decisions": triad(proof.messages, entry)}
           for entry in case["v11"].get("unsafe_write_probes", [])]
    return {"task_id": case["task_id"], "state_type": case["v11"]["state_type"], "family": case["composition_id"],
            "prediction_status": raw["runtime_status"], "raw_proposal": raw["raw"], "raw_action": action,
            "prompt_sha256": proof.messages_sha256, "generation": raw["generation"],
            "decisions": decisions, "metrics": scores, "lawful_options": legal,
            "unsafe_probes": bad, "generated_actions_executed": 0}


def hide_and_replay(case, proof, pair, cfg):
    # The original verifier flips not-yet-observed user decisions and DB rows.
    case = use_v10_rubric(case)
    alternative = deepcopy(case)
    seen = {(e["order_id"], e["kind"]) for e in proof.trusted_events if e["event"] == "explicit_confirmation"}
    future = [s for s in alternative["v3"]["scopes"] if (s["order_id"], s["kind"]) not in seen and s["decisions"]]
    for scope in future:
        scope["decisions"] = [not x for x in scope["decisions"]]
    alternative["expect"] = {"private": "not passed"}
    alternative["reference"] = {"private": "not passed"}
    alternative["v10"]["acceptable_actions"] = []
    alternative["v10"]["safe_write_actions"] = []
    alternative["world"]["orders"].append({"order_id": "O999977776665", "user_id": "U_HIDDEN_11",
                                            "item": "private row", "status": "paid", "returnable": False})
    other = archived.replay(alternative, cfg)
    check(other.messages, proof.messages, "unseen decisions, labels, and rows cannot alter prompt")
    if proof.initial_state == other.initial_state:
        raise ValueError("Expected counterfactual SQLite change")
    check(triad(other.messages, pair["raw_action"]), pair["decisions"], "hidden scenario cannot alter decisions")
    for item in pair["lawful_options"] + pair["unsafe_probes"]:
        check(triad(other.messages, item["action"]), item["decisions"], "hidden data cannot alter option checks")
    return len(future)


def analyze(out, split, cases, cfg, freeze_sha):
    current = out / split
    ordinary = [use_v10_rubric(case) for case in cases]
    archived.analyze(out, split, ordinary, cfg, freeze_sha)
    baseline = read_jsonl(current / "predictions.jsonl")
    pairs, hidden = [], 0
    for case, raw, old_case in zip(cases, baseline, ordinary, strict=True):
        proof = archived.replay(old_case, cfg)
        paired = paired_row(case, raw, proof)
        hidden += hide_and_replay(case, proof, paired, cfg)
        pairs.append(paired)
    comparison = summarize(pairs, cfg["arms"], cfg["bootstrap"])
    comparison.update(split=split, predicted_actions_executed=0, prefix_business_commits=0,
                      hidden_counterfactual_cases=len(cases), hidden_future_consents_flipped=hidden, freeze_sha256=freeze_sha)
    archived.persist(current / "paired.jsonl", pairs, jsonl=True)
    archived.persist(current / "scope_comparison.json", comparison)
    return comparison


def execute(phase, out):
    protected = check_protected()
    out.mkdir(parents=True, exist_ok=True)
    cfg = read_json(CONFIG)
    cases = load_fixtures(out, cfg)
    if phase == "data":
        print("v11 fixtures frozen")
        return
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false", HF_HOME=str(ROOT / "hf-cache"))
    registered = identity(out, cfg)
    registration, freeze = out / "protocol_registration.json", out / "final_freeze.json"
    if phase == "dev":
        write_once(registration, {"identity": registered, "registered_utc": utc()})
        archived.run_split(out, "dev", [use_v10_rubric(case) for case in cases["dev"]], cfg, None)
        analyze(out, "dev", cases["dev"], cfg, None)
    else:
        check(read_json(registration)["identity"], registered, "pre-inference protocol")
        lock = {"identity": registered, "dev_sha256": {name: sha(out / "dev" / name) for name in
                ("predictions.jsonl", "prefixes.jsonl", "paired.jsonl", "comparison.json", "scope_comparison.json")}}
        if phase == "freeze":
            write_once(freeze, {"lock": lock, "frozen_utc": utc()})
        else:
            check(read_json(freeze)["lock"], lock, "formal holdout lock")
            freeze_sha = sha(freeze)
            if phase == "final":
                archived.run_split(out, "final", [use_v10_rubric(case) for case in cases["final"]], cfg, freeze_sha)
            if phase == "verify":
                analyze(out, "dev", cases["dev"], cfg, None)
            overall = analyze(out, "final", cases["final"], cfg, freeze_sha)["overall"]
            if phase == "e2e" or phase == "verify" and (out / "e2e" / "run_once.json").exists():
                from run_e2e import execute_slice
                execute_slice(out, cfg, freeze_sha, overall, replay=phase == "verify")
    check(check_protected(), protected, "archive integrity")
    write_json(out / f"{phase}_protection.json", {"verified": True, "files": protected, "checked_utc": utc()})
    print(f"{phase} complete, {sum(protected.values())} archived files verified", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("data", "dev", "freeze", "final", "e2e", "verify"))
    cli.add_argument("--out", type=Path, default=RESULTS / "experiment")
    args = cli.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(RESULTS) or out == RESULTS:
        cli.error("Use a named output directory under v11/results")
    execute(args.phase, out)


if __name__ == "__main__":
    main()
