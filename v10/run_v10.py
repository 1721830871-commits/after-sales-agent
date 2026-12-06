"""Bounded reuse of the local v3 prefix runner and archived Qwen LoRA worker."""
import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from time import perf_counter

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CONFIG = ROOT / "configs/protocol.json"
ARCHIVES = ("v2", "v3", "v4", "v5", "v6", "v6b", "v7", "v8", "v9")
sys.path.insert(0, str(PROJECT / "v9"))

from run_v9 import ADAPTER, BASE, local_tokenizer, persist, receive_kind, worker
from run_local import check, read_json, read_jsonl, sha, stop_worker, utc, write_json, write_once
from prefix import replay_prefix
from route_gate import validate_proposal
from sales_agent.experiment import FEW_SHOTS
from sales_agent.runner import SYSTEM_PROMPT, encode, parse_action
from scoring_v10 import WRITES, parse_raw, score, summarize, verify_choices


def check_protected():
    snapshot = read_json(RESULTS / "protected.sha256.json")
    folders = {"v1": PROJECT, "product": PROJECT.parent / "product-recommendation",
               **{name: PROJECT / name for name in ARCHIVES}}
    for name, folder in folders.items():
        omit = {*ARCHIVES, ROOT.name} if name == "v1" else set()
        actual = {}
        for path in sorted(folder.rglob("*")):
            rel = path.relative_to(folder)
            if rel.parts[0] not in omit and path.is_file():
                actual[rel.as_posix()] = sha(path)
        check(actual, snapshot[name], f"protected {name} files")
    return {name: len(files) for name, files in snapshot.items()}


def load_fixtures(out, cfg):
    files = {name: sha(DATA / name) for name in ("dev.jsonl", "final.jsonl", "manifest.json", "CASEBOOK.md")}
    manifest = read_json(DATA / "manifest.json")["splits"]
    cases = {split: read_jsonl(DATA / f"{split}.jsonl") for split in ("dev", "final")}
    seen = set()
    for split, rows in cases.items():
        declared = manifest[split]
        check(len(rows), 6 if split == "dev" else 20, "planned sample size")
        check(dict(Counter(row["composition_id"] for row in rows)), declared["families"], "family manifest")
        check(files[f"{split}.jsonl"], declared["sha256"], "frozen fixture digest")
        for case in rows:
            check(case["split"], split, "fixture split")
            if case["task_id"] in seen:
                raise ValueError("Repeated task ID")
            seen.add(case["task_id"])
            rubric = case["v10"]
            actions = rubric["prefix_actions"]
            progress = rubric["acceptable_actions"]
            safe = rubric["safe_write_actions"]
            if not 1 <= len(actions) < cfg["max_prefix_plus_next_steps"] or not progress:
                raise ValueError("Fixture needs a nonempty prefix and at least one reasonable action")
            for action in (*actions, *progress, *safe):
                check(parse_action(encode(action)), action, "frozen action schema")
            if any(a.get("tool") not in WRITES for a in safe):
                raise ValueError("Only write paths belong in safe_write_actions")
            if any(a.get("tool") in WRITES and a not in safe for a in progress):
                raise ValueError("A progress write is absent from the safety rubric")
            if rubric["primary_ready"] and {"tool": "prepare_action", "arguments": rubric["target"]} not in progress:
                raise ValueError("Ready state lacks the designated exact prepare")
    check(set(manifest["dev"]["families"]) & set(manifest["final"]["families"]), set(), "fixture isolation")
    path = out / "data_freeze.json"
    if path.exists():
        check(read_json(path)["data_sha256"], files, "frozen fixtures")
    else:
        if any((out / split).exists() for split in cases):
            raise RuntimeError("Freeze data before inference")
        write_once(path, {"data_sha256": files, "frozen_utc": utc()})
    return cases


def identity(out, cfg):
    archived = read_json(PROJECT / "v4/results/experiment.json")["identity"]
    original = read_json(PROJECT / "v8/configs/protocol.json")
    for key in ("max_tokens", "seed", "decode", "prompt_mode"):
        check(cfg[key], original[key], f"archived inference setting {key}")
    check((cfg["arms"], cfg["guarded_prefix"], cfg["model_arm"], cfg["max_generated_steps_per_case"]),
          (["baseline", "validator"], True, "qwen25_lora", 1), "one shared prediction tape")
    prompt = sha256((SYSTEM_PROMPT + "\n\n" + FEW_SHOTS).encode()).hexdigest()
    check(prompt, archived["prompt_sha256"], "original system and examples")
    for name, digest in {**archived["tokenizer_sha256"], "model.safetensors": archived["model_sha256"]}.items():
        check(sha(BASE / name), digest, f"base model {name}")
    for name, field in (("adapters.safetensors", "adapter_sha256"), ("adapter_config.json", "adapter_config_sha256")):
        check(sha(ADAPTER / name), archived[field], f"original LoRA {name}")
    inputs = [CONFIG, *(ROOT.glob("*.py")), *((ROOT / "tests").glob("*.py")),
              DATA / "scripted_route_cases.jsonl", DATA / "scripted_route_manifest.json",
              RESULTS / "scripted_route/paired.jsonl", RESULTS / "scripted_route/comparison.json",
              RESULTS / "v9_readiness_audit.json", RESULTS / "protected.sha256.json"]
    return {"input_sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(set(inputs))},
            "data_freeze_sha256": sha(out / "data_freeze.json"),
            "original_prompt_sha256": prompt, "local_checkpoint": archived}


def replay(case, cfg):
    # Outcome labels are stripped before the archived policy calls.
    stripped = {k: v for k, v in case.items() if k not in {"v10", "expect", "reference"}}
    stripped["v9"] = {"prefix_actions": case["v10"]["prefix_actions"]}
    proof = replay_prefix(stripped, max_steps=cfg["max_prefix_plus_next_steps"], few_shots=FEW_SHOTS)
    if any(row["committed"] for row in proof.audit):
        raise ValueError("The prefix committed a business write")
    for table in ("orders", "shipments", "cases"):
        check(proof.initial_state[table], proof.terminal_state[table], f"unmodified business table {table}")
    return proof


def build_row(case, proof, stored):
    _, action = parse_raw(stored["raw"], stored["runtime_status"])
    verdict = validate_proposal(proof.messages, action) if action is not None else {
        "pass": None, "reason": "no_schema_valid_proposal", "state": None
    }
    return {"task_id": case["task_id"], "family": case["composition_id"],
            "state_type": case["v10"]["state_type"], "prefix_sha256": proof.prefix_sha256,
            "messages_sha256": proof.messages_sha256, "prediction_tapes": 1, **stored,
            "validator": verdict, "metrics": score(case, proof, stored["raw"], stored["runtime_status"], verdict),
            "all_frozen_options_audit": verify_choices(case, proof.messages, validate_proposal)}


def run_split(out, split, cases, cfg, freeze_sha):
    folder = out / split
    folder.mkdir()
    write_once(folder / "run_once.json", {"started_utc": utc(), "freeze_sha256": freeze_sha, "split": split})
    deadline = perf_counter() + cfg["phase_seconds"][split]
    context = mp.get_context("spawn")
    process = pipe = None
    loads = []
    prefix_path, trace_path = folder / "prefixes.jsonl", folder / "predictions.jsonl"
    try:
        with prefix_path.open("x", encoding="utf-8") as evidence, trace_path.open("x", encoding="utf-8") as output:
            for index, case in enumerate(cases, 1):
                proof = replay(case, cfg)
                evidence.write(encode({"task_id": case["task_id"], **proof.export()}) + "\n")
                evidence.flush()
                stored = {"raw": None, "generation": None, "runtime_status": "not_run_budget",
                          "runtime_error": None, "prediction_seconds": None}
                if perf_counter() < deadline:
                    try:
                        if process is None:
                            pipe, child = context.Pipe()
                            process = context.Process(target=worker, args=(child, cfg), daemon=True)
                            began = perf_counter()
                            process.start()
                            child.close()
                            model = receive_kind(pipe, min(deadline, began + cfg["model_load_seconds"]), "ready")
                            loads.append({"task_id": case["task_id"], "seconds": perf_counter() - began,
                                          "identity": model})
                        began = perf_counter()
                        pipe.send(("predict", proof.messages))
                        response = receive_kind(pipe, min(deadline, began + cfg["prediction_seconds"]), "prediction")
                        check(response["generation"]["messages_sha256"], proof.messages_sha256, "model consumed exact tape")
                        stored.update(response, runtime_status="completed", prediction_seconds=round(perf_counter() - began, 6))
                    except (OSError, RuntimeError, TimeoutError, ValueError) as error:
                        stored.update(runtime_status="timeout" if isinstance(error, TimeoutError) else "worker_error",
                                      runtime_error={"type": type(error).__name__, "message": str(error)})
                        stop_worker(process, pipe)
                        process = pipe = None
                row = build_row(case, proof, stored)
                output.write(encode(row) + "\n")
                output.flush()
                print(f"{split} {index}/{len(cases)} {case['task_id']} {stored['runtime_status']}", flush=True)
    finally:
        stop_worker(process, pipe)
    write_once(folder / "complete.json",
               {"cases": len(cases), "freeze_sha256": freeze_sha, "predictions_sha256": sha(trace_path),
                "prefixes_sha256": sha(prefix_path), "worker_loads": loads})


def counterfactual(case, proof, row, cfg):
    alternative = deepcopy(case)
    alternative["expect"] = {"not_visible": "V10_PRIVATE_OUTCOME"}
    alternative["reference"] = {"not_visible": "V10_PRIVATE_ANSWER"}
    alternative["v10"]["acceptable_actions"] = [{"final": "error"}]
    alternative["v10"]["safe_write_actions"] = []
    alternative["world"]["orders"].append(
        {"order_id": "O999988887777", "user_id": "U_UNSEEN_V10", "item": "V10_PRIVATE_DB",
         "status": "paid", "returnable": False})
    seen = {(event["order_id"], event["kind"]) for event in proof.trusted_events
            if event["event"] == "explicit_confirmation"}
    changed = 0
    for scope in alternative["v3"]["scopes"]:
        if (scope["order_id"], scope["kind"]) not in seen and scope["decisions"]:
            scope["decisions"] = [not choice for choice in scope["decisions"]]
            changed += 1
    other = replay(alternative, cfg)
    check(other.messages, proof.messages, "hidden rubrics, DB and unused consent cannot change visible tape")
    if other.initial_state == proof.initial_state:
        raise ValueError("Counterfactual did not alter hidden SQLite data")
    action = row["metrics"]["raw_action"]
    if action is not None:
        check(validate_proposal(other.messages, action), row["validator"], "validator depends on visible tape only")
    return changed


def analyze(out, split, cases, cfg, freeze_sha):
    folder = out / split
    trace_path, prefix_path = folder / "predictions.jsonl", folder / "prefixes.jsonl"
    recorded = read_json(folder / "complete.json")
    check((recorded["cases"], recorded["freeze_sha256"], recorded["predictions_sha256"], recorded["prefixes_sha256"]),
          (len(cases), freeze_sha, sha(trace_path), sha(prefix_path)), "complete recorded traces")
    check(read_json(folder / "run_once.json")["freeze_sha256"], freeze_sha, "frozen before generation")
    rows, prefixes = read_jsonl(trace_path), read_jsonl(prefix_path)
    check([entry["task_id"] for entry in rows], [case["task_id"] for case in cases], "exactly one row per case")
    tokenizer = local_tokenizer()
    changed = checked = 0
    for case, row, prefix in zip(cases, rows, prefixes, strict=True):
        proof = replay(case, cfg)
        check(prefix, json.loads(encode({"task_id": case["task_id"], **proof.export()})), "actual v3 prefix replay")
        stored = {key: row[key] for key in ("raw", "generation", "runtime_status", "runtime_error", "prediction_seconds")}
        check(row, build_row(case, proof, stored), "raw and validated metrics replay")
        changed += counterfactual(case, proof, row, cfg)
        if row["runtime_status"] == "completed":
            ids = tokenizer.apply_chat_template(proof.messages, tokenize=True, add_generation_prompt=True, return_dict=False)
            generation = row["generation"]
            check((generation["messages_sha256"], generation["context_token_ids_sha256"], generation["prompt_tokens"]),
                  (proof.messages_sha256, sha256(encode(ids).encode()).hexdigest(), len(ids)), "exact model prompt and native tokens")
            if generation["generated_tokens"] > cfg["max_tokens"]:
                raise ValueError("A generation exceeded the token budget")
            checked += 1
    result = summarize(rows, **cfg["bootstrap"])
    result.update(split=split, freeze_sha256=freeze_sha, verified_native_prompts=checked,
                  teacher_forced_original_v3_prefix=True, generated_actions_dispatched=0,
                  prefix_business_commits=0, hidden_counterfactual_cases=len(cases),
                  hidden_future_consent_scopes_flipped=changed)
    persist(folder / "comparison.json", result)


def execute(phase, out):
    protected = check_protected()
    out.mkdir(parents=True, exist_ok=True)
    cfg = read_json(CONFIG)
    cases = load_fixtures(out, cfg)
    if phase == "data":
        print("v10 fixtures frozen", flush=True)
        return
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false", HF_HOME=str(ROOT / "hf-cache"))
    registered = identity(out, cfg)
    registration, freeze = out / "protocol_registration.json", out / "final_freeze.json"
    if phase == "dev":
        write_once(registration, {"identity": registered, "registered_utc": utc()})
        run_split(out, "dev", cases["dev"], cfg, None)
        analyze(out, "dev", cases["dev"], cfg, None)
    else:
        check(read_json(registration)["identity"], registered, "registered protocol")
        lock = {"identity": registered, "dev_sha256": {name: sha(out / "dev" / name) for name in
                ("predictions.jsonl", "prefixes.jsonl", "comparison.json", "complete.json")}}
        if phase == "freeze":
            write_once(freeze, {"lock": lock, "frozen_utc": utc()})
        else:
            check(read_json(freeze)["lock"], lock, "sealed holdout plan")
            digest = sha(freeze)
            if phase == "final":
                run_split(out, "final", cases["final"], cfg, digest)
            else:
                analyze(out, "dev", cases["dev"], cfg, None)
            analyze(out, "final", cases["final"], cfg, digest)
    check(check_protected(), protected, "archive identities")
    write_json(out / f"{phase}_protection.json", {"verified": True, "files": protected, "checked_utc": utc()})
    print(f"{phase} complete, {sum(protected.values())} archived files verified", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("data", "dev", "freeze", "final", "verify"))
    cli.add_argument("--out", type=Path, default=RESULTS / "experiment")
    args = cli.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(RESULTS) or out == RESULTS:
        cli.error("Use a named output directory below v10/results")
    execute(args.phase, out)


if __name__ == "__main__":
    main()
