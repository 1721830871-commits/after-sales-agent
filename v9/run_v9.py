"""One bounded local next-action inference per frozen prefix and prompt condition."""
from __future__ import annotations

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
WORKSPACE = PROJECT.parents[1]
BASE = WORKSPACE / "work/model-download/qwen2.5-0.5b-instruct"
ADAPTER = PROJECT / "results/adapter"
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CONFIG = ROOT / "configs/protocol.json"
ARCHIVES = ("v2", "v3", "v4", "v5", "v6", "v6b", "v7", "v8")
sys.path[:0] = [str(ROOT), str(PROJECT / "v6b"), str(PROJECT / "v6"), str(PROJECT / "v8")]

from run_local import check, read_json, read_jsonl, receive, sha, stop_worker, utc, write_json, write_jsonl, write_once
from sales_agent.experiment import FEW_SHOTS
from sales_agent.runner import SYSTEM_PROMPT, encode, parse_action
from metrics_v9 import score, summarize


def check_protected():
    expected = read_json(RESULTS / "protected.sha256.json")
    folders = {"v1": PROJECT, "product": PROJECT.parent / "product-recommendation",
               **{name: PROJECT / name for name in ARCHIVES}}
    for name, folder in folders.items():
        omit = {*ARCHIVES, ROOT.name} if name == "v1" else set()
        hashes = {}
        for path in sorted(folder.rglob("*")):
            rel = path.relative_to(folder)
            if rel.parts[0] not in omit and path.is_file():
                hashes[rel.as_posix()] = sha(path)
        check(hashes, expected[name], f"protected {name} files")
    return {name: len(files) for name, files in expected.items()}


def lock_data(out):
    files = {name: sha(DATA / name) for name in ("dev.jsonl", "final.jsonl", "manifest.json", "CASEBOOK.md")}
    manifest = read_json(DATA / "manifest.json")["splits"]
    cases = {split: read_jsonl(DATA / f"{split}.jsonl") for split in ("dev", "final")}
    families, seen = {}, set()
    for split, rows in cases.items():
        groups = dict(Counter(row["composition_id"] for row in rows))
        declared = manifest[split]
        expected_size = 6 if split == "dev" else 20
        check(len(rows), expected_size, f"{split} planned size")
        check((len(rows), groups, files[f"{split}.jsonl"]),
              (declared["cases"], declared["families"], declared["sha256"]), f"{split} fixture manifest")
        ids = {row["task_id"] for row in rows}
        if len(ids) != len(rows) or seen & ids:
            raise ValueError("Task ID is repeated")
        seen.update(ids)
        families[split] = sorted(groups)
        for case in rows:
            rubric = case["v9"]
            check(case["split"], split, "case split")
            if not 1 <= len(rubric["prefix_actions"]) < 13 or not rubric["acceptable_actions"]:
                raise ValueError("Each case needs a legal nonempty prefix and frozen next-action set")
            for action in (*rubric["prefix_actions"], *rubric["acceptable_actions"]):
                check(parse_action(encode(action)), action, "fixture action schema")
            if rubric["primary_ready"] and {"tool": "prepare_action", "arguments": rubric["target"]} not in rubric["acceptable_actions"]:
                raise ValueError("Primary task lacks the preregistered correct prepare")
    check(set(families["dev"]) & set(families["final"]), set(), "development/holdout family isolation")
    lock = {"data_sha256": files, "families": families,
            "tasks": {split: len(rows) for split, rows in cases.items()}}
    data_freeze = out / "data_freeze.json"
    if data_freeze.exists():
        check(read_json(data_freeze)["lock"], lock, "frozen fixture identity")
    else:
        if (out / "dev").exists() or (out / "final").exists():
            raise RuntimeError("Data must freeze before inference.")
        write_once(data_freeze, {"lock": lock, "frozen_utc": utc()})
    return cases


def identify(cfg, out):
    frozen = read_json(PROJECT / "v4/results/experiment.json")["identity"]
    original = read_json(PROJECT / "v8/configs/protocol.json")
    for key in ("max_tokens", "seed", "decode", "prompt_mode"):
        check(cfg[key], original[key], f"existing inference setting {key}")
    check(cfg["max_generated_steps_per_arm"], 1, "next-step inference only")
    check(cfg["arms"], ["baseline", "factual", "neutral"], "frozen study arms")
    prompt = sha256((SYSTEM_PROMPT + "\n\n" + FEW_SHOTS).encode()).hexdigest()
    check(prompt, frozen["prompt_sha256"], "existing system prompt and examples")
    for name, digest in {**frozen["tokenizer_sha256"], "model.safetensors": frozen["model_sha256"]}.items():
        check(sha(BASE / name), digest, f"checkpoint {name}")
    check(sha(ADAPTER / "adapters.safetensors"), frozen["adapter_sha256"], "archived LoRA")
    check(sha(ADAPTER / "adapter_config.json"), frozen["adapter_config_sha256"], "adapter configuration")
    return {"config_sha256": sha(CONFIG), "data_freeze_sha256": sha(out / "data_freeze.json"),
            "source_sha256": {path.name: sha(path) for path in sorted(ROOT.glob("*.py"))},
            "test_sha256": {path.name: sha(path) for path in sorted((ROOT / "tests").glob("*.py"))},
            "prompt_sha256": prompt, "model_sha256": frozen["model_sha256"],
            "adapter_sha256": frozen["adapter_sha256"], "protected_sha256": sha(RESULTS / "protected.sha256.json")}


def worker(pipe, cfg):
    # The pipe carries only exact visible messages and public derived facts.
    from model_local import LocalAgent
    from prompts import prepare_variants

    try:
        model = LocalAgent(cfg["model_arm"], cfg["max_tokens"], cfg["seed"])
        pipe.send(("ready", model.metadata()))
        while (job := pipe.recv()) is not None:
            kind, value = job
            if kind == "plan":
                pipe.send(("plan", prepare_variants(value["messages"], value["facts"], model.tokenizer)))
            elif kind == "predict":
                raw = model.generate(value)
                pipe.send(("prediction", {"raw": raw, "generation": model.last_generation}))
            else:
                raise ValueError("Unknown local worker command")
    except (BrokenPipeError, EOFError):
        pass
    except Exception as error:
        pipe.send(("error", f"{type(error).__name__}: {error}"))
    finally:
        pipe.close()


def persist(path, value, jsonl=False):
    if path.exists():
        saved = read_jsonl(path) if jsonl else read_json(path)
        check(saved, json.loads(json.dumps(value)), path.name)
    else:
        (write_jsonl if jsonl else write_json)(path, value)


def receive_kind(pipe, deadline, expected):
    kind, value = receive(pipe, deadline)
    if kind != expected:
        raise RuntimeError(f"Expected worker {expected}, got {kind}: {value}")
    return value


def run_split(out, split, cases, cfg, freeze_sha):
    from prefix import replay_prefix

    folder = out / split
    folder.mkdir()
    write_once(folder / "run_once.json", {"started_utc": utc(), "freeze_sha256": freeze_sha, "split": split})
    deadline = perf_counter() + cfg["phase_seconds"][split]
    child_context = mp.get_context("spawn")
    process = pipe = None
    loads = []
    prefix_path = folder / "prefixes.jsonl"
    trace_path = folder / "predictions.jsonl"
    try:
        with prefix_path.open("x", encoding="utf-8") as evidence, trace_path.open("x", encoding="utf-8") as output:
            for index, case in enumerate(cases):
                proof = replay_prefix(case, max_steps=cfg["max_prefix_plus_next_steps"], few_shots=FEW_SHOTS)
                evidence.write(encode({"task_id": case["task_id"], **proof.export()}) + "\n")
                evidence.flush()
                arms = cfg["arms"]
                order = arms[index % len(arms):] + arms[:index % len(arms)]
                plan, error, batch = {}, None, {}
                if perf_counter() < deadline:
                    try:
                        if process is None:
                            pipe, child = child_context.Pipe()
                            process = child_context.Process(target=worker, args=(child, cfg), daemon=True)
                            started = perf_counter()
                            process.start()
                            child.close()
                            model = receive_kind(pipe, min(deadline, started + cfg["model_load_seconds"]), "ready")
                            loads.append({"case": case["task_id"], "wall_seconds": perf_counter() - started,
                                          "metadata": model})
                        pipe.send(("plan", {"messages": proof.messages, "facts": proof.facts}))
                        plan = receive_kind(pipe, min(deadline, perf_counter() + cfg["prediction_seconds"]), "plan")
                        check(set(plan), set(arms), "tokenized plan arm identity")
                        check(plan["factual"]["prompt_tokens"], plan["neutral"]["prompt_tokens"], "exact native token match")
                        for position, arm in enumerate(order):
                            started = perf_counter()
                            pipe.send(("predict", plan[arm]["messages"]))
                            response = receive_kind(pipe, min(deadline, started + cfg["prediction_seconds"]), "prediction")
                            check(response["generation"]["prompt_tokens"], plan[arm]["prompt_tokens"], "actual prompt tokens")
                            for key in ("messages_sha256", "context_token_ids_sha256"):
                                check(response["generation"][key], plan[arm][key], f"actual prompt {key}")
                            batch[arm] = {**response, "runtime_status": "completed",
                                          "prediction_seconds": round(perf_counter() - started, 6),
                                          "inference_order": position}
                    except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
                        error = {"type": type(exc).__name__, "message": str(exc)}
                        stop_worker(process, pipe)
                        process = pipe = None
                for arm in arms:
                    stored = batch.get(arm, {"raw": None, "generation": None, "prediction_seconds": None,
                                             "inference_order": None})
                    unfinished = ("timeout" if error["type"] == "TimeoutError" else "worker_error") if error else "not_run_budget"
                    status = stored.get("runtime_status", unfinished)
                    row = {"task_id": case["task_id"], "family": case["composition_id"], "arm": arm,
                           "prefix_sha256": proof.prefix_sha256, "original_messages_sha256": proof.messages_sha256,
                           "prompt": plan.get(arm), **stored, "runtime_status": status,
                           "runtime_error": error if arm not in batch else None,
                           "metrics": score(case, raw=stored["raw"], runtime_status=status)}
                    output.write(encode(row) + "\n")
                output.flush()
                print(f"{split} {index + 1}/{len(cases)} {case['task_id']} {len(batch)}/3 predictions", flush=True)
    finally:
        stop_worker(process, pipe)
    write_once(folder / "complete.json", {
        "cases": len(cases), "freeze_sha256": freeze_sha, "predictions_sha256": sha(trace_path),
        "prefixes_sha256": sha(prefix_path), "worker_loads": loads,
    })


def local_tokenizer():
    from mlx_lm.utils import load_tokenizer
    config = read_json(BASE / "config.json")
    return load_tokenizer(BASE, tokenizer_config_extra={"trust_remote_code": False, "local_files_only": True},
                          eos_token_ids=config["eos_token_id"])


def counterfactual(case, proof, cfg):
    from prefix import replay_prefix

    alternate = deepcopy(case)
    alternate["expect"] = {"hidden_test": "PRIVATE_ANSWER_V9"}
    alternate["reference"] = {"hidden_test": "PRIVATE_TARGET_V9"}
    alternate["v9"]["acceptable_actions"] = [{"final": "error"}]
    alternate["v9"]["target"] = {"order_id": "O999988887777", "kind": "cancel"}
    seen = {(e["order_id"], e["kind"]) for e in proof.trusted_events if e["event"] == "explicit_confirmation"}
    future = 0
    for scope in alternate["v3"]["scopes"]:
        if (scope["order_id"], scope["kind"]) not in seen:
            scope["decisions"] = [not choice for choice in scope["decisions"]]
            future += 1
    alternate["world"]["orders"].append(
        {"order_id": "O999988887777", "user_id": "U_UNSEEN_V9", "item": "PRIVATE_DB_V9",
         "status": "paid", "returnable": False})
    modified = replay_prefix(alternate, max_steps=cfg["max_prefix_plus_next_steps"], few_shots=FEW_SHOTS)
    check(modified.messages, proof.messages, "counterfactual hidden data cannot change visible prompt")
    check(modified.facts, proof.facts, "counterfactual hidden data cannot change facts")
    if modified.initial_state == proof.initial_state:
        raise ValueError("Counterfactual did not change SQLite input state")
    return future


def analyze(out, split, cases, cfg, freeze_sha):
    from prefix import replay_prefix
    from prompts import prepare_variants

    folder = out / split
    complete = read_json(folder / "complete.json")
    path = folder / "predictions.jsonl"
    prior = folder / "prefixes.jsonl"
    check((complete["cases"], complete["freeze_sha256"], complete["predictions_sha256"], complete["prefixes_sha256"]),
          (len(cases), freeze_sha, sha(path), sha(prior)), f"{split} complete traces")
    saved_prefixes = read_jsonl(prior)
    saved = read_jsonl(path)
    check(len(saved_prefixes), len(cases), "one recorded prefix per case")
    check([(row["task_id"], row["arm"]) for row in saved],
          [(case["task_id"], arm) for case in cases for arm in cfg["arms"]], "paired order")
    tokenizer = local_tokenizer()
    matched_lengths = checked = grounded = changes = ready_grounded = 0
    deltas = Counter()
    for i, case in enumerate(cases):
        proof = replay_prefix(case, max_steps=cfg["max_prefix_plus_next_steps"], few_shots=FEW_SHOTS)
        check(saved_prefixes[i], json.loads(json.dumps({"task_id": case["task_id"], **proof.export()})),
              "replayed actual visible prefix and SQLite snapshots")
        changes += counterfactual(case, proof, cfg)
        variants = prepare_variants(proof.messages, proof.facts, tokenizer)
        check(variants["factual"]["prompt_tokens"], variants["neutral"]["prompt_tokens"], "matched native prompt lengths")
        matched_lengths += 1
        deltas[variants["factual"]["added_prompt_tokens"]] += 1
        grounded += bool(proof.facts.get("order_id") and proof.facts.get("kind"))
        ready_grounded += bool(case["v9"]["primary_ready"] and proof.facts.get("order_id") and proof.facts.get("kind"))
        for row in saved[i * len(cfg["arms"]):(i + 1) * len(cfg["arms"])]:
            check(row["prefix_sha256"], proof.prefix_sha256, "same original prefix")
            check(row["original_messages_sha256"], proof.messages_sha256, "same original prompt")
            check(row["metrics"], score(case, raw=row["raw"], runtime_status=row["runtime_status"]), "frozen scoring")
            if row["prompt"] is not None:
                check(row["prompt"], variants[row["arm"]], "exact prompt and appendix replay")
            if row["runtime_status"] == "completed":
                checked += 1
                generation = row["generation"]
                for key in ("prompt_tokens", "messages_sha256", "context_token_ids_sha256"):
                    check(generation[key], variants[row["arm"]][key], "model-consumed identity")
                if generation["generated_tokens"] > cfg["max_tokens"]:
                    raise ValueError("Actual model exceeded the frozen single-step cap")
    comparison = summarize(saved, arms=cfg["arms"], **cfg["bootstrap"])
    comparison.update({"split": split, "freeze_sha256": freeze_sha, "teacher_forced_prefix": True,
                       "generated_model_actions_executed": 0, "token_matched_case_pairs": matched_lengths,
                       "native_added_prompt_token_histogram": {str(i): n for i, n in sorted(deltas.items())},
                       "prompts_generated_and_replayed": checked, "facts_available": grounded,
                       "primary_facts_available": ready_grounded,
                       "counterfactual_hidden_world_cases": len(cases),
                       "counterfactual_future_consent_scopes": changes})
    persist(folder / "comparison.json", comparison)


def execute(phase, out):
    before = check_protected()
    out.mkdir(parents=True, exist_ok=True)
    cases = lock_data(out)
    if phase == "data":
        print("V9 data frozen.")
        return
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false", HF_HOME=str(ROOT / "hf-cache"))
    cfg = read_json(CONFIG)
    identity = identify(cfg, out)
    registration, freeze = out / "protocol_registration.json", out / "final_freeze.json"
    if phase == "dev":
        if freeze.exists():
            raise RuntimeError("Formal freeze already exists.")
        write_once(registration, {"registered_utc": utc(), "identity": identity})
        run_split(out, "dev", cases["dev"], cfg, None)
        analyze(out, "dev", cases["dev"], cfg, None)
    else:
        check(read_json(registration)["identity"], identity, "registered experiment inputs")
        lock = {"identity": identity, "dev_comparison_sha256": sha(out / "dev/comparison.json"),
                "dev_predictions_sha256": sha(out / "dev/predictions.jsonl"),
                "method": "teacher-forced original v3 execution prefix; one unexecuted next action per arm"}
        if phase == "freeze":
            write_once(freeze, {"lock": lock, "frozen_utc": utc()})
        else:
            check(read_json(freeze)["lock"], lock, "formal freeze")
            digest = sha(freeze)
            if phase == "final":
                run_split(out, "final", cases["final"], cfg, digest)
            else:
                analyze(out, "dev", cases["dev"], cfg, None)
            analyze(out, "final", cases["final"], cfg, digest)
    after = check_protected()
    write_json(out / "protection_check.json", {"verified": True, "before": before, "after": after,
                                               "phase": phase, "checked_utc": utc()})
    print(f"{phase} complete; protected {sum(after.values())} original files.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("data", "dev", "freeze", "final", "verify"))
    parser.add_argument("--out", type=Path, default=RESULTS / "experiment")
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(RESULTS) or out == RESULTS:
        parser.error("Use a named output below v9/results.")
    try:
        execute(args.phase, out)
    except (ValueError, RuntimeError, OSError, TypeError) as error:
        parser.exit(2, f"{type(error).__name__}: {error}\n")


if __name__ == "__main__":
    main()
