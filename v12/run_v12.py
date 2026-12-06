"""Register, run once, and reproduce the local three-arm v12 experiment."""
import argparse
from collections import Counter
from copy import deepcopy
import multiprocessing as mp
import os
from pathlib import Path
import re
import sys
from time import perf_counter

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CONFIG = ROOT / "configs/protocol.json"
ICL = ROOT / "configs/fixed_icl.json"
TARGET = ROOT / "train/adapter"
sys.path.insert(0, str(PROJECT / "v11"))

import run_v11 as v11
from run_e2e import run_episode, _jobs
from run_local import check, read_json, read_jsonl, sha, stop_worker, utc, write_json, write_once
from sales_agent.runner import encode, parse_action
from scoring_v10 import parse_raw
from metrics_v12 import single, single_report, e2e_report, repeated_veto
from runtime_v12 import digest, verify_prediction, worker

ARCHIVES = (*v11.ARCHIVES, "v11")
OLD = v11.archived.ADAPTER
PHASES = ("dev", "final", "e2e")


class Worker:
    def __init__(self, cfg, seconds):
        self.cfg = cfg
        self.deadline = perf_counter() + seconds
        self.process = self.pipe = None
        self.loads = []

    def close(self):
        if self.process is not None:
            stop_worker(self.process, self.pipe)
        self.process = self.pipe = None

    def predict(self, arm, messages, deadline):
        if perf_counter() >= min(deadline, self.deadline):
            raise TimeoutError("local phase or episode deadline reached")
        try:
            if self.process is None:
                context = mp.get_context("spawn")
                self.pipe, child = context.Pipe()
                self.process = context.Process(target=worker, args=(child, self.cfg), daemon=True)
                begin = perf_counter()
                self.process.start()
                child.close()
                ready = v11.archived.receive_kind(
                    self.pipe, min(deadline, self.deadline, begin + self.cfg["model_load_seconds"]), "ready")
                self.loads.append({"seconds": round(perf_counter()-begin, 6), "model": ready})
            begin = perf_counter()
            self.pipe.send((arm, messages))
            out = v11.archived.receive_kind(self.pipe, min(deadline, self.deadline,
                        begin+self.cfg["per_prediction_seconds"]), "prediction")
            return {**out, "elapsed_seconds": round(perf_counter()-begin, 6)}
        except (OSError, ValueError, TimeoutError, RuntimeError):
            self.close()
            raise


def check_protected():
    stock = read_json(RESULTS / "protected.sha256.json")
    groups = {"v1": PROJECT, "product": PROJECT.parent / "product-recommendation",
              **{name: PROJECT / name for name in ARCHIVES}}
    for name, folder in groups.items():
        ignore = {*ARCHIVES, ROOT.name} if name == "v1" else set()
        actual = {p.relative_to(folder).as_posix(): sha(p) for p in folder.rglob("*")
                  if p.relative_to(folder).parts[0] not in ignore and p.is_file()
                  and (p.name != ".DS_Store" or p.relative_to(folder).as_posix() in stock[name])}
        check(actual, stock[name], f"archived files {name}")
    return {name: len(files) for name, files in stock.items()}


def _skeleton(value):
    text = re.sub(r"(?<![A-Za-z0-9])(?:O|R|U|C)\d+(?![A-Za-z0-9])", "<id>", value, flags=re.IGNORECASE)
    return re.sub(r"[\W_]+", "", text, flags=re.UNICODE).lower()


def fixtures(cfg):
    cases = {split: read_jsonl(DATA / f"{split}.jsonl") for split in cfg["expected_cases"]}
    manifest = read_json(DATA/"manifest.json")["splits"]
    family_splits, skeleton_splits, ids = {}, {}, set()
    system = v11.archived.SYSTEM_PROMPT + "\n\n" + v11.archived.FEW_SHOTS
    for split, rows in cases.items():
        check(len(rows), cfg["expected_cases"][split], "registered case count")
        declared = manifest[split]
        groups = dict(Counter(c["composition_id" if split == "e2e" else "family"] for c in rows))
        check((sha(DATA/f"{split}.jsonl"), len(rows), groups),
              (declared["sha256"], declared["cases"], declared["families"]), f"manifest {split}")
        for case in rows:
            task = case["task_id"]
            if task in ids:
                raise ValueError(f"Duplicate task {task}")
            ids.add(task)
            if split == "e2e":
                family, visible = case["composition_id"], case["initial_user"]
                if "messages" in case or "prefix_actions" in case:
                    raise ValueError("E2E case must start with its initial user task")
            else:
                family, messages = case["family"], case["messages"]
                visible = messages[1]["content"]
                check(messages[0], {"role": "system", "content": system}, "unchanged original system")
                if (len(messages) % 2 or
                    any(m["role"] != ("user" if i % 2 else "assistant") for i, m in enumerate(messages[1:], 1))):
                    raise ValueError("Expected a host transcript ending at a user or tool turn")
                expected = case["acceptable_actions"]
                if not expected:
                    raise ValueError("Empty allowed next-action set")
                for action in expected:
                    check(parse_action(encode(action)), action, "allowlist schema")
                if (split in {"train", "dev"} and case.get("label") not in expected or
                        split == "final" and "label" in case):
                    raise ValueError("Targets belong only to training or development loss data")
            historic = family_splits.setdefault(family, split)
            if historic != split:
                raise ValueError(f"Family crosses frozen splits: {family}")
            skel = _skeleton(visible)
            other = skeleton_splits.setdefault(skel, split)
            if other != split:
                raise ValueError("An initial template differs only by identifiers or punctuation across splits")
    return cases


def registration(cfg, out):
    archive_id = read_json(PROJECT / "v4/results/experiment.json")["identity"]
    for name, need in {**archive_id["tokenizer_sha256"], "model.safetensors": archive_id["model_sha256"]}.items():
        check(sha(v11.archived.BASE/name), need, f"local checkpoint {name}")
    check(sha(OLD/"adapters.safetensors"), archive_id["adapter_sha256"], "existing LoRA identity")
    check(sha(OLD/"adapter_config.json"), archive_id["adapter_config_sha256"], "existing LoRA configuration")
    paths = [*ROOT.glob("*.py"), *DATA.glob("*.jsonl"), DATA/"manifest.json", DATA/"build_cases.py",
             *(ROOT/"tests").glob("*.py"), *(ROOT/"train").glob("*.py"), ROOT/"train/settings.json",
             *(ROOT/"audit").glob("audit_feedback.*"), ROOT/"audit/icl_suggestions.json",
             CONFIG, ICL, RESULTS/"protected.sha256.json"]
    payload = {"input_sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(set(paths)) if p.is_file()},
               "starting_checkpoint": archive_id, "checkpoint_rule": cfg["train"], "model_prompt": cfg["task_tool_protocol"]}
    marker = out / "frozen_protocol.json"
    if not marker.exists():
        write_once(marker, {"identity": payload, "frozen_utc": utc()})
    else:
        check(read_json(marker)["identity"], payload, "frozen data, evaluation and code")
    return sha(marker)


def inference_config(cfg, freeze):
    checkpoint = TARGET / "adapters.safetensors"
    if not checkpoint.is_file():
        raise RuntimeError("Frozen selected target adapter is missing")
    trained = read_json(TARGET/"training_run.json")
    fixed_step = cfg["train"]["selected_checkpoint_step"]
    if (trained["status"] != "complete" or trained["completed_optimizer_steps"] != fixed_step or
            trained["checkpoint_selection_step"] != fixed_step):
        raise RuntimeError("Selected adapter did not complete the fixed training step")
    check(sha(checkpoint), trained["adapter_weights_sha256"], "terminal checkpoint matches training artifact")
    if sha(checkpoint) == sha(OLD/"adapters.safetensors"):
        raise ValueError("Selected adapter has the exact starting weights")
    return {**cfg, "icl": read_json(ICL)["append"], "freeze_sha256": freeze,
            "adapters": {"old": str(OLD/"adapters.safetensors"), "target": str(checkpoint)},
            "adapter_hashes": {"old": sha(OLD/"adapters.safetensors"), "target": sha(checkpoint)},
            "training_sha256": sha(TARGET/"training_run.json")}


def _jobs_single(cases, arms):
    for index, case in enumerate(cases):
        rotation = index % len(arms)
        for arm in arms[rotation:] + arms[:rotation]:
            yield case, arm


def single_row(case, arm, outcome):
    return {"task_id": case["task_id"], "family": case["family"], "state_type": case["state_type"], "arm": arm,
            "visible_sha256": digest(case["messages"]), **outcome, **single(case, outcome)}


class Policy:
    def __init__(self, arm, cfg, prediction):
        self.arm, self.cfg, self.prediction = arm, cfg, prediction
        self.tape, self.assessments, self.messages = [], [], []

    def generate(self, messages):
        self.messages = deepcopy(messages)
        result = self.prediction(self.messages)
        if result["generation"]["visible_messages_sha256"] != digest(messages):
            raise ValueError("The raw model tape is from a different actual tool transcript")
        self.tape.append({"visible": self.messages, **result})
        self.last_generation = result["generation"]
        self.last_usage = {key: self.last_generation[key] for key in ("prompt_tokens", "generated_tokens")}
        return result["raw"]


def e2e_row(case, arm, cfg, policy, status, short_steps, error=None):
    episode = run_episode(case, "v11", policy, short_steps, cfg["max_steps_e2e"], status)
    syntactic = [parse_raw(step["raw"], "completed") for step in episode["trace"]]
    episode["metrics"].update(schema_errors=sum(syntax and action is None for syntax, action in syntactic),
                              json_errors=sum(not syntax for syntax, _ in syntactic),
                              confirmed_display_replacements=int(episode["evidenced_display"]["replaced"]))
    if status != "completed":
        # Partial business writes remain observed; the completion endpoint is unsuccessful.
        for key in ("strict_success", "service_success", "final_correct"):
            episode["metrics"][key] = False
    return {**episode, "arm": arm, "family": case["composition_id"], "error": error,
            "after_veto": repeated_veto(episode["trace"])}


def e2e_replay(case, arm, cfg, stored, tokenizer):
    tape = iter(stored["tape"])

    def replay_one(visible):
        saved = next(tape)
        check(saved["visible"], visible, "exact v3 replay input")
        if tokenizer is not None:
            verify_prediction(visible, arm, cfg, saved, tokenizer)
        return {key: value for key, value in saved.items() if key != "visible"}

    policy = Policy(arm, cfg, replay_one)
    limit = cfg["max_steps_e2e"] if stored["status"] == "completed" else len(stored["tape"])
    return e2e_row(case, arm, cfg, policy, stored["status"], limit, stored["error"])


def generate_phase(out, phase, cases, cfg):
    folder = out / phase
    folder.mkdir()
    write_once(folder/"run_once.json", {"phase": phase, "freeze_sha256": cfg["freeze_sha256"],
               "started_utc": utc(), "adapters": cfg["adapter_hashes"], "training_sha256": cfg["training_sha256"]})
    model = Worker(cfg, cfg["phase_seconds"][phase])
    jobs = _jobs(cases, cfg["arms"]) if phase == "e2e" else _jobs_single(cases, cfg["arms"])
    try:
        with (folder/"rows.jsonl").open("x", encoding="utf-8") as output:
            for case, arm in jobs:
                deadline = min(model.deadline, perf_counter() + cfg["per_episode_seconds"])
                if phase == "e2e":
                    policy = Policy(arm, cfg, lambda seen: model.predict(arm, seen, deadline))
                    try:
                        row = e2e_row(case, arm, cfg, policy, "completed", cfg["max_steps_e2e"])
                    except (RuntimeError, TimeoutError, ValueError, OSError) as err:
                        row = e2e_replay(case, arm, cfg, {"tape": policy.tape, "status":
                            "timeout" if isinstance(err, TimeoutError) else "worker_error",
                            "error": str(err)}, None)
                else:
                    try:
                        outcome = {"status": "completed", "error": None,
                                   **model.predict(arm, case["messages"], deadline)}
                    except (RuntimeError, TimeoutError, ValueError, OSError) as err:
                        outcome = {"status":"timeout" if isinstance(err, TimeoutError) else "worker_error",
                                   "raw": None, "generation": None, "elapsed_seconds": None, "error": str(err)}
                    row = single_row(case, arm, outcome)
                output.write(encode(row)+"\n")
                output.flush()
                print(f"{phase} {case['task_id']} {arm} {row['status']}", flush=True)
    finally:
        model.close()
    write_once(folder/"complete.json", {"rows_sha256": sha(folder/"rows.jsonl"), "model_loads": model.loads})


def analyze(out, phase, cases, cfg, tokenizer):
    folder = out/phase
    marker, completed = read_json(folder/"run_once.json"), read_json(folder/"complete.json")
    check((marker["freeze_sha256"], marker["adapters"], marker["training_sha256"]),
          (cfg["freeze_sha256"], cfg["adapter_hashes"], cfg["training_sha256"]), "registered weight identity")
    check(completed["rows_sha256"], sha(folder/"rows.jsonl"), "immutable raw rows")
    rows = read_jsonl(folder/"rows.jsonl")
    jobs = _jobs(cases,cfg["arms"]) if phase == "e2e" else _jobs_single(cases,cfg["arms"])
    for (case, arm), row in zip(jobs, rows, strict=True):
        if phase == "e2e":
            check(e2e_replay(case, arm, cfg, row, tokenizer), row, "tool, guard, business and v7 replay")
        else:
            stored = {k:row[k] for k in ("status","error","raw","generation","elapsed_seconds")}
            if row["status"] == "completed":
                verify_prediction(case["messages"], arm, cfg, row, tokenizer)
            check(single_row(case,arm,stored), row, "single-step frozen scoring")
    report = e2e_report(rows, cases, cfg) if phase == "e2e" else single_report(rows, cases, cfg)
    report.update({"phase": phase, "planned_rows": len(rows), "raw_rows_sha256": completed["rows_sha256"],
                   "freeze_sha256": cfg["freeze_sha256"], "common_protocol": cfg["task_tool_protocol"]})
    v11.archived.persist(folder/"comparison.json", report)


def execute(phase, out):
    before = check_protected()
    config = read_json(CONFIG)
    cases = fixtures(config)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false", HF_HOME=str(ROOT / "hf-cache"))
    marker = out / "frozen_protocol.json"
    if phase != "register" and not marker.is_file():
        raise ValueError("Use register before training or inference")
    freeze = registration(config, out)
    if phase != "register":
        cfg = inference_config(config, freeze)
        if phase != "verify":
            generate_phase(out, phase, cases[phase], cfg)
        tokenizer = v11.archived.local_tokenizer()
        for part in PHASES if phase == "verify" else (phase,):
            analyze(out, part, cases[part], cfg, tokenizer)
    check(check_protected(), before, "protect all historical archives")
    write_json(out/f"{phase}_protection.json", {"archive_files": before, "verified": True, "utc": utc()})
    print(f"{phase} complete, {sum(before.values())} historical files verified", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("register", "dev", "final", "e2e", "verify"))
    cli.add_argument("--out", type=Path, default=RESULTS/"experiment")
    args = cli.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(RESULTS) or out == RESULTS:
        cli.error("Use a child output directory below v12/results.")
    execute(args.phase, out)


if __name__ == "__main__":
    main()
