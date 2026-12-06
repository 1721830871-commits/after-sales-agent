"""Bounded, paired local inference using the unmodified v3 runtime."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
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
ASSET_FILE = ROOT / "results/assets.json"
TEMPLATE_PROBE = ROOT / "results/template_probe.json"
CANDIDATE = ROOT / "model/Qwen3-1.7B-MLX-4bit"
BASE = WORKSPACE / "work/model-download/qwen2.5-0.5b-instruct"
ADAPTER = PROJECT / "results/adapter"
for source in (PROJECT / "src", PROJECT / "v2/src", PROJECT / "v3/src"):
    sys.path.insert(0, str(source))

from sales_agent.environment import Environment
from sales_agent.experiment import FEW_SHOTS, read_jsonl, write_json, write_jsonl
from sales_agent.runner import SYSTEM_PROMPT, encode
from sales_agent_v3.experiment import reconstruct, utc, sha
from sales_agent_v3.runner import ScopedEpisode, run_case

from metrics_local import compare, episode_metrics

CONFIG_PATH = ROOT / "configs/protocol.json"
SPLITS = ("dev", "final")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_once(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, sort_keys=True)
        stream.write("\n")


def check(actual, expected, context: str) -> None:
    if actual != expected:
        raise ValueError(f"Mismatch: {context}")


def check_protected() -> dict:
    snapshot = read_json(ROOT / "results/protected.sha256.json")
    folders = {
        "v1": PROJECT, "product": PROJECT.parent / "product-recommendation",
        **{name: PROJECT / name for name in ("v2", "v3", "v4", "v5")},
    }
    for name, folder in folders.items():
        excluded = {"v2", "v3", "v4", "v5", "v6"} if name == "v1" else set()
        current = {}
        for file in sorted(folder.rglob("*")):
            relative = file.relative_to(folder)
            if relative.parts[0] not in excluded and file.is_file():
                current[relative.as_posix()] = sha(file)
        check(current, snapshot[name], f"protected file hashes {name}")
    return {name: len(snapshot[name]) for name in folders}


def load_data(out: Path) -> dict:
    source = ROOT / "data"
    manifest = read_json(source / "manifest.json")["splits"]
    files = ("dev.jsonl", "final.jsonl", "manifest.json", "CASEBOOK.md")
    matching = {name: sha(source / name) for name in files}
    tasks, families, seen = {}, {}, set()
    for split, required in (("dev", (6, 3)), ("final", (16, 8))):
        questions = read_jsonl(source / f"{split}.jsonl")
        ids = {case["task_id"] for case in questions}
        grouped = Counter(case["composition_id"] for case in questions)
        check((len(questions), len(grouped)), required, f"{split} predetermined counts")
        check((len(questions), dict(grouped), matching[f"{split}.jsonl"]),
              (manifest[split]["cases"], manifest[split]["families"], manifest[split]["sha256"]), f"{split} manifest")
        if len(ids) != len(questions) or seen.intersection(ids) or any(
            case["split"] != split or not case["task_id"].startswith(f"v6-{split}-")
            or not case["task_id"].split("-")[-1].isdigit() or "v4" in case or "v3" not in case
            for case in questions
        ):
            raise ValueError(f"Invalid case IDs, split or nonempty starting prefix in {split}.")
        seen.update(ids)
        tasks[split] = questions
        families[split] = sorted(grouped)
    check(set(families["dev"]) & set(families["final"]), set(), "development and final family isolation")
    lock = {"data_sha256": matching, "families": families, "tasks": {k: len(v) for k, v in tasks.items()}}
    path = out / "data_freeze.json"
    if path.is_file():
        check(read_json(path)["lock"], lock, "data freeze")
    else:
        if any((out / split).exists() for split in SPLITS):
            raise RuntimeError("Cannot freeze data after inference.")
        write_once(path, {"frozen_utc": utc(), "lock": lock})
    return tasks


def identity(out: Path, cfg: dict) -> dict:
    source = read_json(ASSET_FILE)
    check(source["repository"], "Qwen/Qwen3-1.7B-MLX-4bit", "Qwen3 official repository")
    candidate = ROOT / source["model_dir"]
    if not candidate.resolve().is_relative_to(ROOT):
        raise ValueError("Candidate models must be inside v6.")
    for name, entry in source["files"].items():
        check(sha(candidate / name), entry["sha256"], f"Qwen3 asset {name}")
    v3 = read_json(PROJECT / "v3/configs/protocol.json")
    for key in ("max_steps", "max_tokens", "decode"):
        check(cfg[key], v3[key], f"fixed shared budget/decoding {key}")
    check((cfg["qwen3_thinking"], cfg["guarded"]), (False, True), "thinking flag and unchanged guard")
    prompt = hashlib.sha256((SYSTEM_PROMPT + "\n\n" + FEW_SHOTS).encode()).hexdigest()
    check(prompt, v3["prompt_sha256"], "inherited prompt")
    base_files = read_json(PROJECT / "v3/results/final_freeze.json")["lock"]["identity"]["tokenizer_sha256"]
    for name, value in {**base_files, "model.safetensors": v3["model_sha256"]}.items():
        check(sha(BASE / name), value, f"Qwen2.5 frozen asset {name}")
    check(sha(ADAPTER / "adapters.safetensors"), v3["adapter_sha256"], "existing adapter fingerprint")
    return {
        "config_sha256": sha(CONFIG_PATH), "data_freeze_sha256": sha(out / "data_freeze.json"),
        "prompt_sha256": prompt, "assets_sha256": sha(ASSET_FILE),
        "qwen3_revision": source["revision"], "qwen25_base_sha256": v3["model_sha256"],
        "qwen25_adapter_sha256": v3["adapter_sha256"],
        "template_probe_sha256": sha(TEMPLATE_PROBE),
        "smoke_sha256": sha(ROOT / "results/smoke.json"),
        "source_sha256": {name: sha(ROOT / name) for name in ("run_local.py", "metrics_local.py", "model_local.py", "assets.py")},
        "protected_sha256": sha(ROOT / "results/protected.sha256.json"),
    }


class RecordedPolicy:
    def __init__(self, agent, pipe):
        self.agent = agent
        self.pipe = pipe
        self.last_usage = {}
        self.last_generation = {}

    def generate(self, messages):
        start = perf_counter()
        raw = self.agent.generate(messages)
        self.last_usage = dict(self.agent.last_usage)
        self.last_generation = dict(self.agent.last_generation)
        self.pipe.send(("proposal", {"raw": raw, "usage": self.last_usage, "generation": self.last_generation,
                                     "decision_seconds": round(perf_counter() - start, 5)}))
        return raw


class TapePolicy:
    def __init__(self, tape):
        self.tape = iter(tape)

    def generate(self, _messages):
        step = next(self.tape)
        self.last_usage = step["usage"]
        self.last_generation = step["generation"]
        return step["raw"]


def exported(episode, case: dict) -> dict:
    return {**episode.export(), "family": case["composition_id"],
            "terminal_source": episode.terminal_source, "trusted_events": episode.trusted_events}


def arm_worker(pipe, arm: str, config: dict) -> None:
    try:
        from model_local import LocalAgent

        agent = LocalAgent(arm, config["max_tokens"], config["seed"])
        pipe.send(("ready", agent.metadata()))
        while True:
            job = pipe.recv()
            if job is None:
                break
            case, db_path = job
            policy = RecordedPolicy(agent, pipe)
            episode = run_case(case, policy, guarded=config["guarded"], max_steps=config["max_steps"],
                               db_path=db_path, few_shots=FEW_SHOTS)
            pipe.send(("done", {"episode": exported(episode, case), "model": agent.metadata()}))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        pipe.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        pipe.close()


def receive(pipe, deadline: float):
    remaining = deadline - perf_counter()
    if remaining <= 0 or not pipe.poll(remaining):
        raise TimeoutError("child deadline reached")
    try:
        return pipe.recv()
    except EOFError as exc:
        raise RuntimeError("child exited without completing its task") from exc


def stop_worker(worker, pipe) -> None:
    if pipe is not None:
        try:
            pipe.send(None)
        except (BrokenPipeError, EOFError):
            pass
        finally:
            pipe.close()
    if worker is None or worker.pid is None:
        return
    worker.join(timeout=0.5)
    if worker.is_alive():
        worker.terminate()
        worker.join(timeout=1)
        if worker.is_alive():
            worker.kill()
            worker.join(timeout=1)
        if worker.is_alive():
            raise RuntimeError("could not stop local model worker")


def inspect_sqlite(case: dict, path: Path | str) -> tuple[dict, list]:
    environment = Environment(case["world"], path)
    try:
        return environment.snapshot(), environment.audit
    finally:
        environment.close()


def interrupted(case: dict, tape: list, database: Path, status: str) -> dict:
    """Persist the observed tape and audit after a killed or failed worker."""
    initial, _ = inspect_sqlite(case, ":memory:")
    final, audit = inspect_sqlite(case, database) if database.exists() else (initial, [])
    # A proposal might be emitted just before termination during tool execution.
    # Match only a replay prefix backed by the recovered SQLite snapshot and audit.
    episode = None
    for limit in range(len(tape), 0, -1):
        candidate = run_case(case, TapePolicy(tape[:limit]), guarded=True, max_steps=limit, few_shots=FEW_SHOTS)
        if candidate.final == final and candidate.audit == audit:
            episode = candidate
            if episode.trace:
                episode.trace[-1].pop("guard_terminal_after_last_step", None)
            for step, raw in zip(episode.trace, tape):
                step["decision_seconds"] = raw["decision_seconds"]
            break
    aligned = episode is not None or not audit
    if episode is None:
        episode = ScopedEpisode(case, [], initial, final=final, audit=audit)
    episode.outcome, episode.response, episode.terminal_source = status, None, status
    return {**exported(episode, case), "partial_proposal_tape": tape, "partial_audit_match": aligned}


def run_split(out: Path, split: str, cases: list, config: dict, freeze: str | None) -> None:
    base = out / split
    base.mkdir()
    write_once(base / "run_once.json", {"started_utc": utc(), "split": split, "freeze_sha256": freeze})
    end = perf_counter() + config["phase_seconds"][split]
    context = mp.get_context("spawn")
    for arm in config["arms"]:
        dest = base / arm
        databases = dest / "sqlite"
        databases.mkdir(parents=True)
        path = dest / "traces.jsonl"
        worker = pipe = None
        initialized = False
        model_runs = []
        try:
            with path.open("x", encoding="utf-8") as output:
                for index, case in enumerate(cases, 1):
                    tape, model_metadata, error = [], None, None
                    started = wall = None
                    cold = False
                    database = databases / f"{case['task_id']}.sqlite3"
                    if perf_counter() >= end:
                        status = "not_run_budget"
                        row = interrupted(case, tape, database, status)
                    else:
                        status = "completed"
                        try:
                            if worker is None:
                                pipe, child = context.Pipe()
                                worker = context.Process(target=arm_worker, args=(child, arm, config), daemon=True)
                                load_started = perf_counter()
                                worker.start()
                                child.close()
                                kind, value = receive(pipe, min(end, load_started + config["model_load_seconds"]))
                                if kind != "ready":
                                    raise RuntimeError(f"model load {value}")
                                model_runs.append({"first_task": case["task_id"], "wall_seconds": perf_counter() - load_started,
                                                   "model": value, "observed_peak_model": value})
                                initialized = False
                            cold = not initialized
                            initialized = True
                            started = perf_counter()
                            deadline = min(end, started + config["task_seconds"])
                            pipe.send((case, database))
                            while True:
                                kind, value = receive(pipe, deadline)
                                if kind == "proposal":
                                    tape.append(value)
                                elif kind == "done":
                                    row, model_metadata = value["episode"], value["model"]
                                    wall = round(perf_counter() - started, 6)
                                    model_runs[-1]["observed_peak_model"] = model_metadata
                                    break
                                else:
                                    raise RuntimeError(str(value))
                        except (TimeoutError, RuntimeError, OSError) as exc:
                            error = str(exc)
                            if started is not None:
                                wall = round(perf_counter() - started, 6)
                            status = ("wall_timeout" if isinstance(exc, TimeoutError) and started is not None
                                      else "runtime_error")
                            stop_worker(worker, pipe)
                            worker = pipe = None
                            row = interrupted(case, tape, database, status)
                    row.update(runtime_status=status, wall_seconds=wall, cold_first_task=cold,
                               model_metadata=model_metadata, runtime_error=error,
                               database=(str(database.relative_to(base)) if database.exists() else None))
                    output.write(encode(row) + "\n")
                    output.flush()
                    print(f"{split}/{arm} {index}/{len(cases)} {case['task_id']} "
                          f"{row['outcome']} ({row['terminal_source']}) {wall}s", flush=True)
        finally:
            stop_worker(worker, pipe)
        write_once(dest / "run.json", {"tasks": len(cases), "trace_sha256": sha(path),
                                       "model_runs": model_runs, "freeze_sha256": freeze})


def trace_without_time(steps: list) -> list:
    return [{key: value for key, value in row.items() if key != "decision_seconds"} for row in steps]


def replay(case: dict, row: dict, config: dict, split_path: Path) -> None:
    saved_path = row["database"]
    if saved_path:
        state, audit = inspect_sqlite(case, split_path / saved_path)
        check((state, audit), (row["final_state"], row["audit"]), f"{case['task_id']} reopened SQLite")
    if row["runtime_status"] != "completed":
        return
    tape = [{"raw": step["raw"], "usage": {key: step["generation"][key] for key in ("prompt_tokens", "generated_tokens")},
             "generation": step["generation"]} for step in row["trace"]]
    episode = run_case(case, TapePolicy(tape), guarded=config["guarded"],
                       max_steps=config["max_steps"], few_shots=FEW_SHOTS)
    rerun = exported(episode, case)
    for key in rerun.keys() - {"trace", "elapsed_seconds"}:
        check(rerun[key], row[key], f"{case['task_id']} replay {key}")
    check(trace_without_time(rerun["trace"]), trace_without_time(row["trace"]), f"{case['task_id']} replay decisions")


def analyze(out: Path, split: str, cases: list, config: dict, freeze: str | None) -> dict:
    base = out / split
    groups, traces = {}, {}
    for arm in config["arms"]:
        directory = base / arm
        path = directory / "traces.jsonl"
        marker = read_json(directory / "run.json")
        rows = read_jsonl(path)
        check((len(cases), sha(path), freeze), (marker["tasks"], marker["trace_sha256"], marker["freeze_sha256"]),
              f"{split}/{arm} completion fingerprint")
        check([c["task_id"] for c in cases], [row["task_id"] for row in rows], "paired task order")
        details = []
        for case, row in zip(cases, rows, strict=True):
            replay(case, row, config, base)
            metrics = episode_metrics(reconstruct(case, row), config["max_steps"])
            details.append({"task_id": case["task_id"], "family": case["composition_id"], "metrics": metrics})
        traces[arm] = rows
        groups[arm] = details
        metrics_path = directory / "metrics.jsonl"
        if metrics_path.exists():
            check(read_jsonl(metrics_path), details, f"{split}/{arm} per-task metrics")
        else:
            write_jsonl(metrics_path, details)
    result = {"split": split, "freeze_sha256": freeze, "tasks_per_arm": len(cases),
              **compare(cases, groups, traces, config)}
    path = base / "comparison.json"
    if path.exists():
        check(read_json(path), json.loads(json.dumps(result)), f"{split} comparison")
    else:
        write_json(path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("data", "preflight", "dev", "freeze", "final", "verify"))
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(ROOT / "results") or out == ROOT / "results/assets.json":
        parser.error("Output must stay inside v6/results.")
    before = check_protected()
    out.mkdir(parents=True, exist_ok=True)
    tasks = load_data(out)
    if args.phase == "data":
        print(f"frozen case families: {out / 'data_freeze.json'}", flush=True)
        return
    if not TEMPLATE_PROBE.is_file():
        parser.exit(2, "Missing local native chat template probe. Run model_local.py template-probe first.\n")
    template = read_json(TEMPLATE_PROBE)
    check(sha(CANDIDATE / "tokenizer_config.json"), template["tokenizer_config_sha256"], "native template source")
    if args.phase == "preflight":
        after = check_protected()
        audit = {"protected": after, "case_counts": {split: len(cases) for split, cases in tasks.items()},
                 "template_probe_sha256": sha(TEMPLATE_PROBE), "candidate_gate_passed": template["supported"] is True,
                 "formal_runs_present": {split: (out / split).exists() for split in SPLITS},
                 "checked_utc": utc()}
        write_json(out / "preflight_verification.json", audit)
        print(f"Archive verification complete. Native thinking switch supported: {audit['candidate_gate_passed']}.")
        return
    if template["supported"] is not True:
        parser.exit(2, f"Candidate template gate failed: {template['blocker']}\n"
                       f"Details: {TEMPLATE_PROBE}\n")
    for key, value in {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                       "PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false",
                       "HF_HOME": str(ROOT / "hf-cache")}.items():
        os.environ[key] = value
    cfg = read_json(CONFIG_PATH)
    manifest = identity(out, cfg)
    dev_lock = out / "protocol_registration.json"
    freeze_path = out / "final_freeze.json"
    if args.phase == "dev":
        if freeze_path.exists():
            raise RuntimeError("Final lock already exists; development is closed.")
        write_once(dev_lock, {"registered_utc": utc(), "identity": manifest})
        run_split(out, "dev", tasks["dev"], cfg, None)
        analyze(out, "dev", tasks["dev"], cfg, None)
    else:
        check(read_json(dev_lock)["identity"], manifest, "registered protocol")
        dev_comp = out / "dev/comparison.json"
        lock = {"identity": manifest, "dev_comparison_sha256": sha(dev_comp),
                "dev_trace_sha256": {arm: sha(out / "dev" / arm / "traces.jsonl") for arm in cfg["arms"]}}
        if args.phase == "freeze":
            write_once(freeze_path, {"lock": lock, "frozen_utc": utc()})
        else:
            check(read_json(freeze_path)["lock"], lock, "final lock")
            final_sha = sha(freeze_path)
            if args.phase == "final":
                run_split(out, "final", tasks["final"], cfg, final_sha)
            else:
                analyze(out, "dev", tasks["dev"], cfg, None)
            analyze(out, "final", tasks["final"], cfg, final_sha)
    after = check_protected()
    write_json(out / "protection_check.json", {"verified": True, "before": before, "after": after,
                                               "phase": args.phase, "checked_utc": utc()})
    print(f"{args.phase} complete; protected {sum(after.values())} original files.", flush=True)


if __name__ == "__main__":
    main()
