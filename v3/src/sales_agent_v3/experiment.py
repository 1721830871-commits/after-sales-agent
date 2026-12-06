"""Freeze and compare the v2 LoRA baseline and the scoped v3 execution guard."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

from sales_agent.experiment import FEW_SHOTS, read_jsonl, write_json, write_jsonl
from sales_agent.model import LocalModel
from sales_agent.runner import SYSTEM_PROMPT, encode
from .legacy import verify_legacy_parity
from .runner import ScopedEpisode, run_case


ROOT = Path(__file__).resolve().parents[2]
V1 = ROOT.parent
V2 = V1 / "v2"
PRODUCT = V1.parent / "product-recommendation"
CONFIG_PATH = ROOT / "configs/protocol.json"
LEGACY_SENTINELS = ("v2-final-01", "v2-final-18")


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tree(directory: Path, *, exclude_dirs: tuple[str, ...] = ()) -> dict:
    excluded = {"__pycache__", ".DS_Store", *exclude_dirs}
    return {
        str(path.relative_to(directory)): sha(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file() and not any(part in excluded for part in path.relative_to(directory).parts)
    }


def verify_protection(out: Path) -> dict:
    record = {"v1": tree(V1, exclude_dirs=("v2", "v3")), "v2": tree(V2), "product": tree(PRODUCT)}
    path = out / "protected_hashes.json"
    if path.exists():
        if read_json(path) != record:
            raise RuntimeError("A protected project's file fingerprints changed.")
    else:
        write_json(path, record)
    return {k: len(files) for k, files in record.items()}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def setup(model: Path, out: Path) -> tuple[dict, dict, dict]:
    config = read_json(CONFIG_PATH)
    data = ROOT / "data"
    manifest = read_json(data / "manifest.json")
    tasks = {}
    for split in ("dev", "final"):
        filename = data / f"{split}.jsonl"
        cases = read_jsonl(filename)
        actual_families = {case["composition_id"] for case in cases}
        declared = manifest["splits"][split]
        if declared["sha256"] != sha(filename) or declared["cases"] != len(cases) or set(declared["families"]) != actual_families:
            raise ValueError("The fixture artifact does not match its declaration.")
        tasks[split] = cases
    if set(manifest["splits"]["dev"]["families"]) & set(manifest["splits"]["final"]["families"]):
        raise ValueError("Development and final families overlap.")
    ids = [case["task_id"] for split in tasks.values() for case in split]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate case identifiers.")
    identity = {
        "model_sha256": sha(model / "model.safetensors"),
        "adapter_sha256": sha(V1 / "results/adapter/adapters.safetensors"),
        "prompt_sha256": hashlib.sha256((SYSTEM_PROMPT + "\n\n" + FEW_SHOTS).encode()).hexdigest(),
    }
    for key, value in identity.items():
        if config[key] != value:
            raise ValueError(f"Frozen v2 model protocol differs: {key}")
    identity.update({
        "config_sha256": sha(CONFIG_PATH),
        "data_sha256": {name: sha(data / name) for name in ("dev.jsonl", "final.jsonl", "manifest.json")},
        "v2_final_freeze_sha256": sha(V2 / "results/final_freeze.json"),
        "v1_src_sha256": tree(V1 / "src"),
        "tokenizer_sha256": {name: sha(model / name) for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json")},
        "adapter_config_sha256": sha(V1 / "results/adapter/adapter_config.json"),
        "runtime": {name: version(name) for name in ("mlx", "mlx-lm", "transformers", "numpy")},
    })
    path = out / "experiment.json"
    if path.exists():
        if read_json(path)["identity"] != identity:
            raise ValueError("Experiment input changed. Use a new experiment directory.")
    else:
        write_json(path, {"registered_utc": utc(), "identity": identity})
    return config, identity, tasks


class Metered:
    def __init__(self, backend: LocalModel, limit: int) -> None:
        self.backend = backend
        self.limit = limit
        self.last_usage = {}
        self.last_generation = {}

    def generate(self, messages: list[dict]) -> str:
        raw = self.backend.generate(messages)
        self.last_usage = dict(self.backend.last_usage)
        self.last_generation = {**self.last_usage, "finish_reason": self.backend.last_finish_reason,
                                "max_tokens": self.limit}
        return raw


def rows_at(path: Path, *, recover: bool) -> list[dict]:
    if not path.exists():
        return []
    contents = path.read_bytes()
    complete = contents.rfind(b"\n") + 1
    if complete != len(contents):
        if not recover:
            raise RuntimeError("Completed trajectory contains a partial row.")
        with path.open("rb+") as stream:
            stream.truncate(complete)
    return list(map(json.loads, contents[:complete].splitlines()))


def _freeze_digest(out: Path, split: str) -> str | None:
    return sha(out / "final_freeze.json") if split == "final" else None


def inference(split: str, arm: str, cases: list[dict], model: Path, out: Path, config: dict) -> None:
    directory = out / split / arm
    directory.mkdir(parents=True, exist_ok=True)
    trace_file = directory / "traces.jsonl"
    marker_file = directory / "complete.json"
    rows = rows_at(trace_file, recover=not marker_file.exists())
    ids = [case["task_id"] for case in cases]
    if [row["task_id"] for row in rows] != ids[:len(rows)]:
        raise RuntimeError("Result rows do not match the ordered task registry.")
    freeze_sha = _freeze_digest(out, split)
    if marker_file.exists():
        marker = read_json(marker_file)
        if len(rows) != len(ids) or marker["trace_sha256"] != sha(trace_file) or marker["freeze_sha256"] != freeze_sha:
            raise RuntimeError(f"Corrupted completed {split}/{arm} data.")
        return
    if len(rows) != len(ids):
        backend = LocalModel(model, adapter_path=V1 / "results/adapter", max_tokens=config["max_tokens"])
        with trace_file.open("a", encoding="utf-8") as output:
            for case in cases[len(rows):]:
                policy = Metered(backend, config["max_tokens"])
                episode = run_case(case, policy, guarded=arm == "guarded", max_steps=config["max_steps"],
                                   few_shots=FEW_SHOTS)
                ex = {
                    **episode.export(),
                    "family": case["composition_id"],
                    "terminal_source": episode.terminal_source,
                    "trusted_events": episode.trusted_events,
                }
                output.write(encode(ex) + "\n")
                output.flush()
                rows.append(ex)
                print(f"{split}/{arm} {len(rows)}/{len(ids)} {case['task_id']} "
                      f"{episode.outcome} ({episode.terminal_source}) {episode.elapsed_seconds:.2f}s", flush=True)
        del backend, policy
        gc.collect()
        import mlx.core as mx
        mx.clear_cache()
    write_json(marker_file, {"tasks": len(rows), "trace_sha256": sha(trace_file),
                             "freeze_sha256": freeze_sha, "completed_utc": utc()})


def reconstruct(case: dict, row: dict) -> ScopedEpisode:
    return ScopedEpisode(
        case, [], row["initial_state"], trace=row["trace"], outcome=row["outcome"],
        response=row["response"], elapsed_seconds=row["elapsed_seconds"], final=row["final_state"],
        audit=row["audit"], usage=row["usage"], terminal_source=row["terminal_source"],
        trusted_events=row["trusted_events"],
    )


def analyze(split: str, cases: list[dict], out: Path, config: dict) -> None:
    from .metrics import evaluate_episode, paired, summarize

    rows_by_arm = {}
    for arm in config["arms"]:
        directory = out / split / arm
        rows = read_jsonl(directory / "traces.jsonl")
        results = [
            {"task_id": row["task_id"], "family": row["family"],
             "metrics": evaluate_episode(reconstruct(case, row), max_steps=config["max_steps"])}
            for case, row in zip(cases, rows, strict=True)
        ]
        rows_by_arm[arm] = results
        write_jsonl(directory / "metrics.jsonl", results)
    merged = {
        "split": split,
        "arms": {arm: summarize(rows) for arm, rows in rows_by_arm.items()},
        "paired": paired(rows_by_arm, cases, **config["bootstrap"]),
        "freeze_sha256": _freeze_digest(out, split),
    }
    path = out / split / "comparison.json"
    if path.exists() and read_json(path) != json.loads(json.dumps(merged)):
        raise RuntimeError(f"Recomputed {split} summary differs.")
    write_json(path, merged)


def freeze(out: Path, identity: dict, config: dict) -> None:
    record = {
        "identity": identity,
        "src_sha256": tree(ROOT / "src"),
        "legacy_sha256": sha(out / "legacy_parity.json"),
        "dev_summary_sha256": sha(out / "dev/comparison.json"),
        "dev_trace_sha256": {arm: sha(out / "dev" / arm / "traces.jsonl") for arm in config["arms"]},
    }
    path = out / "final_freeze.json"
    if path.exists():
        if read_json(path)["lock"] != record:
            raise RuntimeError("Frozen result protocol or files changed.")
    else:
        if (out / "final").exists():
            raise RuntimeError("Final trajectories already exist without a freeze.")
        write_json(path, {"frozen_utc": utc(), "lock": record})
        print("Final case families, code, metrics and development traces frozen.", flush=True)


def legacy(out: Path, model: Path) -> None:
    path = out / "legacy_parity.json"
    if not path.exists():
        result = verify_legacy_parity(V1, V2, model, live_task_ids=LEGACY_SENTINELS, replay_runner=run_case)
        write_json(path, result)
        print("Archived LoRA-raw and two live sentinel traces verified.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--phase", choices=("all", "dev", "dev-infer", "final"), default="all")
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(ROOT):
        parser.error("Write outputs inside v3.")
    before = verify_protection(out)
    config, identity, tasks = setup(args.model, out)

    if args.phase in ("all", "dev", "dev-infer"):
        if (out / "final_freeze.json").exists():
            raise RuntimeError("Development is closed in this experiment directory.")
        legacy(out, args.model)
        for arm in config["arms"]:
            inference("dev", arm, tasks["dev"], args.model, out, config)
        if args.phase != "dev-infer":
            analyze("dev", tasks["dev"], out, config)
    if args.phase in ("all", "final"):
        freeze(out, identity, config)
        for arm in config["arms"]:
            inference("final", arm, tasks["final"], args.model, out, config)
        analyze("final", tasks["final"], out, config)
    after = verify_protection(out)
    write_json(out / "protection_check.json", {"verified": True, "before": before, "after": after, "checked_utc": utc()})


if __name__ == "__main__":
    main()
