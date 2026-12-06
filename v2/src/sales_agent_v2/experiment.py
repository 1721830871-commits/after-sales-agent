"""Preserve v1 execution and run a frozen local four-arm factorial experiment."""
from __future__ import annotations

import argparse
import gc
import hashlib
from importlib.metadata import version
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from sales_agent.evaluation import SCORING_VERSION, score
from sales_agent.experiment import FEW_SHOTS, read_jsonl, write_json
from sales_agent.runner import SYSTEM_PROMPT, encode, run_episode

from .pairing import paired_statistics


ROOT = Path(__file__).resolve().parents[2]
V1 = ROOT.parent
PRODUCT = V1.parent / "product-recommendation"
PROTOCOL = ROOT / "configs/protocol.json"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def hashes(directory: Path, *, omit_v2: bool = False) -> dict:
    return {
        str(path.relative_to(directory)): sha(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
        and not any(part == "__pycache__" or part == ".DS_Store" or (omit_v2 and part == "v2")
                    for part in path.relative_to(directory).parts)
    }


def protected(out: Path) -> dict:
    path = out / "protected_hashes.json"
    snapshot = {"v1": hashes(V1, omit_v2=True), "product_recommendation": hashes(PRODUCT)}
    if path.is_file():
        if snapshot != json.loads(path.read_text(encoding="utf-8")):
            raise RuntimeError("Protected project fingerprint changed.")
    else:
        write_json(path, snapshot)
    return {"v1_files": len(snapshot["v1"]), "product_files": len(snapshot["product_recommendation"])}


def protocol_setup(model: Path, out: Path) -> tuple[dict, dict, dict[str, list[dict]]]:
    config = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    prompt_sha = hashlib.sha256((SYSTEM_PROMPT + "\n\n" + FEW_SHOTS).encode()).hexdigest()
    adapter = V1 / "results/adapter/adapters.safetensors"
    assets = {
        "prompt_sha256": prompt_sha,
        "model_sha256": sha(model / "model.safetensors"),
        "adapter_sha256": sha(adapter),
        "scoring_version": SCORING_VERSION,
    }
    for key, value in assets.items():
        if config[key] != value:
            raise ValueError(f"v1 {key} does not match the frozen protocol")
    data_dir = ROOT / "data"
    tasks = {split: read_jsonl(data_dir / (split + ".jsonl")) for split in ("dev", "final")}
    data_manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    for split, cases in tasks.items():
        declared = data_manifest["splits"][split]
        if declared["sha256"] != sha(data_dir / (split + ".jsonl")) or declared["cases"] != len(cases):
            raise ValueError(f"Frozen {split} fixtures do not agree with the data manifest.")
    families = {
        split: sorted({task.get("family") or task["scenario"] for task in cases})
        for split, cases in tasks.items()
    }
    if set(families["dev"]).intersection(families["final"]):
        raise ValueError("Development and final case families overlap.")
    ids = [task["task_id"] for cases in tasks.values() for task in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate task ids.")
    identity = {
        **assets,
        "protocol_sha256": sha(PROTOCOL),
        "data_sha256": {name: sha(data_dir / name) for name in ("dev.jsonl", "final.jsonl", "manifest.json")},
        "families": families,
        "counts": {split: len(cases) for split, cases in tasks.items()},
        "v1_source_sha256": hashes(V1 / "src"),
        "model_tokenizer_config_sha256": {
            name: sha(model / name) for name in ("config.json", "generation_config.json",
                                               "tokenizer.json", "tokenizer_config.json")
        },
        "adapter_control_sha256": sha(V1 / "results/adapter/adapter_config.json"),
        "runtime": {name: version(name) for name in ("mlx", "mlx-lm", "transformers", "numpy")},
    }
    manifest = out / "experiment.json"
    if manifest.is_file():
        registered = json.loads(manifest.read_text(encoding="utf-8"))
        if registered["identity"] != identity:
            raise ValueError("Experiment inputs changed. A fresh output directory is required.")
    else:
        write_json(manifest, {"identity": identity, "registered_utc": utc_now(),
                              "budget": {"max_steps": config["max_steps"], "max_tokens": config["max_tokens"]}})
    return config, identity, tasks


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Metered:
    """Record inference metadata only. The output reaches v1 byte for byte."""

    def __init__(self, model, max_tokens: int):
        self.model = model
        self.max_tokens = max_tokens
        self.last_usage: dict = {}
        self.steps: list[dict] = []

    def generate(self, messages: list[dict[str, str]]) -> str:
        raw = self.model.generate(messages)
        self.last_usage = dict(self.model.last_usage)
        metadata = {**self.last_usage, "finish_reason": self.model.last_finish_reason, "max_tokens": self.max_tokens}
        if hasattr(self.model, "last_constraint"):
            metadata["constraint"] = dict(self.model.last_constraint)
        self.steps.append(metadata)
        return raw


def registered_rows(path: Path, *, allow_recover: bool) -> list[dict]:
    if not path.is_file():
        return []
    raw = path.read_bytes()
    complete = raw.rfind(b"\n") + 1
    if complete != len(raw):
        if not allow_recover:
            raise ValueError("Incomplete trace file.")
        with path.open("rb+") as stream:
            stream.truncate(complete)
    return list(map(json.loads, raw[:complete].splitlines()))


def run_arm(split: str, arm: str, cases: list[dict], model_path: Path, out: Path, config: dict) -> list[dict]:
    from .diagnostics import diagnose, summarize_diagnostics

    directory = out / split / arm
    directory.mkdir(parents=True, exist_ok=True)
    trace_path = directory / "traces.jsonl"
    done_path = directory / "complete.json"
    counts = registered_rows(trace_path, allow_recover=not done_path.exists())
    ids = [task["task_id"] for task in cases]
    if [row["task_id"] for row in counts] != ids[:len(counts)]:
        raise ValueError("Trace prefix does not match registered task sequence.")
    if done_path.is_file():
        manifest = json.loads(done_path.read_text(encoding="utf-8"))
        if len(counts) != len(cases) or manifest["trace_sha256"] != sha(trace_path):
            raise ValueError("Completed trace manifest disagrees with the results.")
        return counts

    if len(counts) != len(cases):
        adapter = V1 / "results/adapter" if arm.startswith("lora") else None
        if arm.endswith("_schema"):
            from .decoder import ConstrainedLocalModel
            backend = ConstrainedLocalModel(model_path, adapter_path=adapter, max_tokens=config["max_tokens"])
        else:
            from sales_agent.model import LocalModel
            backend = LocalModel(model_path, adapter_path=adapter, max_tokens=config["max_tokens"])
        with trace_path.open("a", encoding="utf-8") as stream:
            for case in cases[len(counts):]:
                meter = Metered(backend, config["max_tokens"])
                episode = run_episode(case, meter, max_steps=config["max_steps"], few_shots=FEW_SHOTS)
                for step, generated in zip(episode.trace, meter.steps, strict=True):
                    step["generation"] = generated
                result = {
                    **episode.export(),
                    "family": case.get("family") or case["scenario"],
                    "score": score(episode), "diagnostics": diagnose(episode),
                }
                stream.write(encode(result) + "\n")
                stream.flush()
                counts.append(result)
                print(f"{split}/{arm} {len(counts)}/{len(cases)} {case['task_id']} "
                      f"{'PASS' if result['score']['success'] else 'FAIL'} {episode.elapsed_seconds:.2f}s", flush=True)
        del meter, backend
        gc.collect()
        import mlx.core as mx
        mx.clear_cache()
    write_json(directory / "summary.json", summarize_diagnostics(counts))
    write_json(done_path, {"tasks": len(counts), "trace_sha256": sha(trace_path), "completed_utc": utc_now()})
    return counts


def combine_split(split: str, arms: dict[str, list[dict]], tasks: list[dict], out: Path, config: dict) -> None:
    from .diagnostics import summarize_diagnostics

    combined = {
        "split": split, "arms": {name: summarize_diagnostics(rows) for name, rows in arms.items()},
        "paired": paired_statistics(arms, tasks, **config["bootstrap"]),
    }
    path = out / split / "comparison.json"
    if path.is_file():
        if json.loads(path.read_text(encoding="utf-8")) != combined:
            raise RuntimeError(f"Recorded {split} comparison changed.")
    else:
        write_json(path, combined)


def freeze(out: Path, identity: dict, config: dict) -> None:
    from .decoder import decoder_contract

    hashes_dev = {}
    for arm in config["arms"]:
        arm_dir = out / "dev" / arm
        marker = json.loads((arm_dir / "complete.json").read_text(encoding="utf-8"))
        if marker["trace_sha256"] != sha(arm_dir / "traces.jsonl"):
            raise RuntimeError("Development result and manifest differ.")
        hashes_dev[arm] = marker["trace_sha256"]
    lock_path = out / "final_freeze.json"
    lock = {
        "identity": identity, "dev_trace_sha256": hashes_dev,
        "dev_comparison_sha256": sha(out / "dev/comparison.json"),
        "v2_source_sha256": hashes(ROOT / "src"), "decoder_contract": decoder_contract(),
    }
    if lock_path.is_file():
        registered = json.loads(lock_path.read_text(encoding="utf-8"))
        if registered["lock"] != lock:
            raise RuntimeError("Final evaluation was already frozen with different inputs/code.")
    else:
        if (out / "final").exists():
            raise RuntimeError("Final results already exist without a protocol freeze.")
        write_json(lock_path, {"frozen_utc": utc_now(), "lock": lock})
        print("Final experiment frozen before any final inference.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Directory with the v1 Qwen model")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--phase", choices=("all", "legacy", "dev", "final"), default="all")
    parser.add_argument("--arm", choices=("base_raw", "base_schema", "lora_raw", "lora_schema"))
    args = parser.parse_args()
    if args.arm and args.phase != "dev":
        parser.error("--arm is only supported on dev")
    args.out = args.out.resolve()
    if not args.out.is_relative_to(ROOT):
        parser.error("Outputs must stay within the isolated v2 directory")
    before = protected(args.out)
    if args.phase in ("all", "legacy"):
        from .diagnostics import audit_legacy
        write_json(args.out / "legacy_replay.json", audit_legacy(V1))
        print("Legacy audit finished.", flush=True)
    if args.phase == "legacy":
        return
    config, identity, tasks = protocol_setup(args.model, args.out)
    if args.phase in ("all", "dev"):
        if (args.out / "final_freeze.json").exists():
            raise RuntimeError("Development is closed after final freeze.")
        names = [args.arm] if args.arm else config["arms"]
        rows = {arm: run_arm("dev", arm, tasks["dev"], args.model, args.out, config) for arm in names}
        if not args.arm:
            combine_split("dev", rows, tasks["dev"], args.out, config)
    if args.phase in ("all", "final"):
        freeze(args.out, identity, config)
        rows = {arm: run_arm("final", arm, tasks["final"], args.model, args.out, config)
                for arm in config["arms"]}
        combine_split("final", rows, tasks["final"], args.out, config)
    after = protected(args.out)
    write_json(args.out / "protection_check.json", {
        "before": before, "after": after, "verified_unchanged": True, "checked_utc": utc_now(),
    })


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
