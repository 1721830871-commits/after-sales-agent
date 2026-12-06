"""Resume a verified, frozen LoRA in a new v12-only training directory."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
from shutil import disk_usage
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
BASE = PROJECT.parents[1] / "work/model-download/qwen2.5-0.5b-instruct"
START = PROJECT / "results/adapter"
CONFIG = ROOT / "train/settings.json"
sys.path.insert(0, str(PROJECT / "src"))

from sales_agent.model import _assistant_loss
from sales_agent.runner import encode, parse_action


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value, *, fresh=True):
    with path.open("x" if fresh else "w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def utc():
    return datetime.now(timezone.utc).isoformat()


def local_environment(folder):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      HF_HOME=str(folder / "hf-cache"), TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")


def preflight(out):
    import mlx.core as mx

    expected = read(PROJECT / "v4/results/experiment.json")["identity"]
    base_paths = {name: sha(BASE / name) for name in sorted(expected["tokenizer_sha256"])}
    if base_paths != expected["tokenizer_sha256"]:
        raise RuntimeError("Frozen native tokenizer or base metadata mismatch")
    base_paths["model.safetensors"] = sha(BASE / "model.safetensors")
    start = {name: sha(START / name) for name in ("adapter_config.json", "adapters.safetensors")}
    pair = (base_paths["model.safetensors"], start["adapters.safetensors"], start["adapter_config.json"])
    if pair != (expected["model_sha256"], expected["adapter_sha256"], expected["adapter_config_sha256"]):
        raise RuntimeError("Frozen model or adaptation checkpoint mismatch")
    hardware = mx.device_info()
    free = disk_usage(out).free
    if not mx.metal.is_available() or hardware["max_recommended_working_set_size"] < 6 * 10**9 or free < 10**8:
        raise RuntimeError("Local Metal, working memory or disk space insufficient")
    pressure = subprocess.run(["/usr/bin/memory_pressure", "-Q"], check=True, text=True, capture_output=True).stdout.strip()
    record = {"versions": {name: version(name) for name in ("mlx", "mlx-lm", "transformers", "huggingface-hub")},
              "metal_active": mx.metal.is_available(), "device": hardware, "memory_pressure_query": pressure,
              "free_disk_bytes": free, "local_base": str(BASE), "starting_adapter": str(START),
              "base_sha256": base_paths, "starting_adapter_sha256": start, "checked_utc": utc()}
    path = out / "preflight.json"
    if path.exists():
        old = read(path)
        for key in ("base_sha256", "starting_adapter_sha256", "device", "versions"):
            if record[key] != old[key]:
                raise RuntimeError(f"Preflight changed: {key}")
    else:
        write(path, record)
    print(f"Preflight: {hardware['device_name']}, {hardware['memory_size']} bytes RAM, {free} bytes free disk", flush=True)
    return record


def encode_split(path, tokenizer, config, *, train):
    expected_roles = ("system", "user")
    encoded, seen, proofs = [], set(), []
    eot = tokenizer.convert_tokens_to_ids("<|im_end|>")
    actual_eos = sorted(tokenizer.eos_token_ids)
    if eot not in actual_eos:
        raise RuntimeError("The assistant separator is not an actual generation stop token")
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        messages = row["messages"]
        if not isinstance(messages, list) or len(messages) < 2 or len(messages) % 2:
            raise ValueError(f"{row['task_id']} invalid turn count")
        roles = tuple(m["role"] for m in messages)
        if roles[:2] != expected_roles or roles[2:] != ("assistant", "user") * ((len(messages)-2)//2):
            raise ValueError(f"{row['task_id']} invalid conversational roles")
        if any(set(m) != {"role", "content"} or not isinstance(m["content"], str) for m in messages):
            raise ValueError("Only visible role/content may reach the tokenizer")
        label = row["label"] if train else row.get("label", row["acceptable_actions"][0])
        if label not in row["acceptable_actions"] or parse_action(encode(label)) != label:
            raise ValueError(f"{row['task_id']} label is not in the frozen action set")
        label_text = encode(label)
        prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
        full = tokenizer.apply_chat_template([*messages, {"role": "assistant", "content": label_text}],
                                               tokenize=True, add_generation_prompt=False, return_dict=False)
        offset = len(prompt)
        if full[:offset] != prompt or not 0 < offset < len(full) <= config["max_seq_length"]:
            raise ValueError(f"{row['task_id']} would be truncated or has a mismatched template")
        digest = sha256(encode(prompt).encode()).hexdigest()
        if digest in seen:
            raise ValueError(f"{row['task_id']} duplicates a tokenized prefix")
        seen.add(digest)
        suffix = full[offset:]
        decoded = tokenizer.decode(suffix, skip_special_tokens=False)
        if decoded != label_text + "<|im_end|>\n" or suffix.count(eot) != 1:
            raise ValueError(f"{row['task_id']} does not mask the exact assistant completion and EOT")
        encoded.append((full, offset))
        proofs.append({"task_id": row["task_id"], "prompt_tokens_masked": offset, "supervised_tokens": len(suffix),
                       "prompt_sha256": digest, "native_supervised_ids": suffix, "eot_token_id": eot,
                       "assistant_label": label_text, "decoded_supervised_suffix": decoded,
                       "sequence_tokens": len(full)})
    if not proofs or len(proofs) % config["batch_size"]:
        raise ValueError("Each split must contain a nonempty integer count of complete batches")
    stats = {"examples": len(proofs), "sha256": sha(path), "label_method": "frozen action label" if train else "frozen label or first acceptable action",
             "total_sequence_tokens": sum(row["sequence_tokens"] for row in proofs),
             "total_context_tokens_masked": sum(row["prompt_tokens_masked"] for row in proofs),
             "total_supervised_tokens": sum(row["supervised_tokens"] for row in proofs),
             "max_sequence_tokens": max(row["sequence_tokens"] for row in proofs),
             "max_supervised_tokens": max(row["supervised_tokens"] for row in proofs),
             "eos_ids": actual_eos, "eot_id": eot, "truncated": 0, "duplicates": 0}
    return encoded, stats, proofs


def probe_mask(target_width):
    import mlx.core as mx
    import mlx.nn as nn

    class Projection:
        args = SimpleNamespace(tie_word_embeddings=False)

        def __init__(self, scores):
            self.scores = scores

        def model(self, supplied_tokens):
            return self.scores[:, :supplied_tokens.shape[1], :]

        def lm_head(self, hidden):
            return hidden

    data = mx.array([[3, 4, 5, 6, 7, 0, 0], [2, 3, 4, 5, 6, 7, 0]])
    boundaries = mx.array([[2, 5], [4, 6]])
    scores = (mx.arange(2 * 7 * 8).astype(mx.float32).reshape(2, 7, 8) % 11) / 11
    actual = _assistant_loss(target_width)
    loss, count = actual(Projection(scores), data, boundaries)
    expected_logits = mx.stack([scores[0, 1], scores[0, 2], scores[0, 3], scores[1, 3], scores[1, 4]])
    expected_labels = mx.array([5, 6, 7, 6, 7])
    manual = nn.losses.cross_entropy(expected_logits, expected_labels).mean()
    gradients = mx.grad(lambda x: actual(Projection(x), data, boundaries)[0])(scores)
    active = (mx.abs(gradients).sum(axis=-1) > 0).tolist()
    expected = [[False, True, True, True, False, False, False], [False, False, False, True, True, False, False]]
    if active != expected or count.item() != len(expected_labels) or abs(loss.item() - manual.item()) > 1e-6:
        raise RuntimeError("Actual training loss/gradient failed the packed-token mask test")
    return {"algorithm": "archived optimized assistant loss, independent manual Causal CE and gradient probe",
            "tokens": data.tolist(), "target_segment_offsets": boundaries.tolist(),
            "active_prediction_positions": active, "manual_expected_positions": expected,
            "supervised_targets": expected_labels.tolist(), "actual_count": count.item(),
            "actual_loss": loss.item(), "manual_loss": manual.item()}


def fit(out, data, cfg, freeze):
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.tuner import TrainingArgs, evaluate, linear_to_lora_layers, train
    from mlx_lm.tuner.callbacks import TrainingCallback
    import numpy as np

    started = perf_counter()
    assets = preflight(out)
    np.random.seed(cfg["seed"])
    mx.random.seed(cfg["seed"])
    mx.reset_peak_memory()
    model, tokenizer = load(str(BASE), trust_remote_code=False,
                            tokenizer_config={"trust_remote_code": False, "local_files_only": True})
    training, train_counts, train_proofs = encode_split(data / "train.jsonl", tokenizer, cfg, train=True)
    validation, dev_counts, dev_proofs = encode_split(data / "dev.jsonl", tokenizer, cfg, train=False)
    if (len(training), len(validation)) != (84, 16):
        raise RuntimeError("Expected the preregistered train/dev counts")
    module_args = read(START / "adapter_config.json")
    if model.model_type != "qwen2" or module_args["fine_tune_type"] != "lora":
        raise RuntimeError("Expected native Qwen2 LoRA")
    model.freeze()
    linear_to_lora_layers(model, module_args["num_layers"], module_args["lora_parameters"])
    old = mx.load(str(START / "adapters.safetensors"))
    before = dict(tree_flatten(model.trainable_parameters()))
    if set(before) != set(old) or any(before[k].shape != old[k].shape or before[k].dtype != old[k].dtype for k in old):
        raise RuntimeError("Training layout does not exactly match the prior adapter")
    model.load_weights(list(old.items()), strict=False)
    resumed = dict(tree_flatten(model.trainable_parameters()))
    if not all(mx.array_equal(resumed[k], old[k]).item() for k in old):
        raise RuntimeError("Adapter start was not tensor-for-tensor exact")
    width = max(train_counts["max_supervised_tokens"], dev_counts["max_supervised_tokens"])
    target_loss = _assistant_loss(width)
    proof = probe_mask(width)
    adapter = out / "adapter"
    adapter.mkdir()
    write(adapter / "adapter_config.json", module_args)
    write(out / "mask_audit.json", {"tested_training_loss": proof, "train": train_proofs, "dev": dev_proofs})
    metadata = {"status": "running", "versions": assets["versions"], "settings": cfg,
                "training_config_sha256": sha(CONFIG), "frozen_protocol_sha256": sha(freeze),
                "base_sha256": assets["base_sha256"], "starting_adapter_sha256": assets["starting_adapter_sha256"],
                "verified_exact_resumed_adapter_tensor_count": len(old),
                "trainable_parameters": sum(value.size for value in resumed.values()),
                "total_parameters": sum(value.size for _, value in tree_flatten(model.parameters())),
                "train": train_counts, "dev": dev_counts}
    status_path = adapter / "training_run.json"
    write(status_path, metadata)
    fixed = cfg["checkpoint"]["step"]
    optimizer = optim.AdamW(learning_rate=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    with (adapter / "training_metrics.jsonl").open("x", encoding="utf-8") as stream:
        class Metrics(TrainingCallback):
            def __init__(self):
                self.train_marks = []

            def record(self, split, info):
                stream.write(json.dumps({"split": split, **info}) + "\n")
                stream.flush()

            def on_train_loss_report(self, info):
                if not math.isfinite(info["train_loss"]):
                    raise RuntimeError(f"Nonfinite train loss at step {info['iteration']}")
                self.record("train", info)
                self.train_marks.append(info)

            def on_val_loss_report(self, info):
                if not math.isfinite(info["val_loss"]):
                    raise RuntimeError(f"Nonfinite validation loss at step {info['iteration']}")
                self.record("dev", info)

        callback = Metrics()
        train(model, optimizer, training, validation, TrainingArgs(
            batch_size=cfg["batch_size"], iters=fixed, val_batches=-1,
            steps_per_report=cfg["steps_per_report"], steps_per_eval=cfg["steps_per_eval"], steps_per_save=fixed + 1,
            adapter_file=adapter / "adapters.safetensors", max_seq_length=cfg["max_seq_length"],
            grad_accumulation_steps=cfg["grad_accumulation_steps"]), target_loss, training_callback=callback)
        actual = optimizer.state["step"].item()
        if actual != fixed or callback.train_marks[-1]["iteration"] != fixed:
            raise RuntimeError("Optimizer did not reach the preregistered step")
        dev_loss = evaluate(model, validation, cfg["batch_size"], -1, cfg["max_seq_length"], target_loss)
        callback.on_val_loss_report({"iteration": fixed, "val_loss": dev_loss})
    selected = mx.load(str(adapter / "adapters.safetensors"))
    if set(selected) != set(old) or any(selected[k].shape != old[k].shape or selected[k].dtype != old[k].dtype for k in old):
        raise RuntimeError("Final LoRA tensor names, shapes or precision changed")
    deltas = []
    for name in sorted(old):
        difference = (selected[name].astype(mx.float32) - old[name].astype(mx.float32))
        deltas.append({"name": name, "nonzero_values": (difference != 0).sum().item(),
                       "max_abs": mx.abs(difference).max().item(), "l2": mx.linalg.norm(difference).item()})
    if not any(delta["nonzero_values"] for delta in deltas) or any(not math.isfinite(d["l2"]) for d in deltas):
        raise RuntimeError("Selected adapter has no finite learned weight changes")
    if sha(START / "adapters.safetensors") != assets["starting_adapter_sha256"]["adapters.safetensors"]:
        raise RuntimeError("Own source checkpoint changed")
    metadata.update(status="complete", completed_optimizer_steps=actual, checkpoint_selection_step=fixed,
                    final_dev_token_mean_loss=dev_loss, elapsed_worker_seconds=round(perf_counter() - started, 4),
                    peak_mlx_bytes=mx.get_peak_memory(), adapter_weights_sha256=sha(adapter / "adapters.safetensors"),
                    adapter_config_sha256=sha(adapter / "adapter_config.json"),
                    trained_supervised_tokens=callback.train_marks[-1]["trained_tokens"],
                    train_samples_seen_including_repeats=actual * cfg["batch_size"], parameter_deltas=deltas,
                    changed_adapter_tensors=sum(d["nonzero_values"] > 0 for d in deltas),
                    final_adapter_layout_exactly_matches_source=True)
    write(status_path, metadata, fresh=False)
    print(f"Completed {actual} optimizer updates, dev loss {dev_loss:.6f}, peak {metadata['peak_mlx_bytes']} bytes", flush=True)


def check_registration(data, cfg, freeze):
    if not freeze.is_file() or not freeze.is_relative_to(ROOT):
        raise ValueError("Supply a frozen local v12 protocol JSON")
    identity = read(freeze)["identity"]
    hashes = identity["input_sha256"]
    inputs = {f"data/{name}": data / name for name in ("train.jsonl", "dev.jsonl", "final.jsonl", "e2e.jsonl")}
    inputs["train/settings.json"] = CONFIG
    inputs["train/train_targeted.py"] = Path(__file__).resolve()
    for relative, path in inputs.items():
        if sha(path) != hashes[relative]:
            raise RuntimeError(f"Frozen source changed: {relative}")
    rule = identity["checkpoint_rule"]
    if (rule["selected_checkpoint_step"], rule["max_total_optimizer_steps"], rule["max_wall_seconds"]) != (
        cfg["checkpoint"]["step"], cfg["total_optimizer_steps_cap"], cfg["wall_seconds_cap"]
    ):
        raise RuntimeError("Frozen checkpoint rule differs from training budget")


def train_supervised(out, data, cfg, freeze):
    start = perf_counter()
    check_registration(data, cfg, freeze)
    mark = out / "attempt.json"
    write(mark, {"started_utc": utc(), "protocol_lock_sha256": sha(freeze), "settings_sha256": sha(CONFIG),
                 "optimizer_updates_planned": cfg["checkpoint"]["step"],
                 "wall_seconds_cap": cfg["wall_seconds_cap"]})
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "worker", "--out", str(out),
               "--data", str(data), "--freeze", str(freeze)]
    with (out / "worker.log").open("x", encoding="utf-8") as logfile:
        process = subprocess.Popen(command, stdout=logfile, stderr=subprocess.STDOUT, cwd=ROOT)
        try:
            exit_code = process.wait(timeout=max(1, cfg["wall_seconds_cap"] - 6 - (perf_counter() - start)))
        except BaseException as error:
            process.terminate()
            try:
                process.wait(3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            write(out / "completion.json", {"status": "safely_stopped", "cause": str(error),
                                             "elapsed_wall_seconds": round(perf_counter() - start, 4)})
            raise
    if exit_code:
        write(out / "completion.json", {"status": "failed", "exit_code": exit_code,
                                         "elapsed_wall_seconds": round(perf_counter() - start, 4)})
        raise RuntimeError(f"Training worker exited {exit_code}; inspect {out / 'worker.log'}")
    metadata = read(out / "adapter/training_run.json")
    if metadata["status"] != "complete" or metadata["completed_optimizer_steps"] != cfg["checkpoint"]["step"]:
        raise RuntimeError("Training worker did not produce the selected checkpoint")
    write(out / "completion.json", {"status": "complete", "elapsed_wall_seconds": round(perf_counter() - start, 4),
                                    "optimizer_updates_completed": metadata["completed_optimizer_steps"],
                                    "selected_adapter_sha256": metadata["adapter_weights_sha256"]})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("preflight", "train", "worker"))
    cli.add_argument("--out", type=Path, default=ROOT / "train")
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--freeze", type=Path, default=ROOT / "results/experiment/frozen_protocol.json")
    args = cli.parse_args()
    out, data, freeze = (path.resolve() for path in (args.out, args.data, args.freeze))
    if not out.is_relative_to(ROOT / "train") or not data.is_relative_to(ROOT):
        cli.error("Training outputs and datasets must remain in v12")
    out.mkdir(parents=True, exist_ok=True)
    local_environment(out)
    cfg = read(CONFIG)
    fixed = cfg["checkpoint"]["step"]
    if not 0 < fixed <= cfg["total_optimizer_steps_cap"] <= 150 or cfg["wall_seconds_cap"] > 1500:
        cli.error("Training exceeds the fixed total budget")
    if args.phase == "preflight":
        preflight(out)
    elif args.phase == "train":
        train_supervised(out, data, cfg, freeze)
    else:
        if read(out / "attempt.json")["protocol_lock_sha256"] != sha(freeze):
            raise RuntimeError("Worker does not match the frozen attempt")
        check_registration(data, cfg, freeze)
        fit(out, data, cfg, freeze)


if __name__ == "__main__":
    main()
