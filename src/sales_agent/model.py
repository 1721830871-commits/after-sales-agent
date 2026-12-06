"""Pinned local Qwen inference and masked LoRA training on Apple Silicon."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
MODEL_WEIGHTS_SHA256 = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
MODEL_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "merges.txt",
    "vocab.json",
    "LICENSE",
    "model.safetensors",
)


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def fetch_model(output: Path) -> None:
    """Download the exact public checkpoint, verify the shard and publish its provenance."""
    output.mkdir(parents=True, exist_ok=True)
    for name in MODEL_FILES:
        target = output / name
        weights = name == "model.safetensors"
        if target.is_file() and (
            target.stat().st_size > 0
            and (not weights or _sha256(target) == MODEL_WEIGHTS_SHA256)
        ):
            continue
        pending = output / (name + ".download")
        url = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/{name}"
        if weights:
            url += "?download=true"
        subprocess.run(
            ["curl", "--fail", "--location", "--silent", "--show-error",
             "--retry", "3", "--connect-timeout", "15", "--output", str(pending), url],
            check=True,
        )
        if weights and _sha256(pending) != MODEL_WEIGHTS_SHA256:
            raise ValueError(f"SHA-256 mismatch for {pending}")
        pending.replace(target)
    _write_json(output / "model_source.json", {
        "repository": MODEL_ID,
        "revision": MODEL_REVISION,
        "license": "Apache-2.0",
        "precision": "unquantized bfloat16",
        "source_weights_sha256": MODEL_WEIGHTS_SHA256,
    })


class LocalModel:
    """One checkpoint and deterministic decoding for both evaluation arms."""

    def __init__(
        self,
        model_path: str | Path,
        adapter_path: str | Path | None = None,
        max_tokens: int = 80,
    ) -> None:
        from mlx_lm import load
        from mlx_lm.sample_utils import make_sampler

        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        model_ref = str(model_path)
        if Path(model_ref).is_dir():
            model_ref = str(Path(model_ref).resolve())
        if adapter_path is not None:
            config_path = Path(adapter_path) / "adapter_config.json"
            adapter_config = json.loads(config_path.read_text(encoding="utf-8"))
            base_weights = Path(model_ref) / "model.safetensors"
            expected_hash = adapter_config.get("base_weights_sha256")
            if expected_hash and (not base_weights.is_file() or _sha256(base_weights) != expected_hash):
                raise ValueError("Adapter and base model checkpoint do not match.")
        self.model, self.tokenizer = load(
            model_ref,
            adapter_path=str(adapter_path) if adapter_path is not None else None,
            revision=MODEL_REVISION if model_ref == MODEL_ID else None,
        )
        self.model.eval()
        self.max_tokens = max_tokens
        self.sampler = make_sampler(temp=0.0)
        self.last_prompt_tokens = 0
        self.last_generation_tokens = 0
        self.last_finish_reason: str | None = None

    @property
    def last_usage(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.last_prompt_tokens,
            "generated_tokens": self.last_generation_tokens,
        }

    def generate(self, messages: Sequence[dict[str, str]]) -> str:
        from mlx_lm import stream_generate

        prompt = self.tokenizer.apply_chat_template(
            list(messages), tokenize=True, add_generation_prompt=True, return_dict=False
        )
        text = []
        self.last_prompt_tokens = len(prompt)
        self.last_generation_tokens = 0
        self.last_finish_reason = None
        for result in stream_generate(
            self.model, self.tokenizer, prompt, max_tokens=self.max_tokens, sampler=self.sampler
        ):
            text.append(result.text)
            self.last_generation_tokens = result.generation_tokens
            self.last_finish_reason = result.finish_reason
        return "".join(text)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _prepare_split(path: Path, tokenizer, max_seq_length: int):
    """Find the exact final action boundary using the same template as inference."""
    encoded = []
    mask_probe = None
    for row_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        messages = json.loads(line)["messages"]
        if len(messages) < 2 or messages[-1]["role"] != "assistant":
            raise ValueError(f"{path}:{row_number} must end in an assistant action.")
        if not messages[-1]["content"].strip():
            raise ValueError(f"{path}:{row_number} has an empty target action.")
        prompt = tokenizer.apply_chat_template(
            messages[:-1], tokenize=True, add_generation_prompt=True, return_dict=False
        )
        full = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False, return_dict=False
        )
        offset = len(prompt)
        if not 0 < offset < len(full) or full[:offset] != prompt:
            raise ValueError(f"{path}:{row_number} has a mismatched chat-template boundary.")
        if len(full) > max_seq_length:
            raise ValueError(
                f"{path}:{row_number} exceeds the sequence budget "
                f"({len(full)} > {max_seq_length}); the target would be truncated."
            )
        if mask_probe is None or offset > mask_probe["masked_prompt_tokens"]:
            decoded = tokenizer.decode(full[offset:], skip_special_tokens=False)
            if not decoded.startswith(messages[-1]["content"]):
                raise ValueError(f"{path}:{row_number} has an invalid target decode.")
            mask_probe = {
                "row_number": row_number,
                "masked_prompt_tokens": offset,
                "supervised_tokens": len(full) - offset,
                "prompt_roles": [message["role"] for message in messages[:-1]],
                "assistant_target": messages[-1]["content"],
                "decoded_supervised_suffix": decoded,
            }
        encoded.append((full, offset))
    if not encoded:
        raise ValueError(f"Empty dataset: {path}")
    lengths = sorted(len(ids) for ids, _ in encoded)
    supervised = [len(ids) - offset for ids, offset in encoded]
    stats = {
        "examples": len(encoded),
        "tokens_max": lengths[-1],
        "tokens_median": lengths[len(lengths) // 2],
        "supervised_tokens_total": sum(supervised),
        "supervised_tokens_max": max(supervised),
        "sha256": _sha256(path),
        "mask_probe": mask_probe,
    }
    return encoded, stats


def _assistant_loss(target_width: int):
    import mlx.core as mx
    import mlx.nn as nn

    def loss(model, batch, lengths):
        # Mask zero padding and every token before the final assistant completion.
        positions = lengths[:, :1] + mx.arange(target_width)
        supervised = positions < lengths[:, 1:]
        safe = mx.minimum(positions, batch.shape[1] - 1)
        labels = mx.take_along_axis(batch, safe, axis=1)
        hidden = model.model(batch[:, :-1])
        hidden = mx.take_along_axis(hidden, (safe - 1)[:, :, None], axis=1)
        # The Qwen2 backbone remains causal. Projecting only target positions
        # avoids building a [batch, prompt length, vocabulary] logits tensor.
        if model.args.tie_word_embeddings:
            logits = model.model.embed_tokens.as_linear(hidden)
        else:
            logits = model.lm_head(hidden)
        per_token = nn.losses.cross_entropy(logits, labels).astype(mx.float32)
        count = mx.sum(supervised)
        return mx.sum(mx.where(supervised, per_token, 0)) / count, count

    return loss


def train_lora(args: argparse.Namespace) -> None:
    import mlx.core as mx
    import mlx.optimizers as optim
    import numpy as np
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.tuner import TrainingArgs, evaluate, linear_to_lora_layers, train
    from mlx_lm.tuner.callbacks import TrainingCallback

    model_path = args.model.resolve()
    adapter_path = args.adapter_path
    if (adapter_path / "adapters.safetensors").exists():
        raise FileExistsError(f"Use a fresh adapter output directory: {adapter_path}")
    started = perf_counter()
    np.random.seed(args.seed)
    mx.random.seed(args.seed)
    model, tokenizer = load(str(model_path))
    if model.model_type != "qwen2":
        raise ValueError("The optimized masked-loss trainer expects the Qwen2 architecture.")
    if not 1 <= args.num_layers <= len(model.layers):
        raise ValueError(f"--num-layers must be in the range 1..{len(model.layers)}")

    train_data, train_stats = _prepare_split(
        args.data / "train.jsonl", tokenizer, args.max_seq_length
    )
    valid_data, valid_stats = _prepare_split(
        args.data / "valid.jsonl", tokenizer, args.max_seq_length
    )
    if min(len(train_data), len(valid_data)) < args.batch_size:
        raise ValueError("Both train and valid need at least one full batch.")
    valid_stats["evaluated_examples"] = len(valid_data) // args.batch_size * args.batch_size
    if 0 < args.val_batches < valid_stats["evaluated_examples"] // args.batch_size:
        validation_rng = np.random.default_rng(args.seed)
        selected = validation_rng.choice(
            len(valid_data), size=args.val_batches * args.batch_size, replace=False
        )
        valid_data = [valid_data[index] for index in sorted(selected)]
        valid_stats["evaluated_examples"] = len(valid_data)
    target_width = max(train_stats["supervised_tokens_max"], valid_stats["supervised_tokens_max"])
    target_modules = ["self_attn.q_proj", "self_attn.v_proj"]
    lora_parameters = {
        "rank": args.rank,
        "dropout": 0.0,
        "scale": args.scale,
        "keys": target_modules,
    }
    model.freeze()
    linear_to_lora_layers(model, args.num_layers, lora_parameters)
    trainable = sum(value.size for _, value in tree_flatten(model.trainable_parameters()))
    all_parameters = sum(value.size for _, value in tree_flatten(model.parameters()))

    weights_path = model_path / "model.safetensors"
    adapter_config = {
        "fine_tune_type": "lora",
        "num_layers": args.num_layers,
        "lora_parameters": lora_parameters,
        "base_weights_sha256": _sha256(weights_path),
    }
    metadata = {
        "status": "running",
        "versions": {package: version(package) for package in ("mlx", "mlx-lm", "transformers")},
        "device": mx.device_info(),
        "settings": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items() if key != "command"
        },
        "adapter": adapter_config,
        "trainable_parameters": trainable,
        "total_parameters": all_parameters,
        "loss": "final assistant completion and end-of-turn tokens only",
        "train": train_stats,
        "validation": valid_stats,
    }
    adapter_path.mkdir(parents=True, exist_ok=True)
    _write_json(adapter_path / "adapter_config.json", adapter_config)
    _write_json(adapter_path / "training_run.json", metadata)
    loss = _assistant_loss(target_width)

    with (adapter_path / "training_metrics.jsonl").open("w", encoding="utf-8") as events:
        class Metrics(TrainingCallback):
            def record(self, split, info):
                events.write(json.dumps({"split": split, **info}) + "\n")
                events.flush()

            def on_train_loss_report(self, train_info):
                self.record("train", train_info)

            def on_val_loss_report(self, val_info):
                self.record("validation", val_info)

        metrics = Metrics()
        train(
            model=model,
            optimizer=optim.AdamW(learning_rate=args.learning_rate, weight_decay=0.0),
            train_dataset=train_data,
            val_dataset=valid_data,
            args=TrainingArgs(
                batch_size=args.batch_size,
                iters=args.iters,
                val_batches=-1,
                steps_per_report=args.steps_per_report,
                steps_per_eval=args.steps_per_eval,
                steps_per_save=args.iters + 1,
                adapter_file=adapter_path / "adapters.safetensors",
                max_seq_length=args.max_seq_length,
            ),
            loss=loss,
            training_callback=metrics,
        )
        final_val_loss = evaluate(
            model,
            valid_data,
            batch_size=args.batch_size,
            num_batches=-1,
            max_seq_length=args.max_seq_length,
            loss=loss,
        )
        metrics.record("validation", {"iteration": args.iters, "val_loss": final_val_loss})
    metadata.update({
        "status": "complete",
        "seconds": round(perf_counter() - started, 3),
        "peak_mlx_memory_gb": round(mx.get_peak_memory() / 1e9, 4),
        "final_validation_loss": final_val_loss,
        "adapter_weights_sha256": _sha256(adapter_path / "adapters.safetensors"),
    })
    _write_json(adapter_path / "training_run.json", metadata)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="Download the pinned local Qwen checkpoint.")
    fetch.add_argument("--output", type=Path, required=True)

    train = commands.add_parser("train", help="Train a LoRA adapter on exported prefixes.")
    train.add_argument("--model", type=Path, required=True)
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--adapter-path", type=Path, required=True)
    train.add_argument("--iters", type=int, default=300)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--learning-rate", type=float, default=2e-4)
    train.add_argument("--num-layers", type=int, default=16)
    train.add_argument("--rank", type=int, default=8)
    train.add_argument("--scale", type=float, default=16.0)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--max-seq-length", type=int, default=1536)
    train.add_argument("--steps-per-report", type=int, default=10)
    train.add_argument("--steps-per-eval", type=int, default=100)
    train.add_argument("--val-batches", type=int, default=12)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_model(args.output)
    else:
        for option in (
            "iters", "batch_size", "rank", "max_seq_length", "steps_per_report", "steps_per_eval"
        ):
            if getattr(args, option) < 1:
                parser.error(f"--{option.replace('_', '-')} must be positive")
        if args.val_batches != -1 and args.val_batches < 1:
            parser.error("--val-batches must be positive or -1")
        train_lora(args)


if __name__ == "__main__":
    main()
