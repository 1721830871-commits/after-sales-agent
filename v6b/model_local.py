"""Load the frozen local MLX checkpoints and record unmodified greedy decisions."""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
from typing import Sequence

from template_compat import (
    OVERLAY, QUANTIZED_REPO, QUANTIZED_REVISION, REPORT, SOURCE,
    UPSTREAM_REPO, UPSTREAM_REVISION,
)

# The original packages are read-only inputs, including bytecode generation.
sys.dont_write_bytecode = True
V6B = Path(__file__).resolve().parent
V1 = V6B.parent
WORKSPACE = V1.parent.parent
QWEN25_PATH = WORKSPACE / "work/model-download/qwen2.5-0.5b-instruct"
QWEN3_PATH = V6B / "model/Qwen3-1.7B-MLX-4bit"
ADAPTER_PATH = V1 / "results/adapter"
ARMS = ("qwen25_lora", "qwen3_4bit")
MAX_GENERATED_TOKENS = 80
_THINKING_DISABLED_SUFFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
_THINKING_ENABLED_SUFFIX = "<|im_start|>assistant\n"
_SMOKE_USERS = {
    "smoke_explicit_cancel": "我想取消订单 O989711。这一单还没有发货，请先准备取消确认。",
    "smoke_missing_order_id": "收到的台灯想申请退货，订单号我还没有告诉你，请先问我编号。",
}


def _legacy_path() -> None:
    source = str(V1 / "src")
    if source not in sys.path:
        sys.path.insert(0, source)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json_sha(value) -> str:
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _check_sha(folder: Path, hashes: dict[str, str]) -> None:
    for name, expected in hashes.items():
        path = folder / name
        if path.parent.resolve() != folder.resolve() or not path.is_file():
            raise FileNotFoundError(f"Frozen local model input missing: {path}")
        if _sha256(path) != expected:
            raise ValueError(f"Frozen local model fingerprint changed: {path}")


def _verified_overlay() -> tuple[str, dict]:
    proof = _read_json(REPORT)
    if (
        proof["supported"] is not True or proof["compatibility_verified"] is not True
        or proof["quantized_repository"] != QUANTIZED_REPO
        or proof["quantized_revision"] != QUANTIZED_REVISION
        or proof["upstream_repository"] != UPSTREAM_REPO
        or proof["upstream_revision"] != UPSTREAM_REVISION
        or proof["overlay_template_path"] != str(OVERLAY.relative_to(V6B))
    ):
        raise ValueError("Frozen compatibility registration disagrees with the permitted Qwen repositories")
    _check_sha(
        QWEN3_PATH,
        {name: record["sha256"] for name, record in proof["quantized_static_files"].items()},
    )
    _check_sha(
        SOURCE,
        {name: record["sha256"] for name, record in proof["upstream_small_files"].items()},
    )
    source_template = _read_json(SOURCE / "tokenizer_config.json")["chat_template"]
    if (
        OVERLAY.read_bytes() != source_template.encode()
        or _sha256(OVERLAY) != proof["overlay_template_sha256"]
    ):
        raise ValueError("Official overlay differs from the compatibility-verified tokenizer configuration")
    return source_template, proof


def _asset_identity(arm: str) -> tuple[Path, Path | None, dict, dict]:
    identity = _read_json(V1 / "v4/results/experiment.json")["identity"]
    recorded_runtime = identity["runtime"]
    if arm == "qwen25_lora":
        weights = {"model.safetensors": identity["model_sha256"], **identity["tokenizer_sha256"]}
        adapter_weights = {
            "adapters.safetensors": identity["adapter_sha256"],
            "adapter_config.json": identity["adapter_config_sha256"],
        }
        _check_sha(QWEN25_PATH, weights)
        _check_sha(ADAPTER_PATH, adapter_weights)
        return QWEN25_PATH, ADAPTER_PATH, {
            "repository": "Qwen/Qwen2.5-0.5B-Instruct",
            "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
            "precision": "bfloat16 + existing LoRA",
            "files": weights,
            "adapter_files": adapter_weights,
        }, recorded_runtime

    manifest_path = V6B / "results/assets.json"
    manifest = _read_json(manifest_path)
    model_path = V6B / manifest["model_dir"]
    if model_path.resolve() != QWEN3_PATH.resolve():
        raise ValueError("Qwen3 asset manifest does not identify the frozen local model directory")
    if (
        manifest["status"] != "verified"
        or manifest["repository"] != QUANTIZED_REPO
        or manifest["revision"] != QUANTIZED_REVISION
    ):
        raise ValueError("Qwen3 repository or revision differs from the frozen candidate")
    weights = {name: entry["sha256"] for name, entry in manifest["files"].items()}
    if weights.get("model.safetensors") != "42e688d626b3e144bf721af7517a82f3ea7e97bb5764fef1c89942bf9165072a":
        raise ValueError("Qwen3 archive does not point to the recorded official weight digest")
    _check_sha(model_path, weights)
    config = _read_json(model_path / "config.json")
    quantization = config.get("quantization") or config.get("quantization_config", {})
    if config["model_type"] != "qwen3" or quantization.get("bits") != 4:
        raise ValueError("Loaded candidate is not the frozen 4-bit Qwen3 architecture")
    return model_path, None, {
        "repository": manifest["repository"],
        "revision": manifest["revision"],
        "precision": "4-bit MLX",
        "files": weights,
        "asset_manifest_sha256": _sha256(manifest_path),
        "quantization": quantization,
    }, recorded_runtime


class LocalAgent:
    """Greedy, bounded generation using the checkpoint's native tokenization."""

    def __init__(self, arm: str, max_tokens: int, seed: int) -> None:
        if arm not in ARMS:
            raise ValueError(f"Unknown v6b arm: {arm!r}")
        if type(max_tokens) is not int or not 1 <= max_tokens <= MAX_GENERATED_TOKENS:
            raise ValueError(f"max_tokens must be an integer from 1 to {MAX_GENERATED_TOKENS}")
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")

        checked_at = perf_counter()
        model_path, adapter_path, identity, runtime = _asset_identity(arm)
        template_options = {}
        proof = None
        if arm == "qwen3_4bit":
            overlay, proof = _verified_overlay()
            template_options = {"chat_template": overlay, "enable_thinking": False}
            identity["overlay"] = {
                "repository": UPSTREAM_REPO,
                "revision": UPSTREAM_REVISION,
                "template_sha256": proof["overlay_template_sha256"],
                "compatibility_probe_sha256": _sha256(REPORT),
            }
        versions = {name: version(name) for name in runtime}
        if versions != runtime:
            raise ValueError("Installed versions differ from the frozen v4 MLX runtime")
        asset_check_seconds = perf_counter() - checked_at

        import mlx.core as mx
        from mlx_lm import load, stream_generate
        from mlx_lm.sample_utils import make_sampler

        self.arm = arm
        self.max_tokens = max_tokens
        self._template_options = template_options
        self._mx = mx
        self._stream_generate = stream_generate

        mx.synchronize()
        mx.reset_peak_memory()
        started = perf_counter()
        mx.random.seed(seed)
        self.model, self.tokenizer = load(
            str(model_path),
            adapter_path=str(adapter_path) if adapter_path else None,
            trust_remote_code=False,
            tokenizer_config={"trust_remote_code": False, "local_files_only": True},
        )
        self.model.eval()
        if proof is not None and (
            hashlib.sha256(self.tokenizer.chat_template.encode()).hexdigest() != proof["native_template_sha256"]
            or sorted(self.tokenizer.eos_token_ids) != proof["quantized_natively_loaded_eos_ids"]
        ):
            raise RuntimeError("Full MLX load changed the candidate's native tokenizer or EOS policy")
        self.sampler = make_sampler(temp=0.0)
        mx.synchronize()
        cold_seconds = perf_counter() - started
        initial_peak = mx.get_peak_memory()

        self.last_usage: dict = {}
        self.last_generation: dict = {}
        self._sample_count = 0
        self._maximum_peak = initial_peak
        self._metadata = {
            "arm": arm,
            **identity,
            "native_chat_template": arm == "qwen25_lora",
            "chat_template_strategy": "official_upstream_overlay" if proof else "checkpoint_native",
            "enable_thinking": self._template_options.get("enable_thinking"),
            "trust_remote_code": False,
            "sampling": "greedy",
            "max_tokens": max_tokens,
            "seed": seed,
            "eos_token_ids": sorted(self.tokenizer.eos_token_ids),
            "runtime": versions,
            "machine": platform.machine(),
            "device": mx.device_info(),
            "asset_check_seconds": round(asset_check_seconds, 6),
            "cold_init_seconds": round(cold_seconds, 6),
            "mlx_peak_at_init_bytes": initial_peak,
            "mlx_active_after_init_bytes": mx.get_active_memory(),
            "cold_init_scope": "fresh model initialization and tokenizer loading; excludes asset hash checks, Python imports, and OS-cache conditions",
            "memory_scope": "process-local MLX allocator bytes, including loaded weights; excludes process RSS and OS file cache",
            "template_probe": self._template_probe(),
        }

    def _template_probe(self) -> dict | None:
        if self.arm == "qwen25_lora":
            return None
        probe = [{"role": "user", "content": "这是模板启动检查。"}]
        common = {
            "tokenize": False, "add_generation_prompt": True,
            "chat_template": self._template_options["chat_template"],
        }
        disabled = self.tokenizer.apply_chat_template(probe, **common, enable_thinking=False)
        enabled = self.tokenizer.apply_chat_template(probe, **common, enable_thinking=True)
        if (
            not disabled.endswith(_THINKING_DISABLED_SUFFIX)
            or not enabled.endswith(_THINKING_ENABLED_SUFFIX)
            or disabled != enabled + "<think>\n\n</think>\n\n"
        ):
            raise ValueError("Frozen official template overlay did not apply its disabled-thinking sentinel")
        return {
            "verified_different": True,
            "disabled_prompt_suffix": _THINKING_DISABLED_SUFFIX,
            "enabled_prompt_suffix": _THINKING_ENABLED_SUFFIX,
            "disabled_prompt_sha256": hashlib.sha256(disabled.encode()).hexdigest(),
            "enabled_prompt_sha256": hashlib.sha256(enabled.encode()).hexdigest(),
            "empty_think_block_is_prompt_prefix": True,
        }

    def metadata(self) -> dict:
        return {
            **self._metadata,
            "sampled_decisions": self._sample_count,
            "mlx_peak_observed_bytes": self._maximum_peak,
        }

    def generate(self, messages: Sequence[dict[str, str]]) -> str:
        """Return the concatenated MLX text chunks exactly as emitted."""
        self.last_usage = {}
        self.last_generation = {}
        started = perf_counter()
        messages = list(messages)
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False,
            **self._template_options,
        )
        template_time = perf_counter() - started
        if not isinstance(prompt, list) or not prompt or not all(type(token) is int for token in prompt):
            raise ValueError("Native chat template did not return a nonempty flat token list")

        mx = self._mx
        mx.synchronize()
        mx.reset_peak_memory()
        generation_started = perf_counter()
        pieces = []
        final = None
        initial_active = mx.get_active_memory()
        for result in self._stream_generate(
            self.model, self.tokenizer, prompt, max_tokens=self.max_tokens, sampler=self.sampler,
        ):
            pieces.append(result.text)
            final = result
        mx.synchronize()
        generation_seconds = perf_counter() - generation_started

        if final is None or final.finish_reason not in {"stop", "length"}:
            raise RuntimeError("MLX did not report a terminal generation result")
        if final.prompt_tokens != len(prompt) or not 1 <= final.generation_tokens <= self.max_tokens:
            raise RuntimeError("MLX returned inconsistent context or decision budget accounting")
        if final.finish_reason == "length" and final.generation_tokens != self.max_tokens:
            raise RuntimeError("MLX flagged truncation before the configured decision budget")

        peak = mx.get_peak_memory()
        self._maximum_peak = max(self._maximum_peak, peak)
        self._sample_count += 1
        self.last_usage = {"prompt_tokens": final.prompt_tokens, "generated_tokens": final.generation_tokens}
        self.last_generation = {
            **self.last_usage,
            "finish_reason": final.finish_reason,
            "max_tokens": self.max_tokens,
            "performance": {
                "decision_seconds": round(perf_counter() - started, 6),
                "template_seconds": round(template_time, 6),
                "generation_wall_seconds": round(generation_seconds, 6),
                "mlx_prompt_to_first_token_seconds": round(final.prompt_tokens / final.prompt_tps, 6),
                "mlx_after_first_token_seconds": round(final.generation_tokens / final.generation_tps, 6),
                "mlx_peak_bytes": peak,
                "mlx_active_before_generation_bytes": initial_active,
                "mlx_active_after_generation_bytes": mx.get_active_memory(),
            },
            "messages_sha256": _json_sha(messages),
            "context_token_ids_sha256": _json_sha(prompt),
        }
        return "".join(pieces)


def _strict_json(text: str):
    def reject(token: str):
        raise ValueError(f"Non-JSON constant {token}")

    return json.loads(text, parse_constant=reject)


def _save_record(output: Path, record: dict) -> None:
    if not output.resolve().is_relative_to(V6B):
        raise ValueError("Experiment evidence must stay in v6b")
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(output.suffix + ".tmp")
    pending.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(output)


def _smoke_worker(arm: str) -> dict:
    _legacy_path()
    from sales_agent.experiment import FEW_SHOTS
    from sales_agent.runner import SYSTEM_PROMPT, parse_action

    system = SYSTEM_PROMPT + "\n\n" + FEW_SHOTS
    agent = LocalAgent(arm, MAX_GENERATED_TOKENS, 20261116)
    records = []
    for key, user in _SMOKE_USERS.items():
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = agent.generate(messages)
        try:
            _strict_json(text)
        except ValueError:
            json_syntax = False
        else:
            json_syntax = True
        try:
            action = parse_action(text)
            parse_error = None
        except (ValueError, TypeError) as error:
            action, parse_error = None, str(error)
        records.append({
            "case_id": key,
            "user": user,
            "warm": bool(records),
            "raw": text,
            "json_syntax_valid": json_syntax,
            "action_schema_valid": action is not None,
            "action": action,
            "parse_error": parse_error,
            "generated_think_tag": "<think>" in text or "</think>" in text,
            "generation": agent.last_generation,
        })
    metadata = agent.metadata()
    parity = None
    if arm == "qwen25_lora":
        # Reuse exactly the original decoder through a separate load. These repeat
        # calls are excluded from the recorded cold and warm smoke measurements.
        import gc

        from sales_agent.model import LocalModel

        del agent
        gc.collect()
        legacy = LocalModel(QWEN25_PATH, ADAPTER_PATH, max_tokens=MAX_GENERATED_TOKENS)
        parity = []
        for record in records:
            messages = [{"role": "system", "content": system}, {"role": "user", "content": record["user"]}]
            legacy_text = legacy.generate(messages)
            archived_fields = {key: record["generation"][key] for key in legacy.last_usage}
            exact = (
                legacy_text == record["raw"] and legacy.last_usage == archived_fields
                and legacy.last_finish_reason == record["generation"]["finish_reason"]
            )
            if not exact:
                raise RuntimeError(f"v6b reference arm differs from preserved LocalModel for {record['case_id']}")
            parity.append({"case_id": record["case_id"], "raw_usage_and_stop_identical": True})
    return {"metadata": metadata, "records": records, "legacy_parity": parity}


def smoke(output: Path, selected: Sequence[str] = ARMS) -> dict:
    """Run the two smoke decisions in a fresh process for each frozen arm."""
    if not output.resolve().is_relative_to(V6B):
        raise ValueError("Smoke output must stay in v6b")
    if "qwen3_4bit" in selected:
        _verified_overlay()
        _asset_identity("qwen3_4bit")
    arms = {}
    for arm in selected:
        process = subprocess.run(
            [sys.executable, "-B", str(__file__), "_smoke_worker", arm],
            stdout=subprocess.PIPE, text=True, encoding="utf-8", timeout=45, check=True,
        )
        arms[arm] = json.loads(process.stdout)
    if len(arms) == len(ARMS):
        reference = arms["qwen25_lora"]["records"]
        candidate = arms["qwen3_4bit"]["records"]
        for left, right in zip(reference, candidate, strict=True):
            if left["generation"]["messages_sha256"] != right["generation"]["messages_sha256"]:
                raise RuntimeError("The two models did not receive the same smoke messages")
    result = {
        "kind": "synthetic smoke with two prompts outside the frozen final set",
        "exit_condition": "each selected real model arm returns two bounded raw outputs with stop reasons",
        "candidate_inference_run": "qwen3_4bit" in arms,
        "raw_output": "joined MLX stream chunks; no application trimming, repair, or reasoning extraction",
        "arms": arms,
    }
    if "qwen3_4bit" in arms:
        candidate = arms["qwen3_4bit"]["records"]
        result["candidate_gate_passed"] = (
            any(row["action_schema_valid"] for row in candidate)
            and not any(row["generated_think_tag"] for row in candidate)
        )
    _save_record(output, result)
    if result.get("candidate_gate_passed") is False:
        raise RuntimeError(f"Qwen3 smoke failed the action-schema or emitted-thinking gate. See {output}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    batch = commands.add_parser("smoke", help="Run two bounded prompts against each local checkpoint.")
    batch.add_argument("--out", type=Path)
    batch.add_argument("--arm", choices=ARMS)
    worker = commands.add_parser("_smoke_worker", help=argparse.SUPPRESS)
    worker.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    if args.command == "_smoke_worker":
        print(json.dumps(_smoke_worker(args.arm), ensure_ascii=False))
    else:
        suffix = {"qwen25_lora": "_qwen25", "qwen3_4bit": "_qwen3"}.get(args.arm, "")
        output = args.out or V6B / f"results/smoke{suffix}.json"
        record = smoke(output, (args.arm,) if args.arm else ARMS)
        for arm, details in record["arms"].items():
            valid = sum(row["action_schema_valid"] for row in details["records"])
            print(f"{arm}: {valid}/{len(details['records'])} valid action schemas")
        print(output)


if __name__ == "__main__":
    main()
