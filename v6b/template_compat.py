"""Verify the official Qwen template against the pinned local MLX tokenizer."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
QUANTIZED_REPO = "Qwen/Qwen3-1.7B-MLX-4bit"
QUANTIZED_REVISION = "21457c6f51ed54a7c16e988c0844db973815c137"
UPSTREAM_REPO = "Qwen/Qwen3-1.7B"
UPSTREAM_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
MODEL = ROOT / "model/Qwen3-1.7B-MLX-4bit"
SOURCE = ROOT / "model/template_source"
OVERLAY = ROOT / "model/official_chat_template.jinja"
REPORT = ROOT / "results/template_probe.json"
SMALL_INPUTS = ("config.json", "tokenizer_config.json", "generation_config.json")
IDENTICAL_FILES = ("tokenizer.json", "vocab.json", "merges.txt")
STATIC_FILES = ("config.json", "tokenizer_config.json", *IDENTICAL_FILES)
DISABLED_SUFFIX = "<think>\n\n</think>\n\n"
ASSISTANT_HEADER = "<|im_start|>assistant\n"
ARCHITECTURE_FIELDS = (
    "architectures", "model_type", "vocab_size", "hidden_size", "intermediate_size",
    "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
    "hidden_act", "tie_word_embeddings", "rope_theta", "eos_token_id", "rms_norm_eps",
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _metadata_url(repo: str, revision: str) -> str:
    return f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"


def _get(url: str) -> bytes:
    return subprocess.check_output(
        ["curl", "-q", "--fail", "--silent", "--show-error", "--location",
         "--proto", "=https", "--proto-redir", "=https", "--max-redirs", "4",
         "--connect-timeout", "8", "--max-time", "25", "--max-filesize", "1048576", url],
        timeout=30,
    )


def _fetch_metadata(repo: str, revision: str) -> tuple[dict, dict, dict]:
    url = _metadata_url(repo, revision)
    data = _get(url)
    meta = json.loads(data)
    if (
        meta["id"] != repo or meta["sha"] != revision
        or meta["private"] or meta["gated"] or "license:apache-2.0" not in meta["tags"]
    ):
        raise ValueError(f"Unexpected official repository identity: {repo}@{revision}")
    entries = {item["rfilename"]: item for item in meta["siblings"]}
    return entries, {"url": url, "sha256": _sha(data)}, meta


def _files_match(data: bytes, entry: dict, source: str) -> dict:
    if len(data) != entry["size"]:
        raise ValueError(f"Asset size mismatch: {source}")
    sha = _sha(data)
    lfs = entry.get("lfs")
    if lfs:
        if sha != lfs["sha256"] or len(data) != lfs["size"]:
            raise ValueError(f"Official LFS checksum mismatch: {source}")
    else:
        git_blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()
        if git_blob != entry["blobId"]:
            raise ValueError(f"Official Git blob checksum mismatch: {source}")
    return {
        "bytes": len(data), "sha256": sha, "git_blob_sha1": entry["blobId"],
        "lfs_sha256": lfs["sha256"] if lfs else None,
    }


def _save(path: Path, data: bytes) -> None:
    if path.is_file() and path.read_bytes() != data:
        raise ValueError(f"Existing frozen v6b file differs: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        pending = path.with_suffix(path.suffix + ".tmp")
        pending.write_bytes(data)
        pending.replace(path)


def _asset_checks(upstream: dict, quantized: dict) -> tuple[dict, dict, dict]:
    raw = {}
    candidate_files = {}
    for name in STATIC_FILES:
        raw[name] = (MODEL / name).read_bytes()
        candidate_files[name] = _files_match(raw[name], quantized[name], str(MODEL / name))
    matching_tokenizer_files = {}
    for name in IDENTICAL_FILES:
        # Compare actual local material to both pinned metadata sets without fetching
        # the upstream tokenizer, vocabulary or merges again.
        expected = _files_match(raw[name], upstream[name], f"{UPSTREAM_REPO}/{name} (metadata)")
        if expected != candidate_files[name]:
            raise ValueError(f"Upstream and quantized tokenizer file identities disagree: {name}")
        matching_tokenizer_files[name] = expected
    return raw, candidate_files, matching_tokenizer_files


def _special_ids(tokenizer, upstream_config: dict, quantized_config: dict) -> dict:
    left = upstream_config["added_tokens_decoder"]
    right = quantized_config["added_tokens_decoder"]
    if left != right:
        raise ValueError("Official tokenizer added-token maps differ")
    needed = ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>",
              "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")
    found = {item["content"]: int(index) for index, item in left.items() if item["content"] in needed}
    if set(found) != set(needed):
        raise ValueError("Cannot establish role, thinking or tool special-token identities")
    for token, identifier in found.items():
        if tokenizer.convert_tokens_to_ids(token) != identifier:
            raise ValueError(f"MLX tokenizer disagrees about {token}")
    return found


def _render(tokenizer, native: str, overlay: str) -> list[dict]:
    contexts = [
        [{"role": "system", "content": "只输出一个售后动作对象。"},
         {"role": "user", "content": "取消订单 O989711，先让我确认。"}],
        [{"role": "system", "content": "只输出一个售后动作对象。"},
         {"role": "user", "content": "给这一单申请退货。"},
         {"role": "assistant", "content": '{"tool":"prepare_action","arguments":{"order_id":"O989712","kind":"return"}}'},
         {"role": "user", "content": "用户确认状态：已拒绝请求 R1。"}],
    ]
    outcomes = []
    for index, messages in enumerate(contexts, 1):
        def run(template: str, enable: bool) -> dict:
            args = {"chat_template": template, "add_generation_prompt": True, "enable_thinking": enable}
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, **args)
            token_ids = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False, **args)
            return {
                "rendered": rendered, "token_ids": token_ids, "token_count": len(token_ids),
                "rendered_sha256": _sha(rendered.encode()),
            }

        old_false, old_true = run(native, False), run(native, True)
        new_false, new_true = run(overlay, False), run(overlay, True)
        if (
            old_false != old_true
            or not new_true["rendered"].endswith(ASSISTANT_HEADER)
            or new_false["rendered"] != new_true["rendered"] + DISABLED_SUFFIX
            or new_false["token_ids"] == new_true["token_ids"]
        ):
            raise ValueError(f"Official template failed an isolated enable_thinking switch in probe {index}")
        outcomes.append({
            "case": index,
            "messages": messages,
            "native_switch_identical": True,
            "official_switch_changes_model_token_ids": True,
            "official_disabled_suffix_only": DISABLED_SUFFIX,
            "native": old_false,
            "official_false": new_false,
            "official_true": new_true,
        })
    return outcomes


def probe() -> dict:
    from mlx_lm.utils import load_tokenizer

    with ThreadPoolExecutor(max_workers=3) as pool:
        upstream_future = pool.submit(_fetch_metadata, UPSTREAM_REPO, UPSTREAM_REVISION)
        quantized_future = pool.submit(_fetch_metadata, QUANTIZED_REPO, QUANTIZED_REVISION)
        small = {
            name: pool.submit(_get, f"https://huggingface.co/{UPSTREAM_REPO}/resolve/{UPSTREAM_REVISION}/{name}")
            for name in SMALL_INPUTS
        }
        upstream, upstream_api, _ = upstream_future.result()
        quantized, quantized_api, _ = quantized_future.result()
        upstream_raw = {name: task.result() for name, task in small.items()}
    upstream_files = {
        name: {
            **_files_match(contents, upstream[name], f"{UPSTREAM_REPO}/{name}"),
            "url": f"https://huggingface.co/{UPSTREAM_REPO}/resolve/{UPSTREAM_REVISION}/{name}",
        }
        for name, contents in upstream_raw.items()
    }
    raw, quantized_files, identical_tokenizer = _asset_checks(upstream, quantized)
    base_model = json.loads(upstream_raw["config.json"])
    quantized_model = json.loads(raw["config.json"])
    if any(base_model.get(key) != quantized_model.get(key) for key in ARCHITECTURE_FIELDS):
        raise ValueError("Upstream and quantized architecture or vocabulary shape differ")
    if quantized_model["model_type"] != "qwen3" or quantized_model["quantization"]["bits"] != 4:
        raise ValueError("Unsupported quantized checkpoint architecture")
    if (MODEL / "generation_config.json").exists() or "generation_config.json" in quantized:
        raise ValueError("This compatibility probe expects the frozen MLX native EOS config")
    upstream_tokenizer = json.loads(upstream_raw["tokenizer_config.json"])
    quantized_tokenizer = json.loads(raw["tokenizer_config.json"])
    differences = {
        key for key in upstream_tokenizer.keys() | quantized_tokenizer.keys()
        if upstream_tokenizer.get(key) != quantized_tokenizer.get(key)
    }
    if differences != {"chat_template", "extra_special_tokens"}:
        raise ValueError(f"Unexpected tokenizer settings changes: {sorted(differences)}")
    if upstream_tokenizer.get("extra_special_tokens") or quantized_tokenizer.get("extra_special_tokens"):
        raise ValueError("Unexpected nonempty extra special tokens")
    native = quantized_tokenizer["chat_template"]
    overlay = upstream_tokenizer["chat_template"]
    if "enable_thinking" in native or "enable_thinking" not in overlay:
        raise ValueError("Template provenance lacks the expected Qwen3 switch")
    tokenizer = load_tokenizer(
        MODEL,
        tokenizer_config_extra={"trust_remote_code": False, "local_files_only": True},
        eos_token_ids=quantized_model["eos_token_id"],
    )
    if tokenizer.chat_template != native:
        raise ValueError("MLX is using an unexpected default chat template")
    special = _special_ids(tokenizer, upstream_tokenizer, quantized_tokenizer)
    upstream_generation = json.loads(upstream_raw["generation_config.json"])
    native_eos = sorted(tokenizer.eos_token_ids)
    if (
        native_eos != [special["<|im_end|>"]]
        or upstream_generation["eos_token_id"][0] != native_eos[0]
        or set(upstream_generation["eos_token_id"]) - set(special.values())
    ):
        raise ValueError("Native EOS and documented upstream EOS token meanings do not match")
    examples = _render(tokenizer, native, overlay)
    if tokenizer.chat_template != native:
        raise RuntimeError("The explicit template overlay changed the checkpoint's default template")
    overlay_bytes = overlay.encode()
    report = {
        "status": "verified",
        "supported": True,
        "compatibility_verified": True,
        "quantized_repository": QUANTIZED_REPO,
        "quantized_revision": QUANTIZED_REVISION,
        "upstream_repository": UPSTREAM_REPO,
        "upstream_revision": UPSTREAM_REVISION,
        "upstream_metadata": upstream_api,
        "quantized_metadata": quantized_api,
        "upstream_small_files": upstream_files,
        "quantized_static_files": quantized_files,
        "identical_tokenizer_assets": identical_tokenizer,
        "identical_added_tokens_decoder": True,
        "special_token_ids": special,
        "tokenizer_config_diff_keys": sorted(differences),
        "identical_architecture_fields": {key: quantized_model[key] for key in ARCHITECTURE_FIELDS},
        "architecture_config_diff_keys": sorted(
            key for key in base_model.keys() | quantized_model.keys()
            if base_model.get(key) != quantized_model.get(key)
        ),
        "quantized_natively_loaded_eos_ids": native_eos,
        "upstream_generation_config": upstream_generation,
        "upstream_generation_config_used_for_inference": False,
        "candidate_decoding": {
            "max_steps": 13, "max_tokens_per_model_decision": 80, "sampling": "greedy",
            "eos": "unchanged native EOS from the quantized checkpoint",
            "text": "unmodified streaming chunks; no repair, stripping or constrained decoding",
        },
        "native_template_sha256": _sha(native.encode()),
        "overlay_template_sha256": _sha(overlay_bytes),
        "overlay_template_path": str(OVERLAY.relative_to(ROOT)),
        "extraction": "Exact UTF-8 bytes of chat_template from verified official upstream tokenizer_config.json",
        "tokenizer": type(tokenizer).__name__,
        "runtime": {name: version(name) for name in ("mlx", "mlx-lm", "transformers")},
        "trust_remote_code": False,
        "tokenizer_config_overwritten": False,
        "model_weights_loaded": False,
        "model_inference_run": False,
        "examples": examples,
    }
    for name, contents in upstream_raw.items():
        _save(SOURCE / name, contents)
    _save(OVERLAY, overlay_bytes)
    _save(REPORT, (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode())
    return report


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    result = probe()
    print(f'Compatible overlay {result["overlay_template_sha256"]}')
    print(REPORT)
