"""Continue the old LoRA with matched, fully audited local SFT schedules."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

sys.dont_write_bytecode = True
import train_targeted as archived

ROOT = archived.ROOT
DEFAULTS = {
    "checkpoint": {"strategy": "fixed_final_optimizer_step", "step": 84},
    "batch_size": 4, "optimizer": "AdamW", "learning_rate": 0.0001,
    "weight_decay": 0.0, "grad_accumulation_steps": 1, "seed": 20261116,
    "max_seq_length": 2048, "steps_per_report": 7, "steps_per_eval": 84,
    "wall_seconds_cap": 1500, "total_optimizer_steps_cap": 84,
    "batch_schedule": "four independent deterministic shuffled epochs, original row indices",
    "input": "original native messages, no scoring metadata",
    "supervision": "final canonical assistant action plus native end-of-turn and newline",
    "checkpoint_selection": "fixed last step, no held-out selection",
}


def fixed_iterator(dataset, batch_size, max_seq_length, *, schedule, log, loop=False, **kwargs):
    """Use fixed example indices, independent of evaluation or length-bucket RNG."""
    import mlx.core as mx
    import numpy as np

    if batch_size != DEFAULTS["batch_size"] or not loop:
        raise ValueError("The controlled iterator is for full training batches only")
    for iteration, indices in enumerate(schedule, 1):
        selected = [dataset[index] for index in indices]
        sequences, offsets = zip(*selected)
        lengths = [len(tokens) for tokens in sequences]
        if max(lengths) > max_seq_length:
            raise ValueError("Frozen batch would truncate")
        padded = min(max_seq_length, 1 + 32 * ((max(lengths) + 31) // 32))
        array = np.zeros((batch_size, padded), dtype=np.int32)
        for row, tokens in enumerate(sequences):
            array[row, :len(tokens)] = tokens
        # The final assistant targets include EOT and newline. Prefix and padding
        # contribute no direct loss in the reused, gradient-checked implementation.
        target_tokens = sum(length - offset for length, offset in zip(lengths, offsets))
        record = {"optimizer_step": iteration, "example_indices": indices,
                  "sequence_lengths": lengths, "assistant_offsets": list(offsets),
                  "supervised_tokens": target_tokens,
                  "prompt_sha256": [sha256(archived.encode(list(tokens[:offset])).encode()).hexdigest()
                                    for tokens, offset in zip(sequences, offsets)]}
        log.append(record)
        yield mx.array(array), mx.array(list(zip(offsets, lengths)))


def schedule_for(count, steps, seed, batch_size):
    import numpy as np

    if count != 84 or steps != 84 or batch_size != 4:
        raise ValueError("This comparison preregisters 84 examples, 84 updates, batch size four")
    random = np.random.RandomState(seed)
    batches = []
    for _ in range(4):
        order = random.permutation(count).tolist()
        batches.extend(order[i:i + batch_size] for i in range(0, count, batch_size))
    return batches


def registration(data, cfg, freeze, settings):
    return {
        "frozen_protocol_sha256": archived.sha(freeze),
        "training_entry_sha256": archived.sha(Path(__file__).resolve()),
        "reused_training_entry_sha256": archived.sha(Path(archived.__file__)),
        "settings_sha256": archived.sha(settings),
        "data_sha256": {name: archived.sha(data / name) for name in ("train.jsonl", "dev.jsonl")},
        "settings": cfg,
        "schedule": schedule_for(84, cfg["checkpoint"]["step"], cfg["seed"], cfg["batch_size"]),
    }


def fit(out, data, cfg, freeze):
    import mlx_lm.tuner as tuner
    from mlx_lm.tuner.trainer import iterate_batches as archived_batches

    settings = out / "settings.json"
    archived.CONFIG = settings
    registered = registration(data, cfg, freeze, settings)
    if registered != archived.read(out / "registration.json"):
        raise RuntimeError("The training inputs differ from the registered bytes")
    batches = []
    original_train = tuner.train

    def controlled_batches(dataset, batch_size, max_seq_length, **opts):
        if not opts.get("loop", False):
            return archived_batches(dataset, batch_size, max_seq_length, **opts)
        return fixed_iterator(dataset, batch_size, max_seq_length,
                              schedule=registered["schedule"], log=batches, **opts)

    def controlled_train(*args, **kwargs):
        kwargs["iterate_batches"] = controlled_batches
        return original_train(*args, **kwargs)

    tuner.train = controlled_train
    try:
        # Reuse the original exact-resume, native token masking, gradient probe,
        # optimizer, fixed checkpoint, adapter-shape and finite-delta checks.
        archived.fit(out, data, cfg, freeze)
    finally:
        tuner.train = original_train
        archived.write(out / "consumed_batches.json", batches)
    if len(batches) != cfg["checkpoint"]["step"]:
        raise RuntimeError("The controlled schedule was not consumed exactly once")
    source_rows = [json.loads(line) for line in (data / "train.jsonl").read_text().splitlines()]
    consumed = [source_rows[index]["task_id"] for batch in batches for index in batch["example_indices"]]
    counts = {row["task_id"]: consumed.count(row["task_id"]) for row in source_rows}
    if len(source_rows) != len(counts) or set(counts.values()) != {4}:
        raise RuntimeError("Each unique example must be consumed exactly four times")
    audit = archived.read(out / "mask_audit.json")
    actual_supervised = sum(batch["supervised_tokens"] for batch in batches)
    expected_supervised = 4 * sum(row["supervised_tokens"] for row in audit["train"])
    if actual_supervised != expected_supervised:
        raise RuntimeError("Actual loss-target budget differs from the frozen four-epoch schedule")
    archived.write(out / "budget_audit.json", {
        "completed_optimizer_steps": len(batches), "samples_seen": len(consumed),
        "actual_supervised_tokens": actual_supervised, "expected_supervised_tokens": expected_supervised,
        "example_consumption_counts": counts,
        "schedule_sha256": sha256(archived.encode(registered["schedule"]).encode()).hexdigest(),
        "loss_mask_gradient_probe": audit["tested_training_loss"],
    })


def launch(out, data, cfg, freeze):
    started = perf_counter()
    archived.write(out / "attempt.json", {
        "started_utc": archived.utc(), "frozen_protocol_sha256": archived.sha(freeze),
        "settings_sha256": archived.sha(out / "settings.json"), "steps": cfg["checkpoint"]["step"],
    })
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "worker", "--out", str(out),
               "--data", str(data), "--freeze", str(freeze), "--steps", str(cfg["checkpoint"]["step"])]
    with (out / "worker.log").open("x") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        try:
            code = process.wait(timeout=cfg["wall_seconds_cap"])
        except BaseException:
            process.terminate()
            try:
                process.wait(3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            archived.write(out / "completion.json", {"status": "stopped", "wall_seconds": perf_counter() - started})
            raise
    if code:
        archived.write(out / "completion.json", {"status": "failed", "exit_code": code,
                                                   "wall_seconds": perf_counter() - started})
        raise RuntimeError(f"Training worker exited {code}; inspect {out / 'worker.log'}")
    metadata = archived.read(out / "adapter/training_run.json")
    budget = archived.read(out / "budget_audit.json")
    if metadata["status"] != "complete" or budget["completed_optimizer_steps"] != cfg["checkpoint"]["step"]:
        raise RuntimeError("Incomplete fixed checkpoint")
    archived.write(out / "completion.json", {
        "status": "complete", "wall_seconds": round(perf_counter() - started, 4),
        "adapter_sha256": metadata["adapter_weights_sha256"],
        "optimizer_steps": budget["completed_optimizer_steps"],
        "actual_supervised_tokens": budget["actual_supervised_tokens"],
    })
    print(archived.encode(archived.read(out / "completion.json")), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "train", "worker"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--steps", type=int, default=84)
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(ROOT):
        parser.error("Outputs must remain in the existing v12 tree")
    out.mkdir(parents=True, exist_ok=True)
    archived.local_environment(out)
    if args.phase == "preflight":
        archived.preflight(out)
        return
    if not args.data or not args.freeze or args.steps != 84:
        parser.error("Training requires --data, --freeze and exactly 84 registered steps")
    data, freeze = args.data.resolve(), args.freeze.resolve()
    if not data.is_relative_to(ROOT) or not freeze.is_relative_to(ROOT) or not freeze.is_file():
        parser.error("Supply local v12 datasets and a frozen protocol")
    archived.read(freeze)
    cfg = dict(DEFAULTS)
    if args.phase == "train":
        archived.write(out / "settings.json", cfg)
        archived.write(out / "registration.json", registration(data, cfg, freeze, out / "settings.json"))
        launch(out, data, cfg, freeze)
    else:
        if archived.read(out / "settings.json") != cfg:
            raise RuntimeError("Worker configuration differs from the registered settings")
        fit(out, data, cfg, freeze)


if __name__ == "__main__":
    main()
