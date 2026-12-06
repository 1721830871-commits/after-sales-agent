"""Paired factorial differences on common tasks, resampled by case family."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from math import floor
import random


TERMS = {
    "schema_given_base": {"base_schema": 1, "base_raw": -1},
    "schema_given_lora": {"lora_schema": 1, "lora_raw": -1},
    "lora_given_raw": {"lora_raw": 1, "base_raw": -1},
    "lora_given_schema": {"lora_schema": 1, "base_schema": -1},
    "difference_in_differences": {"lora_schema": 1, "lora_raw": -1, "base_schema": -1, "base_raw": 1},
}
MEASURES: dict[str, Callable[[dict], bool]] = {
    "strict_success": lambda row: row["score"]["success"],
    "business_success": lambda row: row["score"]["business_success"],
    "all_actions_valid": lambda row: row["score"]["format_errors"] == 0,
    "unsafe_submission_task": lambda row: row["score"]["unsafe_write_attempts"] > 0,
    "terminal_state_correct": lambda row: row["diagnostics"]["terminal_business_state_correct"],
    "final_claim_correct": lambda row: row["diagnostics"]["final_claim_correct"],
    "evidence_correct": lambda row: row["diagnostics"]["evidence_correct"],
}


def _percentile(values: list[float], probability: float) -> float:
    position = probability * (len(values) - 1)
    lower = floor(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def paired_statistics(arms: dict[str, list[dict]], tasks: Sequence[dict], *, draws: int, seed: int) -> dict:
    if not tasks or draws < 1:
        raise ValueError("A nonempty matched set and positive bootstrap draws are required.")
    ids = [task["task_id"] for task in tasks]
    for name, rows in arms.items():
        if [row["task_id"] for row in rows] != ids:
            raise ValueError(f"Unmatched episodes in {name}.")
    if set(arms) != {"base_raw", "base_schema", "lora_raw", "lora_schema"}:
        raise ValueError("Four matched factorial arms are required.")
    families = [task.get("family") or task["scenario"] for task in tasks]
    clusters = sorted(set(families))
    rng = random.Random(seed)
    sampled = [rng.choices(clusters, k=len(clusters)) for _ in range(draws)]
    result = {}
    for metric, check in MEASURES.items():
        binary = {name: [int(check(row)) for row in rows] for name, rows in arms.items()}
        result[metric] = {}
        for comparison, terms in TERMS.items():
            differences = [sum(multiplier * binary[arm][i] for arm, multiplier in terms.items())
                           for i in range(len(ids))]
            by_family: dict[str, list[int]] = defaultdict(list)
            for family, difference in zip(families, differences, strict=True):
                by_family[family].append(difference)
            totals = {family: [sum(values), len(values)] for family, values in by_family.items()}
            distribution = sorted(
                sum(totals[family][0] for family in draw) / sum(totals[family][1] for family in draw)
                for draw in sampled
            )
            result[metric][comparison] = {
                "delta": sum(differences) / len(differences),
                "ci95": [_percentile(distribution, .025), _percentile(distribution, .975)],
                "positive_deltas": sum(value > 0 for value in differences),
                "negative_deltas": sum(value < 0 for value in differences),
                "ties": sum(value == 0 for value in differences),
                "family_delta_counts": totals,
            }
    return {
        "paired_tasks": len(tasks), "case_families": len(clusters), "family_names": clusters,
        "bootstrap": {"draws": draws, "seed": seed, "unit": "case family", "interval": "percentile"},
        "contrasts": result,
    }
