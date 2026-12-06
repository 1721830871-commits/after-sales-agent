"""Domain-independent clarify-or-commit solver (Dong et al., ACL 2026 §4.1)."""
from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isclose, isfinite


@dataclass(frozen=True)
class Move:
    name: str
    action: dict
    utility: dict[str, float]


@dataclass(frozen=True)
class Outcome:
    name: str
    likelihood: dict[str, float]
    moves: tuple[Move, ...]


@dataclass(frozen=True)
class Probe:
    name: str
    action: dict
    cost: float
    outcomes: tuple[Outcome, ...]


@dataclass(frozen=True)
class Problem:
    belief: dict[str, float]
    act: tuple[Move, ...]
    information: tuple[Probe, ...]


def _best(belief, moves):
    if not moves:
        raise ValueError("At least one feasible action is required")
    return max(
        ((move, fsum(p * move.utility[state] for state, p in belief.items())) for move in moves),
        key=lambda rated: rated[1],
    )


def _probability(number):
    return isfinite(number) and 0 <= number <= 1


def choose(problem: Problem) -> tuple[dict, dict]:
    """Evaluate the best feasible commitment and every information action.

    Plans after hypothetical observations are scored for value. They cannot be
    returned for execution. The host must supply a real observation first.
    """
    belief = problem.belief
    if not belief or not isclose(fsum(belief.values()), 1) or not all(map(_probability, belief.values())):
        raise ValueError("Invalid belief distribution")
    immediate, v_now = _best(belief, problem.act)
    evaluated = []
    for probe in problem.information:
        if not isfinite(probe.cost) or probe.cost < 0:
            raise ValueError("Invalid information cost")
        if not probe.outcomes or any(
            set(y.likelihood) != set(belief) or not all(map(_probability, y.likelihood.values()))
            for y in probe.outcomes
        ):
            raise ValueError("Likelihood must cover every hypothesis")
        if not all(isclose(fsum(y.likelihood[s] for y in probe.outcomes), 1) for s in belief):
            raise ValueError("Likelihood must sum to one for each hypothesis")
        observations = []
        for y in probe.outcomes:
            joint = {s: prob * y.likelihood[s] for s, prob in belief.items()}
            mass = fsum(joint.values())
            if mass == 0:
                continue
            posterior = {s: weight/mass for s, weight in joint.items()}
            afterward, value = _best(posterior, y.moves)
            observations.append({"observation": y.name, "probability": mass, "posterior": posterior,
                                 "best_plan": afterward.name, "utility": value})
        expected = fsum(x["probability"] * x["utility"] for x in observations)
        evaluated.append({"name": probe.name, "action": probe.action, "cost": probe.cost,
                          "after": expected, "net_voi": expected-v_now-probe.cost,
                          "observations": observations})
    best = max(evaluated, key=lambda p:p["net_voi"], default=None)
    probe_wins = best is not None and best["net_voi"] > 1e-12
    chosen = best["action"] if probe_wins else immediate.action
    return chosen, {"prior": belief, "commitments": [{"name": a.name, "action": a.action,
                    "expected_utility": fsum(p*a.utility[s] for s,p in belief.items())} for a in problem.act],
                    "best_commitment": immediate.name, "v_now": v_now, "probes": evaluated,
                    "selection": "information" if probe_wins else "immediate", "action": chosen}
