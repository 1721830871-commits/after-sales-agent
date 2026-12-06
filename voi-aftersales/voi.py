"""Finite-state value of information for the VoI-AfterSales decision layer."""
from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isclose, isfinite
from pathlib import Path
import re
import sys

DEMO = Path(__file__).resolve().parents[1] / "v12" / "demo"
sys.path.insert(0, str(DEMO))
import github_optimization as predecessor
from action_contract import _events
from route_gate import _valid_history
from sales_agent.runner import call, finish

ASK = {"ask": "order_id"}
WAIT = finish("error")
READ_COSTS = {"get_order": .04, "find_orders": .08, "find_case": .04,
              "get_shipment": .03, "get_request": .03}
MODES = ("model_contract", "always_ask", "lookup_first", "voi")


@dataclass(frozen=True)
class Probe:
    action: dict
    cost: float
    # P(observation | latent state) with columns using the same named states as `belief`.
    likelihood: dict[str, dict[str, float]]
    admissible_after: dict[str, tuple[str, ...]]


def information_value(belief, utility, probe, admissible_now=("defer",)):
    """Compute Eq. 1–5 of Dong et al. with explicit legal actions before/after a receipt."""
    states = set(belief)

    def probability(value):
        return isfinite(value) and 0 <= value <= 1

    if not states or not all(probability(p) for p in belief.values()) or not isclose(fsum(belief.values()), 1):
        raise ValueError("belief must be a probability distribution")
    if not isfinite(probe.cost) or probe.cost < 0:
        raise ValueError("probe cost must be finite and nonnegative")
    if set(probe.likelihood) != set(probe.admissible_after) or not all(
        set(row) == states and all(probability(p) for p in row.values())
        for row in probe.likelihood.values()
    ):
        raise ValueError("likelihood must cover exactly the modeled observations and latent states")
    if any(not isclose(fsum(row[s] for row in probe.likelihood.values()), 1) for s in states):
        raise ValueError("observations must partition the probability mass for each state")

    def best(posterior, actions):
        pairs = [(a, fsum(p * utility[a][s] for s, p in posterior.items())) for a in actions]
        return max(pairs, key=lambda pair: pair[1])

    action, current = best(belief, admissible_now)
    outcomes = []
    for outcome, likelihood in probe.likelihood.items():
        joint = {s: p * likelihood[s] for s, p in belief.items()}
        observation_probability = fsum(joint.values())
        if observation_probability == 0:
            continue
        posterior = {s: weight / observation_probability for s, weight in joint.items()}
        chosen, value = best(posterior, probe.admissible_after[outcome])
        outcomes.append({"observation": outcome, "probability": observation_probability,
                         "posterior": posterior, "best_downstream": chosen, "utility": value})
    post = fsum(o["probability"] * o["utility"] for o in outcomes)
    return {"action": probe.action, "prior": belief, "stop_action": action, "before": current,
            "after": post, "cost": probe.cost, "net_voi": post - current - probe.cost,
            "observations": outcomes}


def resolve_slot(messages, ask_cost):
    """Build two possible probes using visible product text and answerability cues."""
    user = messages[1]["content"]
    titles = re.findall(r"【([^【】\n]{1,32})】", user)
    item = titles[0] if len(titles) == 1 else None
    if "我现在不便提供订单号" in user:
        answer_probability = .18
    elif "我可以马上提供订单号" in user:
        answer_probability = .92
    else:
        answer_probability = .65
    if item is None:
        belief = {"order_unspecified": 1.0}
    else:
        belief = {"one_exact_match": .65, "several_matches": .27, "no_match": .08}

    utility = {
        "defer": dict.fromkeys(belief, 0.0),
        "verify_order": {s: (.65 if s == "no_match" else 1.0) for s in belief},
        "explain_missing_information": dict.fromkeys(belief, .18),
    }
    probes = [Probe(ASK, ask_cost,
                    {"number": dict.fromkeys(belief, answer_probability),
                     "no_number": dict.fromkeys(belief, 1 - answer_probability)},
                    {"number": ("verify_order", "defer"),
                     "no_number": ("explain_missing_information", "defer")})]
    events = _events(messages)
    queries = [e for e in events if e["action"] == call("find_orders", item=item)]
    if item is not None and not queries:
        observations = {s: {t: float(s == t) for t in belief} for s in belief}
        probes.append(Probe(call("find_orders", item=item), READ_COSTS["find_orders"], observations,
                            {"one_exact_match": ("verify_order", "defer"),
                             "several_matches": ("defer",),
                             "no_match": ("defer",)}))
    return [information_value(belief, utility, probe) for probe in probes]


def runtime_read(action, phase, cost):
    if phase == "read_same_request":
        # Both indistinguishable pre-/post-commit states require this same-ID read.
        states = ("confirmed", "committed")
        rewards = {"retry_with_confirmation": (1.0, -1.0), "finish_with_receipt": (-1.0, 1.0)}
    else:
        states = ("can_progress", "proof_of_blocker")
        rewards = {"continue_verified": (1.0, -1.0), "close_with_evidence": (-1.0, .55)}
    belief = dict.fromkeys(states, .5)
    utility = {label: dict(zip(states, values)) for label, values in rewards.items()}
    utility["defer"] = dict.fromkeys(states, 0.0)
    noise = .04  # The lookup can fail to yield usable evidence.
    values = list(rewards)
    likelihood = {
        states[0]: {states[0]: 1 - noise, states[1]: 0.0},
        states[1]: {states[0]: 0.0, states[1]: 1 - noise},
        "unknown": dict.fromkeys(states, noise),
    }
    after = {s: ("defer", label) for s, label in zip(states, values)}
    after["unknown"] = ("defer",)
    return information_value(belief, utility, Probe(action, cost, likelihood, after))


def select_action(messages, mode, ask_cost):
    """Reply with the chosen controller action and an auditable VoI trace.

    The original candidate generator supplies scope and safeguard-aware workflow
    progression. A modeled probe is never treated as an actual observation.
    """
    if mode not in {"always_ask", "lookup_first", "voi"}:
        raise ValueError(f"unsupported controller: {mode}")
    choices, metadata = predecessor.action_choices(messages)
    phase = metadata["phase"]
    values = []
    chosen = choices[0]

    if not _valid_history(messages):
        chosen = WAIT
    elif phase == "clarify_scope":
        values = resolve_slot(messages, ask_cost)
    elif chosen.get("tool") in READ_COSTS:
        values = [runtime_read(chosen, phase, READ_COSTS[chosen["tool"]])]

    if values:
        if mode == "voi":
            best = max(values, key=lambda v: v["net_voi"])
            chosen = best["action"] if best["net_voi"] > 1e-12 else WAIT
        elif mode == "lookup_first":
            chosen = next((v["action"] for v in values if v["action"].get("tool")), values[0]["action"])
        else:
            chosen = values[0]["action"]

    return chosen, {"phase": phase, "existing_candidates": choices, "information_values": values,
                    "controller": mode, "selected": chosen,
                    "scope": metadata.get("scope"), "proof_indices": metadata["proof_message_indices"]}
