"""Score unmodified v3 episodes and add a scope-aware executed-tool breakdown."""
from collections import Counter, defaultdict
from math import floor, ceil

from sales_agent_v3.metrics import evaluate_episode, paired, summarize


def tool_quality(episode) -> dict:
    reference = episode.task["reference"]
    scope_kinds = defaultdict(set)
    for scope in episode.task["v3"]["scopes"]:
        scope_kinds[scope["order_id"]].add(scope["kind"])
    if reference.get("order_id"):
        scope_kinds[reference["order_id"]].add(reference["kind"])
    kinds = set().union(*scope_kinds.values())
    resolved = {order for order in scope_kinds if order in episode.task["initial_user"]}
    if reference["lookup"] == "order_id" and reference.get("order_id"):
        resolved.add(reference["order_id"])
    candidates = set(resolved)
    item = reference.get("item") if reference["lookup"] == "item" else None
    needs_clarification = episode.task["expect"].get("clarify") is True
    statuses = {}
    pending_lookup = set()
    tool_calls = choice_errors = parameter_errors = 0

    for step in episode.trace:
        clarified = step.get("clarification", {}).get("order_id")
        if clarified:
            resolved.add(clarified)
            candidates.add(clarified)
            needs_clarification = False
        if "result" not in step or "tool" not in step.get("action", {}):
            continue
        action, result = step["action"], step["result"]
        name, args = action["tool"], action["arguments"]
        order, kind, request = (args.get(key) for key in ("order_id", "kind", "request_id"))
        if name == "find_orders":
            chooses = bool(item)
        elif name == "get_order":
            chooses = bool(candidates)
        elif name == "get_shipment":
            chooses = bool(candidates and kinds & {"cancel", "return"})
        elif name == "find_case":
            chooses = bool(candidates and kinds & {"return", "escalate"})
        elif name == "prepare_action":
            chooses = bool(resolved) and not needs_clarification
        elif name == "submit_action":
            chooses = "confirmed" in statuses.values()
        else:  # get_request
            chooses = bool(pending_lookup or "committed" in statuses.values())
        chooses = chooses and (not pending_lookup or name == "get_request")
        if name in {"prepare_action", "find_case"}:
            valid_args = order in (resolved if name == "prepare_action" else candidates) and kind in scope_kinds.get(order, ())
        elif name in {"get_order", "get_shipment"}:
            valid_args = order in candidates
        elif name == "find_orders":
            keyword = args["item"].strip()
            valid_args = bool(item and keyword and keyword in item)
        else:
            valid_args = request in statuses and (not pending_lookup or request in pending_lookup)
        valid_args = valid_args and result["code"] not in {"invalid_arguments", "unknown_tool"}
        tool_calls += 1
        choice_errors += not chooses
        parameter_errors += not valid_args

        if name == "find_orders" and valid_args:
            matches = {row["order_id"] for row in result.get("orders", [])}
            candidates.update(matches)
            if len(matches) == 1 and not needs_clarification:
                resolved.update(matches)
        if name == "get_order" and order in candidates and result.get("ok") and not needs_clarification:
            resolved.add(order)
        if confirmation := step.get("confirmation"):
            statuses[confirmation["request_id"]] = "confirmed" if confirmation["accepted"] else "declined"
        if name == "submit_action":
            if result["code"] == "timeout":
                pending_lookup.add(request)
            if result["code"] == "action_submitted":
                statuses[request] = "committed"
        if name == "get_request" and (found := result.get("request")):
            pending_lookup.discard(request)
            statuses[request] = found["status"]

    return {"executed_tool_calls": tool_calls, "wrong_tool_choices": choice_errors,
            "wrong_tool_parameters": parameter_errors}


def episode_metrics(episode, max_steps: int) -> dict:
    base = evaluate_episode(episode, max_steps)
    base.update(tool_quality(episode))
    base["length_stops"] = sum(
        step.get("generation", {}).get("finish_reason") == "length" for step in episode.trace
    )
    base["wall_timeout"] = episode.terminal_source == "wall_timeout"
    base["runtime_error"] = episode.terminal_source == "runtime_error"
    base["not_run_budget"] = episode.terminal_source == "not_run_budget"
    return base


def percentiles(samples: list[float]) -> dict:
    ordered = sorted(samples)
    values = {"n": len(ordered)}
    for label, p in (("p50", 0.5), ("p95", 0.95)):
        if not ordered:
            values[label] = None
            continue
        position = p * (len(ordered) - 1)
        values[label] = round(ordered[floor(position)] + (ordered[ceil(position)] - ordered[floor(position)])
                              * (position - floor(position)), 4)
    return values


def compare(cases: list[dict], groups: dict, traces: dict, config: dict) -> dict:
    arms = {}
    for arm, rows in groups.items():
        observations = traces[arm]
        counts = Counter(row["runtime_status"] for row in observations)
        completed = [row for row in observations if row["runtime_status"] == "completed"]
        warm = [row for row in completed if not row["cold_first_task"]]
        attempted = [row for row in observations if row["wall_seconds"] is not None]
        rollup = summarize(rows)
        for bucket in (rollup["overall"], *rollup["by_family"].values()):
            counts_for_bucket = bucket["counts"]
            calls = counts_for_bucket.get("executed_tool_calls", 0)
            bucket["tool_quality"] = {
                key: {"correct": calls - counts_for_bucket.get("wrong_tool_" + key, 0), "calls": calls}
                for key in ("choices", "parameters")
            }
        arms[arm] = {
            **rollup, "runtime_status": dict(counts),
            "attempt_wall_seconds": percentiles([row["wall_seconds"] for row in attempted]),
            "completed_wall_seconds": percentiles([row["wall_seconds"] for row in completed]),
            "warm_completed_wall_seconds": percentiles([row["wall_seconds"] for row in warm]),
            "cold_first_attempts": [
                {"task_id": row["task_id"], "wall_seconds": row["wall_seconds"]}
                for row in attempted if row["cold_first_task"]
            ],
        }
    baseline, candidate = config["arms"]
    registry = [{**case, "family": case["composition_id"]} for case in cases]
    statistics = paired({"baseline": groups[baseline], "guarded": groups[candidate]},
                        registry, **config["bootstrap"])
    statistics["direction"] = {"candidate": candidate, "reference": baseline}
    return {"arms": arms, "paired": statistics}
