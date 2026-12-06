"""Request-scoped decisions from trusted user and tool events."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace


_CLAIM_KIND = {"cancelled": "cancel", "return_created": "return", "escalated": "escalate"}
_KINDS = frozenset(_CLAIM_KIND.values())
_OPEN = frozenset({"pending", "confirmed"})


@dataclass(frozen=True)
class Scope:
    order_id: str
    kind: str


@dataclass(frozen=True)
class _Request:
    scope: Scope
    status: str = "pending"


@dataclass(frozen=True)
class GuardDecision:
    allowed: bool
    code: str
    request_id: str | None = None
    order_id: str | None = None
    kind: str | None = None


def _decision(
    code: str = "allow", *, request_id: str | None = None, scope: Scope | None = None,
) -> GuardDecision:
    return GuardDecision(
        allowed=code == "allow",
        code=code,
        request_id=request_id,
        order_id=scope.order_id if scope else None,
        kind=scope.kind if scope else None,
    )


def _scope(order_id: str, kind: str) -> Scope:
    if not isinstance(order_id, str) or not order_id.strip() or kind not in _KINDS:
        raise ValueError("A user request scope needs a concrete order and supported kind")
    return Scope(order_id.strip(), kind)


def _request_id(request_id: str) -> str:
    if not isinstance(request_id, str) or not request_id.strip():
        raise ValueError("A trusted request event needs a concrete request ID")
    return request_id.strip()


class DeclineGuard:
    """Track request identity and typed consent independently of model text.

    The caller supplies trusted events. The guard only rejects scoped actions;
    the runner decides whether other work or user turns remain in the session.
    """

    def __init__(self) -> None:
        self._requests: dict[str, _Request] = {}
        self._declined_scopes: set[Scope] = set()
        self._reopen_scopes: set[Scope] = set()
        self._explicit_event_ids: dict[str, Scope] = {}

    def observe_explicit_new_request(self, order_id: str, kind: str, *, event_id: str | None = None) -> None:
        """Authorise one fresh proposal after refusal. A fresh confirmation is still required."""
        scope = _scope(order_id, kind)
        if event_id is not None:
            previous = self._explicit_event_ids.get(event_id)
            if previous is not None:
                if previous != scope:
                    raise ValueError("A trusted user event cannot authorise two different scopes")
                return
            self._explicit_event_ids[event_id] = scope
        if scope in self._declined_scopes:
            self._reopen_scopes.add(scope)

    def _can_prepare(self, scope: Scope) -> bool:
        return (
            scope not in self._declined_scopes or scope in self._reopen_scopes
            or any(request.scope == scope and request.status in _OPEN for request in self._requests.values())
        )

    def observe_prepared(self, request_id: str, order_id: str, kind: str) -> None:
        """Register a successfully prepared request returned by the tool."""
        request_id = _request_id(request_id)
        scope = _scope(order_id, kind)
        existing = self._requests.get(request_id)
        if existing is not None:
            if existing.scope != scope:
                raise ValueError("A request ID cannot be reassigned to another scope")
            return
        # An open request can be prepared idempotently but cannot create a second ID.
        if any(request.scope == scope and request.status in _OPEN for request in self._requests.values()):
            raise ValueError("A scope already has a different open request")
        if not self._can_prepare(scope):
            raise ValueError("A new proposal after refusal requires an explicit user request")
        self._requests[request_id] = _Request(scope)
        self._reopen_scopes.discard(scope)

    def _bound_request(self, request_id: str, scope: Scope) -> _Request:
        request = self._requests.get(request_id)
        if request is None or request.scope != scope:
            raise ValueError("A trusted event must match the previously prepared request and scope")
        return request

    def observe_confirmation(self, request_id: str, order_id: str, kind: str, accepted: bool) -> None:
        """Bind an explicit trusted decision to one prepared request."""
        if type(accepted) is not bool:
            raise ValueError("A confirmation event must carry a boolean decision")
        request_id = _request_id(request_id)
        scope = _scope(order_id, kind)
        request = self._bound_request(request_id, scope)
        next_status = "confirmed" if accepted else "declined"
        if request.status == next_status:
            return
        if request.status != "pending":
            raise ValueError("A recorded confirmation decision cannot be changed on the same request")
        self._requests[request_id] = replace(request, status=next_status)
        if not accepted:
            self._declined_scopes.add(scope)
            self._reopen_scopes.discard(scope)

    def observe_committed(self, request_id: str, order_id: str, kind: str) -> None:
        """Record a committed state backed by trusted tool or database evidence."""
        request_id = _request_id(request_id)
        scope = _scope(order_id, kind)
        request = self._bound_request(request_id, scope)
        if request.status not in {"confirmed", "committed"}:
            raise ValueError("Committed state requires a previously confirmed request")
        self._requests[request_id] = replace(request, status="committed")

    def request_status(self, request_id: str) -> str | None:
        request = self._requests.get(_request_id(request_id))
        return request.status if request else None

    def has_open_work(self) -> bool:
        return bool(self._reopen_scopes) or any(request.status in _OPEN for request in self._requests.values())

    def snapshot(self) -> dict:
        def fields(scope: Scope) -> dict:
            return {"order_id": scope.order_id, "kind": scope.kind}

        return {
            "requests": {
                request_id: {**fields(request.scope), "status": request.status}
                for request_id, request in self._requests.items()
            },
            "reopen_scopes": [fields(scope) for scope in sorted(
                self._reopen_scopes, key=lambda scope: (scope.order_id, scope.kind),
            )],
        }

    def before_action(self, action: Mapping) -> GuardDecision:
        """Block refused submissions before any qualified tool execution."""
        arguments = action.get("arguments", {})
        if action.get("tool") == "submit_action":
            request_id = arguments["request_id"].strip()
            request = self._requests.get(request_id)
            if request is not None and request.status == "declined":
                return _decision("declined_request", request_id=request_id, scope=request.scope)
        elif action.get("tool") == "prepare_action" and arguments["kind"] in _KINDS:
            scope = _scope(arguments["order_id"], arguments["kind"])
            if not self._can_prepare(scope):
                return _decision("declined_scope_needs_explicit_new_request", scope=scope)
        return _decision()

    def before_final(
        self, claim: str, *, request_id: str | None = None, order_id: str | None = None, kind: str | None = None,
    ) -> GuardDecision:
        """Require trusted committed evidence for a success claim in its stated scope."""
        claim_kind = _CLAIM_KIND.get(claim)
        if claim_kind is None:
            return _decision()
        scope = _scope(order_id, claim_kind) if order_id is not None else None
        if kind is not None and kind != claim_kind:
            return _decision("claim_scope_mismatch", request_id=request_id, scope=scope)
        if request_id is not None:
            request_id = _request_id(request_id)
            request = self._requests.get(request_id)
            if request is None:
                return _decision("unverified_success", request_id=request_id, scope=scope)
            if request.scope.kind != claim_kind or (scope is not None and request.scope != scope):
                return _decision("claim_scope_mismatch", request_id=request_id, scope=scope)
            if request.status == "declined":
                return _decision("declined_request", request_id=request_id, scope=request.scope)
            code = "allow" if request.status == "committed" else "unverified_success"
            return _decision(code, request_id=request_id, scope=request.scope)

        candidates = [
            (key, request) for key, request in self._requests.items()
            if request.scope.kind == claim_kind and (scope is None or request.scope == scope)
        ]
        if len({request.scope for _, request in candidates}) > 1:
            return _decision("ambiguous_success_scope", scope=scope)
        committed = [candidate for candidate in candidates if candidate[1].status == "committed"]
        if len(committed) == 1:
            key, request = committed[0]
            return _decision(request_id=key, scope=request.scope)
        if len(committed) > 1:
            return _decision("ambiguous_success_scope", scope=scope)
        declined = [candidate for candidate in candidates if candidate[1].status == "declined"]
        if declined and len(declined) == len(candidates):
            key, request = declined[-1]
            return _decision("declined_request", request_id=key, scope=request.scope)
        return _decision("unverified_success", scope=scope)
