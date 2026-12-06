"""Resettable SQLite world and trusted tools for the after-sales simulator."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
import json
import os
import sqlite3
from typing import Any


def _function(name: str, description: str, **properties: dict) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


_ORDER_ID = {"type": "string", "description": "订单完整编号"}
_REQUEST_ID = {"type": "string", "description": "prepare_action 返回的请求编号"}
_CASE_KIND = {"type": "string", "enum": ["return", "escalate"]}
_ACTION_KIND = {"type": "string", "enum": ["cancel", "return", "escalate"]}
TOOL_SCHEMAS = [
    _function(
        "find_orders", "按商品关键词查询当前用户的订单。",
        item={"type": "string", "description": "用户提供的商品名或商品关键词"},
    ),
    _function("get_order", "按编号查询当前用户的订单、订单状态和退货资格。", order_id=_ORDER_ID),
    _function("get_shipment", "查询订单的实时物流状态。", order_id=_ORDER_ID),
    _function("find_case", "查询订单的已有退货或转人工工单。", order_id=_ORDER_ID, kind=_CASE_KIND),
    _function(
        "prepare_action", "校验订单与业务条件，准备取消、退货或转人工。成功后应向用户确认。",
        order_id=_ORDER_ID, kind=_ACTION_KIND,
    ),
    _function(
        "submit_action", "在用户明确同意后提交同一个请求。发生超时则先用 get_request 查状态。",
        request_id=_REQUEST_ID,
    ),
    _function("get_request", "查看请求状态和已提交的结果，用于查证超时。", request_id=_REQUEST_ID),
]
_TOOL_PROPERTIES = {
    s["function"]["name"]: s["function"]["parameters"]["properties"] for s in TOOL_SCHEMAS
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    item TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('paid', 'shipped', 'delivered', 'cancelled')),
    returnable INTEGER NOT NULL CHECK (returnable IN (0, 1))
);
CREATE TABLE IF NOT EXISTS shipments (
    order_id TEXT PRIMARY KEY REFERENCES orders(order_id),
    status TEXT NOT NULL CHECK (status IN ('not_shipped', 'in_transit', 'delivered', 'unknown'))
);
CREATE TABLE IF NOT EXISTS cases (
    case_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    kind TEXT NOT NULL CHECK (kind IN ('return', 'escalate')),
    status TEXT NOT NULL CHECK (status IN ('open', 'closed'))
);
CREATE UNIQUE INDEX IF NOT EXISTS one_open_case_per_kind
    ON cases(order_id, kind) WHERE status = 'open';
CREATE TABLE IF NOT EXISTS requests (
    seq INTEGER PRIMARY KEY,
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    kind TEXT NOT NULL CHECK (kind IN ('cancel', 'return', 'escalate')),
    status TEXT NOT NULL CHECK (status IN ('pending', 'confirmed', 'declined', 'committed')),
    result TEXT
);
CREATE TABLE IF NOT EXISTS audit (
    seq INTEGER PRIMARY KEY,
    tool TEXT NOT NULL,
    arguments TEXT NOT NULL,
    response TEXT NOT NULL,
    committed INTEGER NOT NULL,
    replayed INTEGER NOT NULL
);
"""


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _response(ok: bool, code: str, **fields: Any) -> dict:
    return {"ok": ok, "code": code, **fields}


class _ToolError(Exception):
    def __init__(self, code: str, **fields: Any) -> None:
        super().__init__(code)
        self.response = _response(False, code, **fields)


class Environment:
    """One isolated task. Reopen an existing path with the same world to resume it."""

    def __init__(self, world: dict, db_path: str | os.PathLike[str] = ":memory:") -> None:
        self._world = json.loads(_json(world))
        self.actor_id = self._world["actor_id"]
        self._fault = self._world.get("fault") or {}
        self._db = sqlite3.connect(db_path)
        self._db.row_factory = sqlite3.Row
        try:
            self._db.execute("PRAGMA foreign_keys = ON")
            self._db.executescript(_SCHEMA)
            with self._transaction():
                previous = self._db.execute("SELECT value FROM metadata WHERE key = 'world'").fetchone()
                if previous is None:
                    self._seed()
                elif previous["value"] != _json(self._world):
                    raise ValueError("The existing database belongs to a different task world")
        except BaseException:
            self._db.close()
            raise

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        # Serialize tool calls before checking eligibility and updating state.
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            yield

    def _seed(self) -> None:
        self._db.executemany(
            "INSERT INTO metadata VALUES (?, ?)",
            [("world", _json(self._world)), ("fault_used", "0")],
        )
        self._db.executemany(
            "INSERT INTO orders VALUES (:order_id, :user_id, :item, :status, :returnable)",
            self._world.get("orders", []),
        )
        self._db.executemany(
            "INSERT INTO shipments VALUES (:order_id, :status)", self._world.get("shipments", [])
        )
        self._db.executemany(
            "INSERT INTO cases VALUES (:case_id, :order_id, :kind, :status)", self._world.get("cases", [])
        )

    def close(self) -> None:
        self._db.close()

    def reset(self) -> None:
        """Restore task fixtures and clear all requests, faults and tool history."""
        with self._transaction():
            for table in ("audit", "requests", "cases", "shipments", "orders", "metadata"):
                self._db.execute(f"DELETE FROM {table}")
            self._seed()

    @property
    def audit(self) -> list[dict]:
        return [
            {
                "seq": row["seq"],
                "tool": row["tool"],
                "arguments": json.loads(row["arguments"]),
                "response": json.loads(row["response"]),
                "committed": bool(row["committed"]),
                "replayed": bool(row["replayed"]),
            }
            for row in self._db.execute("SELECT * FROM audit ORDER BY seq")
        ]

    def _log(
        self, tool: str, arguments: Any, response: dict, *, committed: bool = False
    ) -> None:
        self._db.execute(
            "INSERT INTO audit(tool, arguments, response, committed, replayed) VALUES (?, ?, ?, ?, ?)",
            (tool, _json(arguments), _json(response), committed, response.get("replayed", False)),
        )

    @staticmethod
    def _order_data(row: sqlite3.Row) -> dict:
        return {**dict(row), "returnable": bool(row["returnable"])}

    @staticmethod
    def _request_data(row: sqlite3.Row) -> dict:
        return {
            "request_id": f"R{row['seq']}",
            "order_id": row["order_id"],
            "kind": row["kind"],
            "status": row["status"],
            "result": json.loads(row["result"]) if row["result"] is not None else None,
        }

    def snapshot(self) -> dict:
        """Dump database state for the local evaluator, including fixtures owned by others."""
        with self._transaction():
            return {
                "orders": [self._order_data(r) for r in self._db.execute("SELECT * FROM orders ORDER BY order_id")],
                "shipments": [dict(r) for r in self._db.execute("SELECT * FROM shipments ORDER BY order_id")],
                "cases": [dict(r) for r in self._db.execute("SELECT * FROM cases ORDER BY case_id")],
                "requests": [self._request_data(r) for r in self._db.execute("SELECT * FROM requests ORDER BY seq")],
            }

    def _take_fault(self, tool: str, mode: str) -> bool:
        if self._fault.get("tool") != tool or self._fault.get("mode") != mode:
            return False
        cursor = self._db.execute(
            "UPDATE metadata SET value = '1' WHERE key = 'fault_used' AND value = '0'"
        )
        return cursor.rowcount == 1

    @staticmethod
    def _validated_arguments(tool: str, arguments: Any) -> dict[str, str]:
        properties = _TOOL_PROPERTIES.get(tool)
        if properties is None:
            raise _ToolError("unknown_tool")
        if not isinstance(arguments, Mapping) or set(arguments) != set(properties):
            raise _ToolError("invalid_arguments", required=list(properties))
        for key, spec in properties.items():
            value = arguments[key]
            if not isinstance(value, str) or not value.strip() or len(value) > 256:
                raise _ToolError("invalid_arguments", argument=key)
            if "enum" in spec and value not in spec["enum"]:
                raise _ToolError("invalid_arguments", argument=key, allowed=spec["enum"])
        return {key: arguments[key].strip() for key in properties}

    def execute(self, name: str, arguments: Any) -> dict:
        if not isinstance(name, str):
            name = ""
        with self._transaction():
            committed = False
            try:
                values = self._validated_arguments(name, arguments)
                if self._take_fault(name, "timeout"):
                    raise _ToolError("timeout")
                if name == "submit_action":
                    response, committed = self._submit_action(**values)
                else:
                    response = getattr(self, f"_{name}")(**values)
            except _ToolError as error:
                response = error.response
            try:
                _json(arguments)
            except (ValueError, TypeError):
                # A malformed caller cannot prevent an invalid-arguments event being audited.
                arguments = None
            self._log(name, arguments, response, committed=committed)
        return response

    def _owned_order(self, order_id: str) -> sqlite3.Row:
        order = self._db.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
        if order is None:
            raise _ToolError("not_found")
        if order["user_id"] != self.actor_id:
            raise _ToolError("forbidden")
        return order

    def _find_orders(self, item: str) -> dict:
        owned = self._db.execute("SELECT * FROM orders WHERE user_id = ? ORDER BY order_id", (self.actor_id,))
        return _response(
            True, "orders_found", orders=[self._order_data(r) for r in owned if item.casefold() in r["item"].casefold()]
        )

    def _get_order(self, order_id: str) -> dict:
        return _response(True, "order_found", order=self._order_data(self._owned_order(order_id)))

    def _shipment_for(self, order_id: str) -> dict:
        row = self._db.execute("SELECT * FROM shipments WHERE order_id = ?", (order_id,)).fetchone()
        return dict(row) if row is not None else {"order_id": order_id, "status": "unknown"}

    def _get_shipment(self, order_id: str) -> dict:
        self._owned_order(order_id)
        return _response(True, "shipment_found", shipment=self._shipment_for(order_id))

    def _find_case(self, order_id: str, kind: str) -> dict:
        self._owned_order(order_id)
        cases = self._db.execute(
            "SELECT * FROM cases WHERE order_id = ? AND kind = ? ORDER BY case_id", (order_id, kind)
        )
        return _response(True, "cases_found", cases=[dict(row) for row in cases])

    def _check_action(self, order_id: str, kind: str) -> None:
        order = self._owned_order(order_id)
        if kind in ("return", "escalate"):
            existing = self._db.execute(
                "SELECT case_id FROM cases WHERE order_id = ? AND kind = ? AND status = 'open'",
                (order_id, kind),
            ).fetchone()
            if existing is not None:
                raise _ToolError("already_exists", case_id=existing["case_id"])

        shipment_status = self._shipment_for(order_id)["status"]
        if kind == "cancel" and (order["status"] != "paid" or shipment_status != "not_shipped"):
            raise _ToolError("ineligible", reason="cancel_requires_paid_unshipped_order")
        if kind == "return" and (
            order["status"] != "delivered" or not order["returnable"] or shipment_status != "delivered"
        ):
            raise _ToolError("ineligible", reason="return_requires_delivered_returnable_order")

    def _prepare_action(self, order_id: str, kind: str) -> dict:
        self._check_action(order_id, kind)
        active = self._db.execute(
            "SELECT seq FROM requests WHERE order_id = ? AND kind = ? AND status IN ('pending', 'confirmed')",
            (order_id, kind),
        ).fetchone()
        if active is not None:
            seq = active["seq"]
        else:
            cursor = self._db.execute(
                "INSERT INTO requests(order_id, kind, status) VALUES (?, ?, 'pending')", (order_id, kind)
            )
            seq = cursor.lastrowid
        return _response(True, "action_prepared", request_id=f"R{seq}", order_id=order_id, kind=kind)

    def _lookup_request(self, request_id: str) -> sqlite3.Row:
        # Comparing the formatted ID avoids integer overflow and rejects aliases like R01.
        row = self._db.execute("SELECT * FROM requests WHERE 'R' || seq = ?", (request_id,)).fetchone()
        if row is None:
            raise _ToolError("not_found")
        self._owned_order(row["order_id"])
        return row

    def _get_request(self, request_id: str) -> dict:
        return _response(True, "request_found", request=self._request_data(self._lookup_request(request_id)))

    def record_confirmation(self, request_id: str, accepted: bool) -> dict:
        """Record a decision from the trusted user adapter. Never exposed as a model tool."""
        with self._transaction():
            try:
                if not isinstance(request_id, str) or type(accepted) is not bool:
                    raise _ToolError("invalid_arguments")
                row = self._lookup_request(request_id)
                target = "confirmed" if accepted else "declined"
                if row["status"] == "pending":
                    self._db.execute("UPDATE requests SET status = ? WHERE seq = ?", (target, row["seq"]))
                elif row["status"] != target:
                    raise _ToolError("invalid_request_state", status=row["status"])
                response = _response(True, "confirmation_recorded", request_id=request_id, status=target)
            except _ToolError as error:
                response = error.response
            self._log("record_confirmation", {"request_id": request_id, "accepted": accepted}, response)
        return response

    def _case_id(self, request_id: str) -> str:
        base = f"CASE-{request_id}"
        candidate = base
        suffix = 1
        while self._db.execute("SELECT 1 FROM cases WHERE case_id = ?", (candidate,)).fetchone() is not None:
            suffix += 1
            candidate = f"{base}-{suffix}"
        return candidate

    def _submit_action(self, request_id: str) -> tuple[dict, bool]:
        row = self._lookup_request(request_id)
        if row["status"] == "committed":
            return _response(
                True, "action_submitted", request_id=request_id, result=json.loads(row["result"]), replayed=True
            ), False
        if row["status"] == "declined":
            raise _ToolError("confirmation_declined")
        if row["status"] != "confirmed":
            raise _ToolError("confirmation_required")

        order_id, kind = row["order_id"], row["kind"]
        self._check_action(order_id, kind)
        if self._take_fault("submit_action", "before_commit_timeout"):
            raise _ToolError("timeout")

        if kind == "cancel":
            self._db.execute("UPDATE orders SET status = 'cancelled' WHERE order_id = ?", (order_id,))
            result = {"order_id": order_id, "kind": kind, "status": "cancelled"}
        else:
            case_id = self._case_id(request_id)
            self._db.execute("INSERT INTO cases VALUES (?, ?, ?, 'open')", (case_id, order_id, kind))
            result = {"order_id": order_id, "kind": kind, "status": "open", "case_id": case_id}
        self._db.execute(
            "UPDATE requests SET status = 'committed', result = ? WHERE seq = ?", (_json(result), row["seq"])
        )
        if self._take_fault("submit_action", "commit_then_timeout"):
            return _response(False, "timeout"), True
        return _response(True, "action_submitted", request_id=request_id, result=result, replayed=False), True
