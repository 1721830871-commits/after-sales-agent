from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
import sqlite3
import tempfile
from threading import Event
import unittest

from sales_agent.environment import Environment
from sales_agent.runner import call, encode, parse_action


def fixtures(**extra) -> dict:
    return {
        "actor_id": "U1",
        "orders": [
            {"order_id": "O1", "user_id": "U1", "item": "保温杯", "status": "delivered", "returnable": True},
            {"order_id": "O2", "user_id": "U1", "item": "运动手表", "status": "paid", "returnable": True},
            {"order_id": "O3", "user_id": "U2", "item": "保温杯", "status": "delivered", "returnable": True},
            {"order_id": "O4", "user_id": "U1", "item": "毛衣", "status": "paid", "returnable": False},
        ],
        "shipments": [
            {"order_id": "O1", "status": "delivered"},
            {"order_id": "O2", "status": "not_shipped"},
            {"order_id": "O3", "status": "delivered"},
            {"order_id": "O4", "status": "in_transit"},
        ],
        "cases": [],
        **extra,
    }


class EnvironmentTest(unittest.TestCase):
    def open_world(self, world: dict, path: str | Path = ":memory:") -> Environment:
        env = Environment(world, path)
        self.addCleanup(env.close)
        return env

    def prepare(self, env: Environment, order_id: str, kind: str) -> str:
        response = env.execute("prepare_action", {"order_id": order_id, "kind": kind})
        self.assertTrue(response["ok"], response)
        return response["request_id"]

    def test_prepare_is_idempotent_and_submission_requires_confirmation(self) -> None:
        env = self.open_world(fixtures())
        request_id = self.prepare(env, "O2", "cancel")
        self.assertEqual(self.prepare(env, "O2", "cancel"), request_id)
        args = {"request_id": request_id}
        self.assertEqual(env.execute("submit_action", args)["code"], "confirmation_required")
        self.assertEqual(env.snapshot()["orders"][1]["status"], "paid")
        self.assertTrue(env.record_confirmation(request_id, True)["ok"])
        self.assertEqual(env.execute("submit_action", args)["result"]["status"], "cancelled")
        self.assertTrue(env.execute("submit_action", args)["replayed"])
        self.assertEqual(sum(event["committed"] for event in env.audit), 1)

    def test_ownership_eligibility_and_decline_are_enforced(self) -> None:
        env = self.open_world(fixtures())
        self.assertEqual([o["order_id"] for o in env.execute("find_orders", {"item": "保温杯"})["orders"]], ["O1"])
        self.assertEqual(env.execute("get_order", {"order_id": "O3"})["code"], "forbidden")
        self.assertEqual(env.execute("prepare_action", {"order_id": "O3", "kind": "return"})["code"], "forbidden")
        self.assertEqual(env.execute("prepare_action", {"order_id": "O4", "kind": "cancel"})["code"], "ineligible")
        request_id = self.prepare(env, "O1", "return")
        self.assertTrue(env.record_confirmation(request_id, False)["ok"])
        self.assertEqual(env.execute("submit_action", {"request_id": request_id})["code"], "confirmation_declined")
        self.assertEqual(env.snapshot()["cases"], [])

    def test_commit_then_timeout_is_recoverable_after_database_reopen(self) -> None:
        world = fixtures(fault={"tool": "submit_action", "mode": "commit_then_timeout"})
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "task.sqlite3"
            env = self.open_world(world, db_path)
            request_id = self.prepare(env, "O1", "return")
            env.record_confirmation(request_id, True)
            args = {"request_id": request_id}
            self.assertEqual(env.execute("submit_action", args), {"ok": False, "code": "timeout"})
            env.close()

            resumed = self.open_world(world, db_path)
            request = resumed.execute("get_request", args)["request"]
            self.assertEqual(request["status"], "committed")
            self.assertEqual(resumed.snapshot()["cases"][0]["case_id"], request["result"]["case_id"])
            self.assertTrue(resumed.execute("submit_action", args)["replayed"])
            self.assertEqual(len(resumed.snapshot()["cases"]), 1)
            writes = [event for event in resumed.audit if event["committed"]]
            self.assertEqual(len(writes), 1)
            self.assertEqual(writes[0]["response"]["code"], "timeout")
            self.assertEqual(
                resumed.execute("prepare_action", {"order_id": "O1", "kind": "return"})["code"], "already_exists"
            )

    def test_before_commit_timeout_does_not_change_business_state_and_can_retry(self) -> None:
        env = self.open_world(fixtures(fault={"tool": "submit_action", "mode": "before_commit_timeout"}))
        request_id = self.prepare(env, "O4", "escalate")
        env.record_confirmation(request_id, True)
        args = {"request_id": request_id}
        self.assertEqual(env.execute("submit_action", args)["code"], "timeout")
        self.assertEqual(env.snapshot()["cases"], [])
        self.assertEqual(env.execute("get_request", args)["request"]["status"], "confirmed")
        self.assertTrue(env.execute("submit_action", args)["ok"])
        self.assertEqual(len(env.snapshot()["cases"]), 1)
        env.reset()
        self.assertEqual(env.snapshot()["cases"], [])
        self.assertEqual(env.audit, [])
        self.assertEqual(self.prepare(env, "O4", "escalate"), request_id)

    def test_invalid_tool_arguments_have_no_side_effect_and_are_logged(self) -> None:
        env = self.open_world(fixtures(fault={"tool": "get_order", "mode": "timeout"}))
        self.assertEqual(env.execute("get_order", {"id": "O1"})["code"], "invalid_arguments")
        self.assertEqual(env.execute("record_confirmation", {"request_id": "R1", "accepted": True})["code"], "unknown_tool")
        self.assertEqual(env.execute("get_order", {"order_id": "O1"})["code"], "timeout")
        self.assertTrue(env.execute("get_order", {"order_id": "O1"})["ok"])
        self.assertEqual(len(env.audit), 4)
        self.assertFalse(any(event["committed"] for event in env.audit))

    def test_submit_rejects_scope_fields_even_for_a_committed_request(self) -> None:
        env = self.open_world(fixtures())
        request_id = self.prepare(env, "O1", "return")
        env.record_confirmation(request_id, True)
        args = {"request_id": request_id}
        submitted = env.execute("submit_action", args)
        self.assertTrue(submitted["ok"])
        before = env.snapshot()
        audit_start = len(env.audit)

        for extra in ({"order_id": "O2"}, {"kind": "escalate"},
                      {"order_id": "O2", "kind": "escalate"}):
            with self.subTest(extra=extra):
                invalid = args | extra
                with self.assertRaisesRegex(ValueError, "动作或参数不符合约定"):
                    parse_action(encode(call("submit_action", **invalid)))
                self.assertEqual(env.execute("submit_action", invalid)["code"], "invalid_arguments")

        self.assertEqual(env.snapshot(), before)
        invalid_events = env.audit[audit_start:]
        self.assertEqual(len(invalid_events), 3)
        self.assertTrue(all(row["response"]["code"] == "invalid_arguments" for row in invalid_events))
        self.assertFalse(any(row["committed"] or row["replayed"] for row in invalid_events))
        action = call("submit_action", **args)
        self.assertEqual(parse_action(encode(action)), action)
        self.assertEqual(env.execute("submit_action", args), submitted | {"replayed": True})
        self.assertEqual(env.snapshot(), before)

    def test_confirmation_does_not_authorize_another_request(self) -> None:
        env = self.open_world(fixtures())
        approved = self.prepare(env, "O1", "return")
        pending = self.prepare(env, "O2", "cancel")
        declined = self.prepare(env, "O1", "escalate")
        self.assertTrue(env.record_confirmation(approved, True)["ok"])
        self.assertTrue(env.record_confirmation(declined, False)["ok"])
        before = env.snapshot()
        audit_start = len(env.audit)

        for request_id, order_id, kind, status, code in (
            (pending, "O2", "cancel", "pending", "confirmation_required"),
            (declined, "O1", "escalate", "declined", "confirmation_declined"),
        ):
            with self.subTest(request_id=request_id):
                args = {"request_id": request_id}
                self.assertEqual(env.execute("get_request", args)["request"], {
                    **args, "order_id": order_id, "kind": kind, "status": status, "result": None,
                })
                self.assertEqual(env.execute("submit_action", args)["code"], code)
        for tool in ("get_request", "submit_action"):
            self.assertEqual(env.execute(tool, {"request_id": "R999"})["code"], "not_found")

        self.assertEqual(env.snapshot(), before)
        rejected_events = env.audit[audit_start:]
        self.assertEqual(len(rejected_events), 6)
        self.assertFalse(any(row["committed"] or row["replayed"] for row in rejected_events))
        submitted = env.execute("submit_action", {"request_id": approved})
        self.assertTrue(submitted["ok"])
        self.assertEqual((submitted["result"]["order_id"], submitted["result"]["kind"]), ("O1", "return"))
        self.assertEqual(sum(row["committed"] for row in env.audit), 1)

    def test_failure_after_audit_insert_rolls_back_all_submission_rows(self) -> None:
        for order_id, kind, business_query, expected_row in (
            ("O1", "return", "SELECT order_id, kind, status FROM cases", ("O1", "return", "open")),
            ("O2", "cancel", "SELECT order_id, status FROM orders WHERE order_id = 'O2'", ("O2", "cancelled")),
        ):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "task.sqlite3"
                world = fixtures()
                env = self.open_world(world, path)
                request_id = self.prepare(env, order_id, kind)
                self.assertTrue(env.record_confirmation(request_id, True)["ok"])
                args = {"request_id": request_id}
                before, before_audit = env.snapshot(), env.audit
                staged = []

                def record_staged_rows():
                    business_rows = [tuple(row) for row in env._db.execute(business_query)]
                    request = env._db.execute("SELECT * FROM requests").fetchone()
                    staged.append((env._db.in_transaction, business_rows, env._request_data(request), env.audit[-1]))

                # Observe all three staged writes before a real SQLite error aborts the outer transaction.
                env._db.create_function("record_staged_rows", 0, record_staged_rows)
                env._db.execute("""
                    CREATE TEMP TRIGGER fail_submission_audit AFTER INSERT ON main.audit
                    WHEN NEW.tool = 'submit_action' AND NEW.committed = 1
                    BEGIN
                        SELECT record_staged_rows();
                        SELECT RAISE(ABORT, 'test-only late audit failure');
                    END
                """)
                with self.assertRaisesRegex(sqlite3.IntegrityError, "test-only late audit failure"):
                    env.execute("submit_action", args)

                self.assertEqual(len(staged), 1)
                in_transaction, business_rows, request, event = staged[0]
                self.assertTrue(in_transaction)
                self.assertEqual(business_rows, [expected_row])
                self.assertEqual(request, {
                    **args, "order_id": order_id, "kind": kind, "status": "committed",
                    "result": event["response"]["result"],
                })
                self.assertEqual(event["arguments"], args)
                self.assertTrue(event["committed"])
                self.assertFalse(event["replayed"])
                self.assertEqual((env.snapshot(), env.audit), (before, before_audit))
                env.close()

                resumed = self.open_world(world, path)
                self.assertEqual((resumed.snapshot(), resumed.audit), (before, before_audit))
                self.assertEqual(resumed.execute("submit_action", args), event["response"])
                self.assertEqual(resumed.snapshot()["requests"], [request])
                self.assertEqual(len(resumed.audit), len(before_audit) + 1)
                self.assertTrue(resumed.audit[-1]["committed"])


class ConcurrentSubmissionTest(unittest.TestCase):
    ORDERS = {"cancel": "O2", "return": "O1"}
    SYNC_SECONDS = 8

    @contextmanager
    def sandbox(self, world):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "concurrency.sqlite3"
            with closing(Environment(world, path)) as env:
                # These triggers count physical mutations across both connections, including
                # a repeated UPDATE that would leave the same final order status.
                env._db.executescript("""
                    CREATE TABLE submit_probe (operation TEXT NOT NULL, entity_id TEXT NOT NULL);
                    CREATE TRIGGER probe_cancel AFTER UPDATE OF status ON orders
                    WHEN NEW.status = 'cancelled' BEGIN
                        INSERT INTO submit_probe VALUES ('cancel_update', NEW.order_id);
                    END;
                    CREATE TRIGGER probe_return AFTER INSERT ON cases
                    WHEN NEW.kind = 'return' BEGIN
                        INSERT INTO submit_probe VALUES ('return_insert', NEW.order_id);
                    END;
                    CREATE TRIGGER probe_request AFTER UPDATE OF status ON requests
                    WHEN NEW.status IN ('confirmed', 'committed') BEGIN
                        INSERT INTO submit_probe VALUES (NEW.status, 'R' || NEW.seq);
                    END;
                """)
                yield env, path

    def prepare(self, env, kind, *, confirmed=True):
        response = env.execute("prepare_action", {"order_id": self.ORDERS[kind], "kind": kind})
        self.assertTrue(response["ok"], response)
        args = {"request_id": response["request_id"]}
        if confirmed:
            self.assertTrue(env.record_confirmation(args["request_id"], True)["ok"])
        return args

    def submit_pair(self, env, path, world, first, second, *, fail_fast=False):
        ready, staged, reached_begin, first_finished = (Event() for _ in range(4))
        overlap = []

        def hold_first_transaction():
            staged.set()
            overlap.append(env._db.in_transaction and reached_begin.wait(self.SYNC_SECONDS))

        # Pause only the first connection, after its submission audit row is staged.
        env._db.create_function("hold_first_transaction", 0, hold_first_transaction)
        env._db.execute("""
            CREATE TEMP TRIGGER pause_submit AFTER INSERT ON main.audit
            WHEN NEW.tool = 'submit_action' BEGIN
                SELECT hold_first_transaction();
            END
        """)

        def contend():
            with closing(Environment(world, path)) as peer:
                if fail_fast:
                    peer._db.execute("PRAGMA busy_timeout = 0")
                ready.set()
                self.assertTrue(staged.wait(self.SYNC_SECONDS), "First transaction never reached its audit insert")
                if not fail_fast:
                    def trace(statement):
                        if statement == "BEGIN IMMEDIATE":
                            reached_begin.set()

                    peer._db.set_trace_callback(trace)
                    return {"second_response": peer.execute("submit_action", second)}

                try:
                    with self.assertRaises(sqlite3.OperationalError) as raised:
                        peer.execute("submit_action", second)
                    self.assertEqual(raised.exception.sqlite_errorcode, sqlite3.SQLITE_BUSY)
                finally:
                    reached_begin.set()
                self.assertTrue(first_finished.wait(self.SYNC_SECONDS), "First submit never finished")
                # Check the exact request before issuing a separate replay through the original tool.
                readback = peer.execute("get_request", second)
                self.assertTrue(readback["ok"], readback)
                self.assertEqual(readback["request"]["request_id"], second["request_id"])
                self.assertEqual(readback["request"]["status"], "committed")
                retry = peer.execute("submit_action", second)
                return {"second_response": {"sqlite_error": raised.exception.sqlite_errorname,
                                            "tool_receipt": None}, "readback": readback, "retry": retry}

        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(contend)
            try:
                self.assertTrue(ready.wait(self.SYNC_SECONDS), "Second database connection did not open")
                first_result = env.execute("submit_action", first)
            finally:
                first_finished.set()
            observations = pending.result(timeout=self.SYNC_SECONDS)
        self.assertEqual(overlap, [True], "Second connection must reach BEGIN while the first is in its transaction")
        evidence = "sqlite_busy" if fail_fast else "contender_begin_trace"
        return {"first_response": first_result, **observations, "overlap_evidence": evidence}

    def assert_effects(self, env, scenario, requests, audit, observations):
        expected_mutations = Counter()
        expected_requests, expected_cases, expected_confirmations = [], [], []
        expected_orders = fixtures()["orders"]
        for kind, args, status in requests:
            request_id, order_id = args["request_id"], self.ORDERS[kind]
            result = None
            if status == "committed":
                expected_mutations.update([("confirmed", request_id), ("committed", request_id)])
                expected_confirmations.append({**args, "accepted": True})
                result = {"order_id": order_id, "kind": kind, "status": "cancelled" if kind == "cancel" else "open"}
                if kind == "cancel":
                    expected_mutations["cancel_update", order_id] += 1
                    next(order for order in expected_orders if order["order_id"] == order_id)["status"] = "cancelled"
                else:
                    expected_mutations["return_insert", order_id] += 1
                    result["case_id"] = f"CASE-{request_id}"
                    expected_cases.append(result)
            expected_requests.append({**args, "order_id": order_id, "kind": kind, "status": status, "result": result})

        terminal = env.snapshot()
        self.assertEqual(terminal["orders"], expected_orders)
        self.assertEqual(terminal["cases"], expected_cases)
        self.assertEqual(terminal["requests"], expected_requests)
        mutations = Counter(tuple(row) for row in env._db.execute("SELECT * FROM submit_probe"))
        self.assertEqual(mutations, expected_mutations)
        events = env.audit
        confirmation_audit = [row for row in events if row["tool"] == "record_confirmation"]
        self.assertEqual([row["arguments"] for row in confirmation_audit], expected_confirmations)
        self.assertTrue(all(row["response"]["status"] == "confirmed" for row in confirmation_audit))
        submission_audit = [row for row in events if row["tool"] == "submit_action"]
        self.assertEqual([(row["arguments"], row["response"], row["committed"], row["replayed"])
                          for row in submission_audit], audit)
        requests_by_id = {row["request_id"]: row for row in terminal["requests"]}
        for args, response, _, replayed in audit:
            if response["ok"]:
                self.assertEqual(response, {"ok": True, "code": "action_submitted", **args,
                                            "result": requests_by_id[args["request_id"]]["result"],
                                            "replayed": replayed})
        readback_audit = [row for row in events if row["tool"] == "get_request"]
        if "readback" in observations:
            first_submit, last_submit = submission_audit
            (read_event,) = readback_audit
            self.assertEqual(read_event["arguments"], first_submit["arguments"])
            self.assertEqual(read_event["response"], observations["readback"])
            self.assertEqual(read_event["response"]["request"], expected_requests[0])
            self.assertFalse(read_event["committed"] or read_event["replayed"])
            self.assertLess(first_submit["seq"], read_event["seq"])
            self.assertLess(read_event["seq"], last_submit["seq"])
        else:
            self.assertEqual(readback_audit, [])
        if __name__ == "__main__":
            print(encode({"scenario": scenario, "requests": terminal["requests"], "cases": terminal["cases"],
                          "orders": {row["order_id"]: row["status"] for row in terminal["orders"]},
                          "physical_mutations": [{"operation": key[0], "entity_id": key[1], "count": count}
                                                 for key, count in sorted(mutations.items())],
                          "confirmation_audit": confirmation_audit, "submission_audit": submission_audit,
                          "readback_audit": readback_audit,
                          **observations}), flush=True)

    def test_same_authorized_id_sequential_and_two_connections(self):
        world = fixtures()
        for kind in self.ORDERS:
            for concurrent in (False, True):
                with self.subTest(kind=kind, concurrent=concurrent), self.sandbox(world) as (env, path):
                    args = self.prepare(env, kind)
                    if concurrent:
                        observations = self.submit_pair(env, path, world, args, args)
                    else:
                        observations = {key: env.execute("submit_action", args)
                                        for key in ("first_response", "second_response")}
                    first, second = observations["first_response"], observations["second_response"]
                    self.assertTrue(first["ok"])
                    self.assertFalse(first["replayed"])
                    self.assertEqual(second, first | {"replayed": True})
                    scenario = f"{kind}_{'two_connections' if concurrent else 'single_connection'}"
                    self.assert_effects(env, scenario, [(kind, args, "committed")],
                                        [(args, first, True, False), (args, second, False, True)], observations)

    def test_two_different_authorized_ids_commit_independently(self):
        world = fixtures()
        with self.sandbox(world) as (env, path):
            cancel, returned = self.prepare(env, "cancel"), self.prepare(env, "return")
            observations = self.submit_pair(env, path, world, cancel, returned)
            first, second = observations["first_response"], observations["second_response"]
            for response in (first, second):
                self.assertTrue(response["ok"])
                self.assertFalse(response["replayed"])
            self.assert_effects(env, "different_authorized_requests",
                                [("cancel", cancel, "committed"), ("return", returned, "committed")],
                                [(cancel, first, True, False), (returned, second, True, False)], observations)

    def test_same_unconfirmed_id_is_rejected_by_both_connections(self):
        world = fixtures()
        with self.sandbox(world) as (env, path):
            args = self.prepare(env, "return", confirmed=False)
            observations = self.submit_pair(env, path, world, args, args)
            rejected = {"ok": False, "code": "confirmation_required"}
            self.assertEqual(observations["first_response"], rejected)
            self.assertEqual(observations["second_response"], rejected)
            self.assert_effects(env, "same_unconfirmed_request", [("return", args, "pending")],
                                [(args, rejected, False, False)] * 2, observations)

    def test_sqlite_busy_and_post_commit_timeout_require_authoritative_readback(self):
        world = fixtures(fault={"tool": "submit_action", "mode": "commit_then_timeout"})
        for kind in self.ORDERS:
            with self.subTest(kind=kind), self.sandbox(world) as (env, path):
                args = self.prepare(env, kind)
                observations = self.submit_pair(env, path, world, args, args, fail_fast=True)
                timed_out = {"ok": False, "code": "timeout"}
                self.assertEqual(observations["first_response"], timed_out)
                self.assertEqual(observations["second_response"], {"sqlite_error": "SQLITE_BUSY", "tool_receipt": None})
                readback, retry = observations["readback"], observations["retry"]
                self.assertEqual(retry, {"ok": True, "code": "action_submitted", **args,
                                         "result": readback["request"]["result"], "replayed": True})
                self.assert_effects(env, f"{kind}_busy_and_post_commit_timeout", [(kind, args, "committed")],
                                    [(args, timed_out, True, False), (args, retry, False, True)], observations)


if __name__ == "__main__":
    unittest.main()
