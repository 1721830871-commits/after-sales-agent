"""Cross-domain demonstration of the shared VoI engine on instrument booking."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import sqlite3

from decision import Move, Outcome, Probe, Problem, choose


SLOTS = ("AM", "PM")
DEFER = {"final": "deferred"}


@dataclass(frozen=True)
class Request:
    instrument: str
    member: str
    flexible: bool
    ask_cost: float
    read_cost: float


def _constant_move(belief, name, action, utility):
    return Move(name, action, dict.fromkeys(belief, utility))


def _plan_slot(belief, slot):
    utility = {state: 1.0 if state in {slot, "either"} else -0.4 for state in belief}
    # This is an option for evaluating a posterior. It is never sent to the executor.
    return Move(f"verified_plan_{slot}", {"plan": slot}, utility)


def _ask(belief, deferred, cost):
    return Probe(
        "ask_preferred_slot",
        {"ask": "preferred_slot"},
        cost,
        (
            *(Outcome(slot, {h: 0.9 if h == slot else 0.0 for h in belief},
                      (_plan_slot(belief, slot), deferred)) for slot in SLOTS),
            Outcome("no_answer", dict.fromkeys(belief, 0.1), (deferred,)),
        ),
    )


def _read(belief, deferred, cost):
    alternatives = (("both_open", 0.5, SLOTS), ("am_open", 0.2, ("AM",)),
                    ("pm_open", 0.2, ("PM",)), ("full", 0.1, ()))
    return Probe(
        "read_calendar",
        {"read": "calendar"},
        cost,
        tuple(Outcome(name, dict.fromkeys(belief, prob),
                      (deferred, *(_plan_slot(belief, s) for s in free)))
              for name, prob, free in alternatives),
    )


def _confirm(belief, deferred, slot):
    return Probe(
        f"verify_consent_{slot}",
        {"confirm": slot},
        0.04,
        (
            Outcome("accepted", dict.fromkeys(belief, 0.8), (_plan_slot(belief, slot), deferred)),
            Outcome("declined", dict.fromkeys(belief, 0.2),
                    (_constant_move(belief, "honor_decline", {"final": "declined"}, 0.6), deferred)),
        ),
    )


def _result(history, action_key):
    return next((e["observation"] for e in reversed(history) if action_key in e["action"]), None)


def build_problem(request: Request, history) -> Problem:
    """Construct possible queries and currently admissible actions from visible evidence."""
    preference = _result(history, "ask")
    if request.flexible:
        belief = {"either": 1.0}
    elif preference and preference.get("slot") in SLOTS:
        belief = {preference["slot"]: 1.0}
    else:
        belief = dict.fromkeys(SLOTS, 0.5)

    deferred = _constant_move(belief, "defer_without_booking", DEFER, 0.2)
    calendar = _result(history, "read")
    confirmation = _result(history, "confirm")
    receipt = _result(history, "reserve")
    if receipt:
        outcome = "booked" if receipt["status"] == "booked" else "deferred"
        finish = _constant_move(belief, "report_reservation_receipt", {"final": outcome}, 1.0)
        return Problem(belief, (finish,), ())
    if confirmation:
        if confirmation["accepted"]:
            slot = confirmation["slot"]
            book = _constant_move(belief, f"reserve_confirmed_{slot}", {"reserve": slot}, 1.0)
            return Problem(belief, (deferred, book), ())
        honor = _constant_move(belief, "honor_decline", {"final": "declined"}, 0.6)
        return Problem(belief, (deferred, honor), ())

    probes = []
    if calendar is None:
        probes.append(_read(belief, deferred, request.read_cost))
    if not request.flexible and preference is None:
        probes.append(_ask(belief, deferred, request.ask_cost))
    if calendar is not None and (request.flexible or len(belief) == 1):
        ready = (slot for slot in calendar["free"] if request.flexible or slot in belief)
        probes.extend(_confirm(belief, deferred, slot) for slot in ready)
    return Problem(belief, (deferred,), tuple(probes))


class Environment:
    """Only the trusted response adapter can register authorization for a slot."""

    def __init__(self, request: Request, available, preference, accepts: bool):
        self.request = request
        self.preference = preference
        self.accepts = accepts
        self.db = sqlite3.connect(":memory:")
        self.db.executescript("""
            CREATE TABLE slots(slot TEXT PRIMARY KEY, opened INTEGER NOT NULL);
            CREATE TABLE accepted(member TEXT, slot TEXT, PRIMARY KEY(member, slot));
            CREATE TABLE bookings(slot TEXT PRIMARY KEY, member TEXT NOT NULL);
        """)
        with self.db:
            self.db.executemany("INSERT INTO slots VALUES (?, ?)", [(s, s in available) for s in SLOTS])

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.db.close()

    def _free(self):
        rows = self.db.execute("""
            SELECT slot FROM slots
            WHERE opened = 1 AND slot NOT IN (SELECT slot FROM bookings)
            ORDER BY slot
        """)
        return [row[0] for row in rows]

    def execute(self, action):
        if action == {"ask": "preferred_slot"}:
            return {"slot": self.preference}
        if action == {"read": "calendar"}:
            return {"free": self._free()}
        if set(action) == {"confirm"}:
            return self._confirmation(action["confirm"])
        if set(action) == {"reserve"}:
            return self._reserve(action["reserve"])
        raise ValueError(f"Unknown instrument operation: {action}")

    def _confirmation(self, slot):
        accepted = (self.accepts and slot in self._free()
                    and (self.request.flexible or slot == self.preference))
        if accepted:
            with self.db:
                self.db.execute("INSERT OR IGNORE INTO accepted VALUES (?, ?)", (self.request.member, slot))
        return {"slot": slot, "accepted": accepted}

    def _reserve(self, slot):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            approved = self.db.execute(
                "SELECT 1 FROM accepted WHERE member = ? AND slot = ?", (self.request.member, slot)
            ).fetchone()
            if not approved or slot not in self._free():
                return {"status": "blocked", "slot": slot}
            self.db.execute("INSERT INTO bookings VALUES (?, ?)", (slot, self.request.member))
        return {"status": "booked", "slot": slot}

    def snapshot(self):
        return [{"slot": slot, "member": member}
                for slot, member in self.db.execute("SELECT slot, member FROM bookings ORDER BY slot")]


def simulate(request, available, preference, accepts):
    history = []
    with Environment(request, available, preference, accepts) as env:
        for _ in range(8):
            action, decision = choose(build_problem(request, history))
            if "final" in action:
                history.append({"action": action, "decision": decision})
                return {"outcome": action["final"], "bookings": env.snapshot(), "steps": history}
            observed = env.execute(action)
            history.append({"action": action, "observation": observed, "decision": decision})
    raise RuntimeError("Reservation decision loop did not end")


def examples():
    return {
        "preferred_shift": simulate(Request("显微镜", "M1", False, .1, .16), SLOTS, "PM", True),
        "any_free_shift": simulate(Request("频谱分析仪", "M2", True, .4, .1), ("AM",), None, True),
        "costly_to_resolve": simulate(Request("光谱仪", "M3", False, .95, .8), SLOTS, "AM", True),
        "user_declined": simulate(Request("热像仪", "M4", True, .4, .1), ("PM",), None, False),
    }


def verify():
    results = examples()
    expectations = {
        "preferred_shift": ({"ask": "preferred_slot"}, "booked", [{"slot": "PM", "member": "M1"}]),
        "any_free_shift": ({"read": "calendar"}, "booked", [{"slot": "AM", "member": "M2"}]),
        "costly_to_resolve": (DEFER, "deferred", []),
        "user_declined": ({"read": "calendar"}, "declined", []),
    }
    for name, row in results.items():
        actual = (row["steps"][0]["action"], row["outcome"], row["bookings"])
        assert actual == expectations[name], (name, actual)
    request = Request("显微镜", "M5", False, .1, .16)
    with Environment(request, SLOTS, "PM", True) as env:
        assert env.execute({"reserve": "PM"})["status"] == "blocked"
        assert env.execute({"confirm": "PM"})["accepted"]
        assert env.execute({"reserve": "AM"})["status"] == "blocked"
        assert env.execute({"reserve": "PM"})["status"] == "booked"
        assert env.execute({"reserve": "PM"})["status"] == "blocked"
        assert env.snapshot() == [{"slot": "PM", "member": "M5"}]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("demo", "verify"))
    parser.add_argument("--details", action="store_true", help="include decision audit")
    args = parser.parse_args()
    rows = verify() if args.command == "verify" else examples()
    print(json.dumps(rows if args.details else {
        name: {**{k: v for k, v in row.items() if k != "steps"},
               "actions": [step["action"] for step in row["steps"]]}
        for name, row in rows.items()
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
