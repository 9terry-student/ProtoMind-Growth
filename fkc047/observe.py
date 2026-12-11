"""Ordered events from the frozen Core, captured without editing its source."""
from contextlib import contextmanager
from hashlib import sha256
import sys
from time import perf_counter_ns

from fkc046.run import blob
from protomind_core.core import ProtoMindCore, eq_key_str

MONITOR = 4


def digest(value):
    return sha256(blob(value)).hexdigest()


def serial(value):
    if isinstance(value, (set, frozenset)):
        return [serial(x) for x in sorted(value)]
    if isinstance(value, (list, tuple)):
        return [serial(x) for x in value]
    if isinstance(value, dict):
        return {k: serial(v) for k, v in value.items()}
    return value


def inputs(red, bal, kwargs, tools):
    return {"red": [[x["lhs"], x["rhs"]] for x in red],
            "bal": [[x["lhs"], x["rhs"]] for x in bal],
            "kwargs": serial(kwargs), "tools": tools}


@contextmanager
def ordered_capture(call):
    monitored = sys.monitoring
    code, = (c for c in ProtoMindCore.expand_equational_knowledge.__code__.co_consts
             if getattr(c, "co_name", None) == "_test_cand")
    events, timing = [], [0]

    def collect(current, offset, result):
        if not result:
            return
        start = perf_counter_ns()
        frame = sys._getframe(1)
        if current != code or frame.f_code != code:
            raise RuntimeError("Unexpected Core constructor frame")
        row = frame.f_locals
        lhs, rhs = row["ol"], row["or_"]
        record = row["raw_proved"][row["k"]]
        if record[:2] != (lhs, rhs) or row["st"].value != "PROVED":
            raise RuntimeError("Construction returned before semantic admission")
        events.append({"ordinal": len(events) + 1, "call": call, "round": row["rd"],
                       "key": eq_key_str(lhs, rhs), "lhs": lhs, "rhs": rhs,
                       "source": row["src"], "evidence": serial(row["extra"]), "status": row["st"].value})
        timing[0] += perf_counter_ns() - start

    monitored.use_tool_id(MONITOR, "FKC-047 construction provenance")
    try:
        monitored.register_callback(MONITOR, monitored.events.PY_RETURN, collect)
        monitored.set_local_events(MONITOR, code, monitored.events.PY_RETURN)
        yield events, timing
    finally:
        monitored.set_local_events(MONITOR, code, 0)
        monitored.register_callback(MONITOR, monitored.events.PY_RETURN, None)
        monitored.free_tool_id(MONITOR)
