"""Live execution, factoring and reversible retrieval on blind endogenous work."""
from collections import Counter
from time import process_time_ns

from fkc001.core.world import Evaluator
from fkc007.readout import calls, symbols, tuple_key
from fkc010.refactor import refactoring

from .learner import executable_store


def execute(agent, active, work, inherited_count, cfg):
    start = process_time_ns()
    bank, world = executable_store(agent, sorted(active))
    transform = [refactoring(c["body"], c["sym"], c["arity"] == 0)
                 for c in agent.concepts[inherited_count:] if c["sym"] in active]
    mapped = {}
    loaned = Counter()
    for region, tasks in work.items():
        entries = []
        for raw in tasks:
            source = tuple_key(raw)
            term = source
            for rewrite in transform:
                term = rewrite(term)
            for sym in sorted(symbols(term) - set(world.ops)):
                n, table = agent.world.ops[sym]
                bank.add_sym(sym, n, str(sym))
                world.add_op(sym, n, table)
                loaned[sym] += 1
            entries.append((term, calls(source) - calls(term), bank.from_nested(term)))
        mapped[region] = entries
    setup = process_time_ns() - start
    ev = Evaluator(world, bank, cfg["arity"])
    outcome = {}
    for region, entries in mapped.items():
        started = process_time_ns()
        check = []
        for _ in range(cfg["work_repetitions"]):
            check = []
            for _, _, idx in entries:
                ev.cache.clear()
                check.append(ev.ev(idx).tobytes().hex())
        outcome[region] = {"refactored": [t for t, _, _ in entries], "function": check,
                           "calls_saved": sum(n for _, n, _ in entries),
                           "shortened": sum(n > 0 for _, n, _ in entries),
                           "execution_cpu_ns": process_time_ns()-started}
    return {"regions": outcome, "setup_cpu_ns": setup, "loaned_symbols": dict(loaned),
            "cells_loaned": sum(agent.k ** agent.world.ops[s][0] for s in loaned)}
