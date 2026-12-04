"""Measure prospective developmental opportunities without selecting a new tool."""
import argparse
from collections import Counter
from pathlib import Path
from time import process_time_ns

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc005.construction_readout import learned_ops, symbols
from fkc005.headroom import primitive_ops, reach
from fkc006.observations import restore
from fkc007.abstraction import fragments, native_candidate, shallow_terms
from fkc007.experiment import WORLD
from fkc007.search import Search

from .trajectory import warm_starts


SEED = 81318410
CONFIG = {"arity": 5, "window": 640, "max_size": 7, "checkpoints": [12000, 32000], "batch": 16}
DRAWS = 40000


def preflight():
    k, prims = make_prims(WORLD)
    ops = primitive_ops(prims)
    held, layers, _ = reach(k, 6, ops, 4)
    rows = {}
    for i, warm, _ in warm_starts():
        agent = restore(WORLD, warm, SEED + i, CONFIG)
        parent_ops = ops + learned_ops(warm, len(ops))
        parent, _, _ = reach(k, 6, parent_ops, 2)
        search = Search(agent, None, "ADAPTIVE", SEED + i, CONFIG)
        palettes = search.palettes()
        t = process_time_ns()
        for _ in range(DRAWS):
            search.tick(palettes)
        search_cost = process_time_ns() - t
        corpus = list(search.recent)
        early, late = corpus[:400], corpus[400:]
        recurring = fragments(agent, early)
        b = agent.bank
        valid = [p for p, n in recurring.items() if n >= 2]
        valid.sort(key=lambda p: (-recurring[p], b.key[p]))
        newest = warm["concepts"][-1]["sym"]
        uses_newest = lambda p: newest in symbols(b.to_nested(p))
        evaluator = agent.evaluator(5)
        early_f = {evaluator.ev(x).tobytes() for x in early}
        late_f = {evaluator.ev(x).tobytes() for x in late}
        available = {evaluator.ev(x).tobytes() for x in shallow_terms(b, 5)}
        t = process_time_ns()
        status = Counter()
        # Empty targets give candidate execution costs without observing candidate scores.
        for p in valid[:24]:
            trial = native_candidate(agent, p, 5, set())
            status[trial.get("rejection", "nonredundant")] += 1
        rows[str(i)] = {"parent_caps": len(parent), "reference_headroom": len(held.keys() - parent.keys()),
                        "proposals": search.counts(), "search_cpu_ns": search_cost,
                        "eligible_internal_classes": len(late_f - early_f - available),
                        "top24_candidates": dict(status), "top24_with_recent_tool": sum(map(uses_newest, valid[:24])),
                        "shortlist_exercise_cpu_ns": process_time_ns() - t}
    return {"seed": SEED, "config": CONFIG, "draws": DRAWS, "heldout_reference_layers": layers, "rows": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    dump(p.parse_args().out, preflight())
