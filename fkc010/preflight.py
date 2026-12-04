"""Unscored utility-study calibration."""
import argparse
from pathlib import Path

from fkc004.lineage import dump
from fkc006.observations import restore
from fkc007.abstraction import fragments, shallow_terms
from fkc009.experience import collect

from .source import CONTEXTS, WORLD, states


def preflight():
    config = {"arity": 5, "window": 640, "max_size": 7, "checkpoints": [], "batch": 16}
    seed = 101005010
    result = {}
    for i, snapshots, _ in states():
        result[str(i)] = {}
        for j, (stage, snapshot) in enumerate(snapshots.items()):
            offset = seed + 100 * i + 10 * j
            agent = restore(WORLD, snapshot, offset, config)
            prefix, _ = collect(agent, offset, config, "BASE", 400, 18000)
            ev = agent.evaluator(5)
            known = {ev.ev(t).tobytes() for t in shallow_terms(agent.bank, 5)}
            seen = {ev.ev(t).tobytes() for t in prefix}
            recurring = sum(n >= 2 for n in fragments(agent, prefix).values())
            eligibility = {}
            for k, mode in enumerate(CONTEXTS, 1):
                sample, _ = collect(agent, offset + k, config, mode, 240, 18000)
                eligibility[mode] = len({ev.ev(t).tobytes() for t in sample} - known - seen)
            result[str(i)][stage] = {"recurring": recurring, "eligible": eligibility}
    return {"pilot_seed": seed, "rows": result}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    dump(p.parse_args().out, preflight())
