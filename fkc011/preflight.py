"""Unscored calibration of native organization and live experience supply."""
import argparse
from pathlib import Path
from time import process_time_ns

from fkc004.lineage import dump
from fkc006.observations import restore
from fkc007.abstraction import fragments
from fkc009.experience import collect
from fkc010.source import WORLD, states

from .learner import Active, native_catalog


CFG = {"arity": 5, "window": 640, "max_size": 7, "batch": 16, "checkpoints": []}
PILOT_SEED = 111010900


def pilot():
    result = []
    for i, parent, _ in states():
        for hide in (False, True):
            a = restore(WORLD, parent["LATE"], 0, CFG)
            begin = process_time_ns()
            active, short, decisions = native_catalog(a, 5, hide)
            organization = process_time_ns() - begin
            view = Active(a, active)
            seed = PILOT_SEED + 10*i
            start = process_time_ns()
            first, _ = collect(view, seed, CFG, "BASE", 400, 18000)
            second, _ = collect(view, seed + 1, CFG, "COMPOSE", 240, 18000)
            generation = process_time_ns() - start
            ev = a.evaluator(5)
            early = {ev.ev(t).tobytes() for t in first}
            late = {ev.ev(t).tobytes() for t in second}
            result.append({"seed_id": i, "organized": hide, "active": sorted(active),
                           "decisions": decisions, "organization_cpu_ns": organization,
                           "generation_cpu_ns": generation, "short": len(short),
                           "all_work": len(late - short), "novel": len(late - short - early),
                           "recurring": sum(n >= 2 for n in fragments(a, first).values())})
    return {"seed": PILOT_SEED, "rows": result}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    x = p.parse_args()
    dump(x.out, pilot())
