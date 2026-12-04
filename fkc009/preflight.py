"""Unscored calibration of opportunity, resource exposure and candidate supply."""
import argparse
from pathlib import Path
from time import process_time_ns

from fkc004.lineage import dump
from fkc006.observations import restore
from fkc007.abstraction import fragments, shallow_terms
from fkc007.experiment import WORLD

from .experience import collect
from .trial import parents


CFG = {"arity": 5, "window": 640, "max_size": 7, "batch": 16, "checkpoints": []}
PILOT_SEED = 91500900
MODES = ("BASE", "COMPOSE", "GUIDED")


def calibrate():
    data = {}
    for i, parent, _ in parents():
        data[str(i)] = {}
        for mode in MODES:
            seed = PILOT_SEED + 10*i
            start = process_time_ns()
            a = restore(WORLD, parent, seed, CFG)
            first, info = collect(a, seed, CFG, mode, 400, 32000)
            second, test = collect(a, seed + 1, CFG, mode, 240, 20000)
            generation_cpu = process_time_ns() - start
            ev = a.evaluator(CFG["arity"])
            p = {ev.ev(t).tobytes() for t in first}
            v = {ev.ev(t).tobytes() for t in second}
            have = {ev.ev(t).tobytes() for t in shallow_terms(a.bank, CFG["arity"])}
            ranked = fragments(a, first)
            data[str(i)][mode] = {"prefix": info, "suffix": test, "generation_cpu_ns": generation_cpu,
                                  "prefix_observed": len(p), "suffix_observed": len(v),
                                  "eligibility": len(v - p - have),
                                  "recurring_tool_fragments": sum(n >= 2 for n in ranked.values())}
    return {"calibration_seed": PILOT_SEED, "data": data}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    x = p.parse_args()
    dump(x.out, calibrate())
