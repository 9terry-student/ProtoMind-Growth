"""Pilot of learner-record variation and operator-disjoint challenge supply."""
import argparse
from pathlib import Path
from time import process_time_ns

from fkc004.lineage import dump
from fkc006.observations import restore, slots

from .source import WORLD, ancestors, generate, history, inventory


CFG = {"window": 640, "arity": 4}


def preflight():
    result = []
    for i, parent, episode, _ in ancestors():
        start = process_time_ns()
        historical = history(episode, 3)
        a = restore(WORLD, parent, 130050 + i, CFG)
        org = inventory(a)
        learned = {x["orbit"] for x in org.values() if x["arity"] == 3}
        b = restore(WORLD, parent, 130100 + i, CFG)
        c = restore(WORLD, parent, 130200 + i, CFG)
        x = generate(b, 3, 16000, 9, learned, essential=True)
        y = generate(c, 3, 16000, 9, learned | {z["orbit"] for z in x[:len(x)//2]}, essential=True)
        wide = generate(a, 3, 16000, 9, learned)
        mixed = [shape for shape, v in historical.items() if {0, 1} <= set(v.values())]
        repeated = [shape for shape in mixed if sum(historical[shape].values()) >= 2]
        result.append({"seed_id": i, "ternary_families": len(historical),
                       "mixed": len(mixed), "mixed_with_two_positives": len(repeated),
                       "mixed_two_ternary_roles": sum(slots(s) == [3, 3] for s in repeated),
                       "inherited_orbits": len(learned), "fresh_essential": len(x),
                       "fresh_essential_after_half_reserved": len(y),
                       "unrestricted_orbits": len(wide), "cpu_ns": process_time_ns()-start})
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    dump(p.parse_args().out, preflight())
