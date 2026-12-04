"""Native diagnostic of generator rank at a fixed coordinate width."""
import argparse
import json
from pathlib import Path

import numpy as np

from fkc001.core.instances import make_prims
from fkc004.lineage import dump

from .invariants import assess, from_primitives
from .learner import measure, result_rows
from .source import WORLD


def diagnostic(run_dir):
    times = {}
    raw = measure(times, "load_native", lambda: json.loads((run_dir/"learner.json").read_bytes()))
    k, prims = make_prims(WORLD)
    primitives = [(n, np.ravel(p).tolist()) for _, n, p in prims]
    old = {tuple(map(tuple, r["relation"])) for r in raw["e2"]["rules"]}
    catalogue = measure(times, "derive_rank_four", lambda: from_primitives(k, (2, 3), primitives, 4))
    seen = {row["relation"] for row in catalogue}
    if not old <= seen:
        raise ValueError("Repeated generators failed to retain the old relation family")
    added = [r for r in catalogue if r["relation"] not in old]
    tests = {scope: [row["table"] for row in rows] for scope, rows in raw["e2"]["orbits"].items()}
    by_rule = measure(times, "additional_screen",
                      lambda: {scope: assess(k, added, tables, 4) for scope, tables in tests.items()})
    result = measure(times, "certificate_assembly", lambda: result_rows(added, tests, by_rule, {}))
    dump(run_dir/"rank.json", {"diagnostic": result, "timings": times})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    diagnostic(parser.parse_args().run_dir)
