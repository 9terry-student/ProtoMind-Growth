"""Deterministic check (D7-12): lazy enum walk == the original enum_trees -> filter -> stable novelty sort -> prefix."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from kcd import trees as T

rng = np.random.default_rng(0); bad = 0; n = 0
for d_o, md in ((4, 2), (4, 3), (3, 3)):
    full = T.enum_trees(d_o, md); sigs = [T.sig(e) for e in full]
    assert sigs == [T.sig(e) for e in T.enum_iter(d_o, md)], "enum_iter order differs"
    for trial in range(30):
        ex = set(rng.choice(sigs, size=int(rng.integers(0, 200)), replace=False))
        scr = set(rng.choice(sigs, size=int(rng.integers(0, min(len(sigs), 3000))), replace=False))
        for strat, budget in (("enum", 30), ("enum_resid", 30)):
            need = budget * 4 if strat.endswith("_resid") else budget
            old = [e for e in full if T.sig(e) not in ex]
            old.sort(key=lambda e: T.sig(e) in scr); old = old[:need]
            new = T.generate(strat, d_o, [], budget, rng, md, ex, None, screened=scr)
            new = [e for e, _ in new]; old = old[:len(new)]   # residual=None -> prefix of length budget
            n += 1; bad += [T.sig(e) for e in old] != [T.sig(e) for e in new]
print(f"lazy enum equivalence: {n - bad}/{n} identical")
sys.exit(1 if bad else 0)
