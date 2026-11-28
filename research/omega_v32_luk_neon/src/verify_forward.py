"""Check NumPy forward against recorded v3.1 revision gains (independent and crossed-context)."""
import json, sys, glob
import numpy as np
import ptload
from core_luk import BatchGraph, load_core_from_checkpoint
from nn_np import gain, predict
from world_luk import make, PHASE

def check(run, fam, root, arm):
    d = json.load(open(f"/home/claude/v31data/runs/{run}/{fam}__{root}.json"))
    ck = ptload.load(f"/home/claude/v31data/runs/{run}/{fam}__{root}.pt")["arms"][arm]
    core = load_core_from_checkpoint(ck, root)
    out = []
    for rec in d["arms"][arm]["revisions"]:
        r = core.bank[rec["key"]]
        bt = make(fam, root, "independent", r.birth, 36)
        old = make(fam, root, "witness", r.birth, 32)
        after = make(fam, root, "witness", 4 * PHASE + 13, 32)
        g = gain(predict(r.anchor, bt), BatchGraph(core.bank, bt).run(r.key)[0], bt)
        cc = []
        for base in (r.anchor, core.base):
            cc.append({lab: gain(predict(base, it), BatchGraph(core.bank, it).run(r.key)[0], it) for lab, it in (("old", old), ("changed", after))})
        out.append((rec["independent_anchor_gain"], g, rec["crossed_context_gain"][1]["changed"], cc[1]["changed"]))
    return out

if __name__ == "__main__":
    errs = []
    for f in sorted(glob.glob("/home/claude/v31data/runs/rslRank004/*.json")):
        if "completion" in f or "provenance" in f: continue
        d = json.load(open(f))
        res = check("rslRank004", d["family"], d["root"], "LateRank")
        for a, b, c, e in res:
            errs.append(max(abs(a - b), abs(c - e)))
        print(d["family"], d["root"], [(round(a, 6), round(b, 6)) for a, b, _, _ in res])
    print("n", len(errs), "max abs err", max(errs) if errs else None)
