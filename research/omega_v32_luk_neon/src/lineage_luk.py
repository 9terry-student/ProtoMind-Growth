"""Phase A2/A3: counterfactual re-acquisition of natural depth>=1 Revisions with parent-route arms
and three intervention times (T_pre, T_birth, T_deploy).  Researcher-only; natural lives untouched."""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import ptload
from core_luk import BatchGraph, load_core_from_checkpoint
from nn_np import Adam, Child, F32, gain, predict, seed, train
from world_luk import EPISODES, make

V31 = "/home/claude/v31data/runs"
HORIZON = 12


def bus_for(core, rev, arm, item, tag):
    """Parent route for Revision rev's acquisition under arm."""
    p = rev.parent
    if arm == "Blocked":
        return None
    g = BatchGraph(core.bank, item)
    if arm == "Real":
        return g.bus(p)
    if arm == "Random":
        r = Child(core.bank[p].model.kind, seed("luk-lineage-random", core.root, p))
        return r.forward(item)[1]
    if arm == "Shuffled":
        st = g.bus(p)
        return st[np.random.default_rng(seed("luk-lineage-shuffle", core.root, rev.key, tag)).permutation(st.shape[0])]
    if arm == "ParentNoAncestor":
        pp = core.bank[p].parent
        g2 = BatchGraph(core.bank, item, blocked_edge=(p, pp))
        return g2.bus(p)
    if arm == "Grandparent":
        return g.bus(core.bank[p].parent)
    raise ValueError(arm)


def acquire(core, rev, fam, root, trial_arm, live_arm):
    i = rev.birth
    anchor = rev.anchor
    m = Child("state", seed("rsl-candidate", root, i))
    opt = Adam(m, 0.009)
    tr, prev = make(fam, root, "train", i, 8), make(fam, root, "train", i - 1, 8)
    sel = make(fam, root, "selection", i, 8)
    tb, pb = bus_for(core, rev, trial_arm, tr, ("tr", i)), bus_for(core, rev, trial_arm, prev, ("pr", i))
    train(m, opt, tr, predict(anchor, tr), tb, 4)
    train(m, opt, prev, predict(anchor, prev), pb, 4)
    train(m, opt, tr, predict(anchor, tr), tb, 4)
    late = gain(predict(anchor, sel), predict(m, sel, bus_for(core, rev, trial_arm, sel, ("sel", i))), sel)
    indep = make(fam, root, "independent", i, 36)
    out = {"late_trial_gain": late, "val": [], "indep": [], "streak_age": None}
    streak = 0
    snaps = {}
    for age in range(1, HORIZON + 1):
        b = i + age
        trb = make(fam, root, "train", b, 8)
        train(m, opt, trb, predict(anchor, trb), bus_for(core, rev, live_arm, trb, ("tr", b)), 9)
        val = make(fam, root, "validation", b, EPISODES["certification"])
        g = gain(predict(anchor, val), predict(m, val, bus_for(core, rev, live_arm, val, ("val", b))), val)
        streak = streak + 1 if g >= 0.012 else 0
        if streak >= 3 and out["streak_age"] is None:
            out["streak_age"] = age
        out["val"].append(g)
        out["indep"].append(gain(predict(anchor, indep), predict(m, indep, bus_for(core, rev, live_arm, indep, ("ind", age))), indep))
        snaps[age] = m.copy()
    return out, snaps


def audit(job):
    fam, root, key = job
    pt = ptload.load(f"{V31}/rslRank004/{fam}__{root}.pt")
    core = load_core_from_checkpoint(pt["arms"]["LateRank"], root)
    rev = core.bank[key]
    cert_age = rev.certified - rev.birth
    arms = ["Real", "Blocked", "Random", "Shuffled"] + (["ParentNoAncestor", "Grandparent"] if core.bank[rev.parent].depth >= 1 else [])
    res = {"family": fam, "root": root, "key": key, "depth": rev.depth, "birth": rev.birth, "certified": rev.certified,
           "parent": rev.parent, "parent_depth": core.bank[rev.parent].depth, "T_pre": {}, "T_birth": {}, "T_deploy": {}}
    real, snaps = acquire(core, rev, fam, root, "Real", "Real")
    res["T_pre"]["Real"] = real
    # replay check: natural frozen weights vs re-acquired weights at natural certification age
    nat = rev.model
    res["replay_rel_err"] = max(float(np.abs(snaps[cert_age].p[k] - nat.p[k]).max() / (np.abs(nat.p[k]).max() + 1e-12)) for k in nat.p)
    for arm in arms[1:]:
        res["T_pre"][arm], _ = acquire(core, rev, fam, root, arm, arm)
        res["T_birth"][arm], _ = acquire(core, rev, fam, root, "Real", arm)
    indep = make(fam, root, "independent", rev.birth, 36)
    for arm in arms:
        res["T_deploy"][arm] = gain(predict(rev.anchor, indep), predict(nat, indep, bus_for(core, rev, arm, indep, ("dep",))), indep)
    return res


def population():
    import glob
    pop = []
    for f in sorted(glob.glob(f"{V31}/rslRank004/*__*.json")):
        d = json.load(open(f))
        for r in d["arms"]["LateRank"]["revisions"]:
            if r["depth"] >= 1:
                pop.append((d["family"], d["root"], r["key"]))
    return pop


if __name__ == "__main__":
    pop = population()
    with ProcessPoolExecutor(2) as ex:
        out = list(ex.map(audit, pop))
    json.dump(out, open(sys.argv[1], "w"), indent=1)
