"""Phase G (LUK-INQUIRY-G001): disagreement-driven experience selection between two of the Core's own
explanations, with a follow-up regional question and a constructed null.

Unit: a certified v3.1 Revision K born before the 'changed' phase (block < 88).
Explanations (both internal, no human concepts): E0 = K's birth anchor; E1 = anchor + d_K.
World: K's family/root in the 'changed' context (new registered streams).  The Core chooses the
first-action component a0 at the first query step from A = {-0.62,-0.31,0,0.31,0.62}; the history
prefix is identical across the five choices (verified), so only the chosen action differs.
Policies: Inquiry (argmax_a ||E1(a) - E0(a)||^2 given the episode prefix), Random (uniform), Fixed (a0 = 0.62).
Evidence: LLR = sum_t (e0^2 - e1^2) / (2 * 0.2), stop at |LLR| >= log 20 or 64 episodes.
Truth (researcher only): 512 held-out episodes with uniform actions: dMSE = MSE(E0) - MSE(E1), also by
region a0<0 and a0>0.  Follow-up question (after a global decision): same rule restricted to each
region (Inquiry picks the max-disagreement action within the region), up to 32 episodes per region.
Null: truth replaced by E0 prediction + N(0, 0.45^2) noise; explanations E0+d_K vs E0-d_K are equally
wrong in expectation, so any decisive answer is a false discovery.
"""
from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import ptload
from core_luk import BatchGraph, load_core_from_checkpoint
from nn_np import F32, predict, seed
from world_luk import READ, make

V31 = "/home/claude/v31data/runs"
ACTIONS = (-0.62, -0.31, 0.0, 0.31, 0.62)
THR = math.log(20)
SIG2 = 0.2


def variants(fam, root, sid, n):
    vs = [make(fam, root, "intervention", 0, n, intervention=a, phase="changed", sid=sid) for a in ACTIONS]
    t = READ[0]
    for v in vs[1:]:
        if not np.array_equal(v[0][:, :t + 1], vs[0][0][:, :t + 1]):
            raise RuntimeError("prefix mismatch")
    return vs


def preds(core, key, anchor, vs):
    """E0 and E1 predictions of obs[READ0+1] for every episode and action variant: (A, N, 4)."""
    e0, e1, y = [], [], []
    t = READ[0]
    for v in vs:
        a = predict(anchor, v)[:, t]
        d = BatchGraph(core.bank, v).run(key)[0][:, t]
        e0.append(a)
        e1.append(a + d)
        y.append(v[0][:, t + 1])
    return np.stack(e0), np.stack(e1), np.stack(y)


def run_policy(E0, E1, Y, policy, rng, allowed=None, cap=64):
    A, N, _ = E0.shape
    allowed = list(range(A)) if allowed is None else allowed
    llr, n = 0.0, 0
    for ep in range(min(N, cap)):
        if policy == "Inquiry":
            dis = ((E1[allowed, ep] - E0[allowed, ep]) ** 2).sum(-1)
            a = allowed[int(np.argmax(dis))]
        elif policy == "Random":
            a = allowed[int(rng.integers(len(allowed)))]
        else:
            a = allowed[-1]
        e0 = float(((E0[a, ep] - Y[a, ep]) ** 2).sum())
        e1 = float(((E1[a, ep] - Y[a, ep]) ** 2).sum())
        llr += (e0 - e1) / (2 * SIG2)
        n += 1
        if abs(llr) >= THR:
            return {"decision": int(np.sign(llr)), "episodes": n, "llr": llr}
    return {"decision": 0, "episodes": n, "llr": llr}


def unit(job):
    run, fam, root, arm, key = job
    pt = ptload.load(f"{V31}/{run}/{fam}__{root}.pt")
    core = load_core_from_checkpoint(pt["arms"][arm], root)
    rev = core.bank[key]
    vs = variants(fam, root, 41001, 96)
    hold = variants(fam, root, 41002, 512)
    E0, E1, Y = preds(core, key, rev.anchor, vs)
    H0, H1, HY = preds(core, key, rev.anchor, hold)
    # truth: uniform over actions
    m0 = ((H0 - HY) ** 2).sum(-1)
    m1 = ((H1 - HY) ** 2).sum(-1)
    neg, pos = [0, 1], [3, 4]
    truth = {"global": float((m0 - m1).mean()), "neg": float((m0[neg] - m1[neg]).mean()), "pos": float((m0[pos] - m1[pos]).mean())}
    # null world: outcomes = E0 + noise; explanations E0 +/- d
    rngn = np.random.default_rng(seed("luk-inquiry-null", root, key))
    D = E1 - E0
    YN = E0 + rngn.normal(0, 0.45, E0.shape).astype(F32)
    out = {"run": run, "family": fam, "root": root, "key": key[:16], "depth": rev.depth, "birth": rev.birth, "truth": truth,
           "mean_disagreement": float((D ** 2).sum(-1).mean())}
    for pol in ("Inquiry", "Random", "Fixed"):
        rng = np.random.default_rng(seed("luk-inquiry", root, key, pol))
        g = run_policy(E0, E1, Y, pol, rng)
        follow = {}
        if g["decision"] != 0:
            for reg, idx in (("neg", neg), ("pos", pos)):
                follow[reg] = run_policy(E0[:, 64:], E1[:, 64:], Y[:, 64:], pol, rng, allowed=idx, cap=32)
        nl = run_policy(E0 - D, E0 + D, YN, pol, np.random.default_rng(seed("luk-inquiry-nullpol", root, key, pol)))
        out[pol] = {"global": g, "follow": follow, "null": nl}
    return out


def population():
    import glob
    pop = []
    for run, arm in (("rslRank004", "LateRank"), ("rslRep001", "RSL"), ("rslExplore001", "RSL")):
        for f in sorted(glob.glob(f"{V31}/{run}/*__*.json")):
            d = json.load(open(f))
            for r in d["arms"][arm]["revisions"]:
                if r["birth"] < 88:
                    pop.append((run, d["family"], d["root"], arm, r["key"]))
    return pop


if __name__ == "__main__":
    pop = population()
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(unit, pop))
    json.dump(res, open(sys.argv[1], "w"), indent=1)
