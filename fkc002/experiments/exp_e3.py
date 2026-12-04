"""E3 knowledge -> discovery at a never-experienced arity m* (k=2: 6, k=3: 4).
warm = the agent restored from its own E1 final snapshot (same seed), cold = empty agent;
both explore level m* only for 40 s.  Agents: FKC2 and FKC1.  Measures separate
transfer (decision at m* before exploring), discovery cost (time to certify m*), and
rediscovery (new axioms at m* that the warm agent's prior axioms already imply; every new
axiom is checked, 1 s each)."""
import json
import os
import time

from fkc001.core.agent import Agent as Agent1
from fkc002.core.agent import Agent as Agent2
from fkc002.core.completion import prove
from fkc002.evaluator.assess import canonicity, eval_seed, rebuild
from fkc002.experiments.common import INSTANCES, make_prims
from fkc002.experiments.runner import RUNS

WORLDS = ["IMP", "NAND", "R3_11", "T3_010112022", "T3_012120201", "T3_021210102", "T3_000001022"]
BUDGET = 40.0


def mstar(world):
    return 6 if make_prims(world)[0] == 2 else 4


def jobs():
    out = []
    for w in WORLDS:
        i = INSTANCES.index(w)
        for s in range(3):
            for agent in ("FKC2", "FKC1"):
                for state in ("cold", "warm"):
                    out.append(dict(id=f"e3_{w}_{agent}_{state}_s{s}", world=w, agent=agent, state=state,
                                    seed=1104500 + 10 * WORLDS.index(w) + s, e1_seed_idx=s, inst=i,
                                    budget=BUDGET, cost=BUDGET))
    return out


def e1_snapshot(world, agent, s):
    with open(os.path.join(RUNS, "e1", f"e1_{world}_{agent}_s{s}.json"), encoding="utf-8") as f:
        return json.load(f)["snapshots"][-1]


def pc_at(snap, world, agent, m):
    k, prims, bank, nf, _ = rebuild(snap, world, agent)
    return canonicity(nf, bank, k, prims, m, 3000, 10, eval_seed(world, m))["PC"]


def run(job):
    w = job["world"]
    k, prims = make_prims(w)
    m = mstar(w)
    A = Agent2 if job["agent"] == "FKC2" else Agent1
    out = dict(mstar=m)
    if job["state"] == "warm":
        snap = e1_snapshot(w, job["agent"], job["e1_seed_idx"])
        t0 = time.process_time()
        ag = A.from_snapshot(k, prims, snap, seed=job["seed"])
        out["restore_cpu"] = round(time.process_time() - t0, 3)
        prior = [(ag.bank.from_nested(L["lhs"]), ag.bank.from_nested(L["rhs"])) for L in snap["laws"]
                 if L.get("active", True) and L.get("kind", "axiom") == "axiom"]
        probe_budget = max(0.0, job["budget"] - out["restore_cpu"])
    else:
        ag = A(k, prims, seed=job["seed"])
        out["restore_cpu"] = 0.0
        prior = []
        probe_budget = job["budget"]
    out["pc_before"] = pc_at(ag.snapshot(0.0), w, job["agent"], m)
    n0 = len(ag.th.laws)
    pr = ag.probe_level(m, probe_budget)
    after = ag.snapshot(1.0)
    out["probe"] = pr
    out["pc_after"] = pc_at(after, w, job["agent"], m)
    out["cert_t"] = pr["level"]["first_cert_t"]
    new = after["laws"][n0:]
    new = [L for L in new if L.get("active", True) and L["origin"] not in ("def",)
           and L.get("kind", "axiom") == "axiom"]
    out["n_new_axioms"] = len(new)
    out["n_new_certified"] = (sum(1 for L in new if L["cert"] or L["gap"].startswith("theory"))
                              if job["agent"] == "FKC2" else None)
    red = 0
    warm = job["state"] == "warm"
    if warm:
        for L in new:
            l, r = ag.bank.from_nested(L["lhs"]), ag.bank.from_nested(L["rhs"])
            red += int(prove(ag.bank, prior, l, r, budget_s=1.0) is True)
    out["new_checked"] = len(new) if warm else 0
    out["new_derivable_from_prior"] = red
    return out
