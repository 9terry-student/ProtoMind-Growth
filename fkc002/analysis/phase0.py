"""[EXPLORATORY] Phase 0: mechanism diagnostics on stored FKC-001 knowledge.

Research-team analysis, run before FKC-002 was designed; it never feeds any agent.
Literature bases are EVALUATOR_ONLY knowledge and are kept in their own diagnostic (A).

A  literature bases: does ordered completion terminate, and do the resulting normal
   forms decide every sampled identity at m = 3..6?
B  the FKC-001 agent's own final axioms (E1, seed 0): completed by ordered completion,
   do they decide identities at experienced and never-experienced arities?  Completion
   COMPLETE + PC < 1 at arity m certifies that the THEORY is incomplete at m (the failing
   pairs are not consequences); FKC-001 PC < PC here isolates INFERENCE incompleteness.
C  memorisation regime: are the agent's later axioms already consequences of a small
   early core of its own axioms (rediscovery waste)?
Run: python -m fkc002.analysis.phase0 [A|B|C] --workers N
"""
import argparse
import json
import os
import time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

from fkc001.core.bank import Bank
from fkc001.core.instances import make_prims
from fkc001.core.world import Evaluator, World
from fkc001.evaluator import gt
from fkc002.core.completion import Completion, prove

RUNS1 = os.environ.get("FKC1_RUNS", r"C:\Users\Home1\PROTOMIND_FKC_001\repo\runs_fkc001")
OUT = os.environ.get("PHASE0_OUT") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runs_fkc002", "phase0")
SEED = 1104990          # registered exploratory seed range of FKC-002 (1104001-1104999)

LIT = {
    "AND": gt.KNOWN_BASES["AND"],
    "XOR": gt.KNOWN_BASES["XOR"],
    "IMP": gt.KNOWN_BASES["IMP"],
    "T3_000011012": gt.KNOWN_BASES["AND"],                       # MIN3: semilattice
    "T3_012120201": [("f(x,y)", "f(y,x)"), ("f(f(x,y),z)", "f(x,f(y,z))"),
                     ("f(x,f(x,f(x,y)))", "y")],                # Z3 in + only
    "T3_021210102": [("f(x,x)", "x"), ("f(x,y)", "f(y,x)"), ("f(x,f(x,y))", "y"),
                     ("f(f(x,u),f(z,y))", "f(f(x,y),f(z,u))")],  # SQUAG: medial squag basis
    "SQUAG_DIST": [("f(x,x)", "x"), ("f(x,y)", "f(y,x)"), ("f(x,f(x,y))", "y"),
                   ("f(f(x,y),f(x,z))", "f(x,f(y,z))")],         # distributive, no medial
    "NAND": None, "NOR": None, "IMPF": None,                        # Huntington via macros
}
GRID = {2: [3, 4, 5, 6], 3: [2, 3, 4, 5]}


def world_setup(world, concepts=()):
    name = "T3_021210102" if world == "SQUAG_DIST" else world
    k, prims = make_prims(name)
    bank = Bank()
    w = World(k, prims)
    for sym, nm, arity in w.prims:
        bank.add_sym(sym, arity, nm)
    for c in concepts:
        bank.add_sym(c["sym"], c["arity"], c["name"])
    return name, k, prims, bank, w


def decide(cmp, bank, world_name, k, prims, m, n_terms=2000, seed=SEED):
    pw = World(k, prims)
    ev = Evaluator(pw, bank, m)
    rng = np.random.default_rng(seed + m)
    prim_syms = [s for s, _, _ in pw.prims]
    groups = defaultdict(list)
    seen = set()
    for _ in range(n_terms):
        t = gt.random_prim_term(bank, prim_syms, rng, int(rng.integers(1, 11)), m)
        if t in seen:
            continue
        seen.add(t)
        groups[ev.ev(t).tobytes()].append(cmp.th.nf(t))
    pairs = same = 0
    false_eq = defaultdict(set)
    for tb, v in groups.items():
        n = len(v)
        pairs += n * (n - 1) // 2
        cnt = defaultdict(int)
        for x in v:
            cnt[x] += 1
            false_eq[x].add(tb)
        same += sum(c * (c - 1) // 2 for c in cnt.values())
    unsound = sum(1 for s in false_eq.values() if len(s) > 1)
    return dict(m=m, PC=(same / pairs) if pairs else None, pairs=pairs, unsound_nfs=unsound)


def diag_a(world):
    name, k, prims, bank, w = world_setup(world)
    symmap = {nm: sym for sym, nm, _ in w.prims}
    ax = LIT[world] if LIT[world] is not None else gt._bool_macros(world)
    c = Completion(bank)
    for i, (l, r) in enumerate(ax):
        c.add_axiom(gt.parse(l, bank, symmap), gt.parse(r, bank, symmap), i)
    t0 = time.process_time()
    st = c.run(budget_s=60)
    out = dict(diag="A", world=world, status=st, cpu=round(time.process_time() - t0, 2),
               active=len(c.active()), deferred=len(c.deferred), stats=dict(c.stats))
    out["decide"] = [decide(c, bank, name, k, prims, m) for m in GRID[k]]
    if st == "COMPLETE" and len(c.active()) <= 40:
        out["system"] = [("R " if e.rule else "E ") + bank.show(e.l) + " = " + bank.show(e.r)
                         for e in c.active()]
    return out


def load_final(world, seed_idx=0):
    with open(os.path.join(RUNS1, "e1", f"e1_{world}_s{seed_idx}.json"), encoding="utf-8") as f:
        d = json.load(f)
    return d["snapshots"][-1], d["job"]


def agent_axioms(bank, snap):
    out = []
    for L in snap["laws"]:
        if L["active"] and L.get("kind", "axiom") == "axiom":
            out.append((bank.from_nested(L["lhs"]), bank.from_nested(L["rhs"]), L["origin"], L["t"]))
    return out


def diag_b(world):
    snap, job = load_final(world)
    name, k, prims, bank, w = world_setup(world, snap["concepts"])
    ax = agent_axioms(bank, snap)
    c = Completion(bank)
    for i, (l, r, o, t) in enumerate(ax):
        c.add_axiom(l, r, i)
    t0 = time.process_time()
    st = c.run(budget_s=60)
    out = dict(diag="B", world=world, n_axioms=len(ax),
               n_inst=sum(1 for a in ax if a[2] == "inst"), status=st,
               cpu=round(time.process_time() - t0, 2), active=len(c.active()),
               deferred=len(c.deferred), passive=len(c.passive), stats=dict(c.stats))
    out["decide"] = [decide(c, bank, name, k, prims, m) for m in GRID[k]]
    return out


def diag_c(world, cores=(10, 20, 40), sample=60, budget=20.0):
    snap, job = load_final(world)
    name, k, prims, bank, w = world_setup(world, snap["concepts"])
    ax = sorted(agent_axioms(bank, snap), key=lambda a: a[3])
    rng = np.random.default_rng(SEED)
    res = []
    for n in cores:
        if n >= len(ax):
            continue
        core = ax[:n]
        later = ax[n:]
        idx = rng.choice(len(later), size=min(sample, len(later)), replace=False)
        c = Completion(bank)
        for i, (l, r, o, t) in enumerate(core):
            c.add_axiom(l, r, i)
        t0 = time.process_time()
        st = c.run(budget_s=budget)
        proved = sum(1 for i in idx if c.joinable(later[i][0], later[i][1]))
        res.append(dict(core=n, status=st, active=len(c.active()), cpu=round(time.process_time() - t0, 2),
                        sample=len(idx), proved_by_core=proved,
                        sample_inst=sum(1 for i in idx if later[i][2] == "inst")))
    return dict(diag="C", world=world, n_axioms=len(ax), cores=res)


def diag_d(world, sample=200):
    """Independence by small countermodels: an axiom a with a model (size 2 or 3) of the
    other axioms that violates a is certified independent; also counts models of all
    axioms and checks the early-core question of C with models instead of proofs."""
    from fkc002.core.models import SmallModels, unfold_concepts
    snap, job = load_final(world)
    name, k, prims, bank, w = world_setup(world, snap["concepts"])
    bodies = {c["sym"]: bank.from_nested(c["body"]) for c in snap["concepts"]}
    ax = sorted(((a[0], a[1], a[2], a[3]) for a in agent_axioms(bank, snap) if a[2] != "def"),
                key=lambda a: a[3])
    memo = {}
    eqs = [(unfold_concepts(bank, l, bodies, memo), unfold_concepts(bank, r, bodies, memo))
           for l, r, o, t in ax]
    sig = [(s, ar) for s, _, ar in w.prims]
    out = dict(diag="D", world=world, n_axioms=len(eqs))
    rng = np.random.default_rng(SEED)
    for n in (2, 3):
        t0 = time.process_time()
        sm = SmallModels(bank, sig, n)
        order = sorted(range(len(eqs)), key=lambda i: (bank.nvars(eqs[i][0]) + bank.nvars(eqs[i][1]),
                                                          bank.weight[eqs[i][0]]))
        prof = sm.violation_profile([eqs[i] for i in order], max_viol=1)
        n_models = sum(1 for v in prof.values() if not v)
        indep = sorted({order[v[0]] for v in prof.values() if v})
        # early core (first 20 axioms by time): later axioms violated by some model of the core
        core_rows = sm.models_of(eqs[:20])
        later = list(range(20, len(eqs)))
        pick = rng.choice(later, size=min(sample, len(later)), replace=False) if later else []
        cm_later = sum(1 for i in pick if len(core_rows) and not np.all(sm.holds(eqs[i][0], eqs[i][1], core_rows)))
        out[f"n{n}"] = dict(models_of_all=n_models, certified_independent=len(indep),
                            indep_inst=sum(1 for i in indep if ax[i][2] == "inst"),
                            core20_models=int(len(core_rows)), later_sample=len(pick),
                            later_refuted_by_core_model=cm_later,
                            cpu=round(time.process_time() - t0, 2))
    return out


SHEFFER = [("f(f(x,x),f(x,x))", "x"), ("f(x,f(y,f(y,y)))", "f(x,x)"),
           ("f(f(x,f(y,z)),f(x,f(y,z)))", "f(f(f(y,y),x),f(f(z,z),x))")]   # Sheffer 1913
BASIS_E = {"IMP": gt.KNOWN_BASES["IMP"], "NAND": SHEFFER, "NOR": SHEFFER}


def diag_e(world, core=20, budget=60.0):
    """Is the early core of the agent's axioms already a complete theory?  Each axiom of
    a literature basis (EVALUATOR_ONLY; checked true in A first) is attacked by
    goal-directed completion from the first `core` axioms.  All proved => the core
    derives the whole equational theory, so every later axiom was derivable."""
    from fkc001.evaluator.gt import IndependentSemantics
    snap, job = load_final(world)
    name, k, prims, bank, w = world_setup(world, snap["concepts"])
    symmap = {nm: sym for sym, nm, _ in w.prims}
    ax = sorted(agent_axioms(bank, snap), key=lambda a: a[3])
    core_ax = [(l, r) for l, r, o, t in ax[:core]]
    defs = [(l, r) for l, r, o, t in ax[core:] if o == "def"]
    sem = IndependentSemantics(k, prims, [])
    res = []
    for ls, rs in BASIS_E[world]:
        lt, rt = gt.parse(ls, bank, symmap), gt.parse(rs, bank, symmap)
        assert sem.holds(bank.to_nested(lt), bank.to_nested(rt)), (world, ls, rs)
        t0 = time.process_time()
        p = prove(bank, core_ax + defs, lt, rt, budget_s=budget)
        res.append(dict(goal=f"{ls} = {rs}", proved=p, cpu=round(time.process_time() - t0, 2)))
    return dict(diag="E", world=world, core=core,
                core_axioms=[bank.show(l) + " = " + bank.show(r) for l, r in core_ax],
                n_later=len(ax) - core, goals=res)


FUN = {"A": diag_a, "B": diag_b, "C": diag_c, "D": diag_d, "E": diag_e}
TARGETS = {
    "A": list(LIT),
    "B": ["AND", "XOR", "IMP", "NAND", "NOR", "IMPF", "T3_012120201", "T3_021210102",
          "T3_000011012", "T3_010112022", "R3_11", "R3_12"],
    "C": ["IMP", "NAND", "NOR", "IMPF", "R3_11", "R3_12"],
    "D": ["AND", "XOR", "IMP", "NAND", "NOR", "IMPF", "T3_012120201", "T3_021210102",
          "T3_000011012", "T3_010112022", "R3_11", "R3_12"],
    "E": ["IMP", "NAND", "NOR"],
}


def _job(args):
    d, world = args
    try:
        return FUN[d](world)
    except Exception as e:  # recorded, never hidden
        import traceback
        return dict(diag=d, world=world, error=traceback.format_exc())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("diag")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    jobs = [(a.diag, w) for w in TARGETS[a.diag]]
    t0 = time.time()
    with Pool(a.workers) as pool:
        res = pool.map(_job, jobs)
    path = os.path.join(OUT, f"phase0_{a.diag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dict(diag=a.diag, wall=round(time.time() - t0, 1), results=res), f, indent=1)
    for r in res:
        if "error" in r:
            print(r["world"], "ERROR", r["error"].splitlines()[-1])
            continue
        dec = " ".join(f"m{x['m']}:{x['PC']:.3f}" + ("!" if x["unsound_nfs"] else "")
                       for x in r.get("decide", []) if x["PC"] is not None)
        print(r["world"], r.get("status"), "active", r.get("active"), "cpu", r.get("cpu"), dec,
              r.get("cores", ""), r.get("n_axioms", ""), r.get("n2", ""), r.get("n3", ""),
              [(g["proved"], g["cpu"]) for g in r.get("goals", [])])


if __name__ == "__main__":
    main()
