"""EVALUATOR_ONLY.  Assessment of FKC-001 and FKC-002 knowledge snapshots on one scale.

Nothing here is imported by fkc002.core.  The same term sampler, seeds and metrics are
applied to both agents (the FKC-001 evaluator is frozen and only measures its own
snapshot format, so the sampler is re-stated here with the identical rng call sequence).
"""
import time
from collections import defaultdict

import numpy as np

from fkc001.core.bank import Bank
from fkc001.core.instances import make_prims
from fkc001.core.world import Evaluator, World
from fkc001.evaluator import gt
from fkc001.evaluator.assess import eval_seed
from fkc002.core.completion import prove
from fkc002.core.knowledge import KB
from fkc002.core.models import SmallModels, constancy_law, representative, unfold_concepts

GRID = {2: [3, 4, 5, 6, 7], 3: [2, 3, 4, 5]}
SHEFFER = [("f(f(x,x),f(x,x))", "x"), ("f(x,f(y,f(y,y)))", "f(x,x)"),
           ("f(f(x,f(y,z)),f(x,f(y,z)))", "f(f(f(y,y),x),f(f(z,z),x))")]


def known_basis(world):
    """Literature bases (EVALUATOR_ONLY), written in the primitive symbols."""
    if world in gt.KNOWN_BASES:
        return gt.KNOWN_BASES[world]
    if world in ("NAND", "NOR"):
        return SHEFFER
    if world == "T3_000011012":
        return gt.KNOWN_BASES["AND"]
    if world == "T3_012120201":
        return [("f(x,y)", "f(y,x)"), ("f(f(x,y),z)", "f(x,f(y,z))"), ("f(x,f(x,f(x,y)))", "y")]
    if world == "T3_021210102":
        return [("f(x,x)", "x"), ("f(x,y)", "f(y,x)"), ("f(x,f(x,y))", "y"),
                ("f(f(x,u),f(z,y))", "f(f(x,y),f(z,u))")]
    return None


# ---------------------------------------------------------------- rebuilding
def bank_world(world, concepts):
    k, prims = make_prims(world)
    bank = Bank()
    w = World(k, prims)
    for sym, name, arity in w.prims:
        bank.add_sym(sym, arity, name)
    for c in concepts:
        bank.add_sym(c["sym"], c["arity"], c["name"])
        w.add_op(c["sym"], c["arity"], c["table"])
    return k, prims, bank, w


def rebuild(snap, world, agent):
    """(k, prims, bank, nf, nf_R) for a snapshot of agent 'FKC1' or 'FKC2'.  nf is the
    agent's decision procedure; nf_R (FKC2 only, else None) uses the completion state R
    alone, without decision memory."""
    k, prims, bank, w = bank_world(world, snap["concepts"])
    if agent == "FKC1":
        _, _, th = gt.rebuild(snap, k, prims)
        bank = th.bank
        return k, prims, bank, th.nf, None
    kb = KB(bank)
    for e in snap["R"]:
        l, r = bank.from_nested(e["lhs"]), bank.from_nested(e["rhs"])
        kb.cmp.th.add(l, r, 0, "completion", kind="lemma")
    for x in snap["bridges"]:
        kb.mem.add(bank.from_nested(x["lhs"]), bank.from_nested(x["rhs"]), 0,
                   x.get("origin", "memory"), kind="lemma")
    for c in snap["concepts"]:
        if c["sym"] in snap["unfold"]:
            kb.unfold[c["sym"]] = representative(bank, bank.from_nested(c["body"]), c["arity"])
    return k, prims, bank, kb.nf, lambda t: kb.cmp.th.nf(kb.expand(t))


def theory_laws(snap, agent):
    """Independent knowledge in arrival order: (lhs, rhs, origin, t, record)."""
    out = []
    for L in snap["laws"]:
        if not L.get("active", True) or L["origin"] == "def":
            continue
        if agent == "FKC1" and L.get("kind", "axiom") != "axiom":
            continue
        if agent == "FKC2" and L["kind"] != "axiom":
            continue
        out.append(L)
    return sorted(out, key=lambda L: L["t"])


# ---------------------------------------------------------------- metrics
def canonicity(nf, bank, k, prims, m, n_terms, smax, seed):
    """Same sampler and rng sequence as fkc001.evaluator.gt.canonicity."""
    pw = World(k, prims)
    pbank = Bank()
    for sym, name, arity in pw.prims:
        pbank.add_sym(sym, arity, name)
    ev = Evaluator(pw, pbank, m)
    rng = np.random.default_rng(seed)
    prim_syms = [s for s, _, _ in pw.prims]
    groups = defaultdict(list)
    seen = set()
    for _ in range(n_terms):
        s = int(rng.integers(1, smax + 1))
        t = gt.random_prim_term(pbank, prim_syms, rng, s, m)
        if t in seen:
            continue
        seen.add(t)
        groups[ev.ev(t).tobytes()].append(nf(bank.from_nested(pbank.to_nested(t))))
    pairs = same = 0
    tabs_of_nf = defaultdict(set)
    for tb, v in groups.items():
        n = len(v)
        pairs += n * (n - 1) // 2
        cnt = defaultdict(int)
        for x in v:
            cnt[x] += 1
            tabs_of_nf[x].add(tb)
        same += sum(c * (c - 1) // 2 for c in cnt.values())
    return dict(m=m, PC=(same / pairs) if pairs else None, pairs=pairs,
                unsound_nfs=sum(1 for s in tabs_of_nf.values() if len(s) > 1))


def soundness(snap, k, prims):
    sem = gt.IndependentSemantics(k, prims, snap["concepts"])
    eqs = [(L["lhs"], L["rhs"]) for L in snap["laws"]]
    eqs += [(e["lhs"], e["rhs"]) for e in snap.get("R", [])]
    eqs += [(e["lhs"], e["rhs"]) for e in snap.get("bridges", [])]
    bad = sum(1 for l, r in eqs if not sem.holds(l, r))
    badc = sum(1 for c in snap["concepts"] if not sem.concept_table_ok(c))
    return dict(checked=len(eqs), false=bad, concepts=len(snap["concepts"]), concept_tables_false=badc)


def certificate_audit(snap, bank, k, prims, nf_R, n=400, seed=1104995):
    """R COMPLETE claims that R alone joins every consequence of the axioms.  Instances
    of the axioms under random substitutions inside random contexts are consequences;
    any unjoined one falsifies the certificate."""
    if snap.get("R_status") != "COMPLETE":
        return None
    laws = [(bank.from_nested(L["lhs"]), bank.from_nested(L["rhs"])) for L in snap["laws"]]
    if not laws:
        return dict(samples=0, unjoined=0)
    rng = np.random.default_rng(seed)
    prim_syms = [s for s, _, ar in World(k, prims).prims]
    fails = 0
    for _ in range(n):
        l, r = laws[int(rng.integers(len(laws)))]
        vs = bank.var_order(l)
        bank.var_order(r, vs)
        sigma = {v: gt.random_prim_term(bank, prim_syms, rng, int(rng.integers(0, 4)), 4) for v in vs}
        a, b = bank.subst(l, sigma), bank.subst(r, sigma)
        for _ in range(int(rng.integers(0, 3))):
            ctx = gt.random_prim_term(bank, prim_syms, rng, int(rng.integers(0, 3)), 4)
            binary = [s for s in prim_syms if bank.arity[s] == 2]
            if not binary:
                break
            f = binary[0]
            a, b = (bank.mk(f, (a, ctx)), bank.mk(f, (b, ctx))) if rng.random() < 0.5 else \
                (bank.mk(f, (ctx, a)), bank.mk(f, (ctx, b)))
        fails += int(nf_R(a) != nf_R(b))
    return dict(samples=n, unjoined=fails)


def rediscovery(snap, world, agent, sample=15, budget=0.5, seed=1104996):
    """For sampled independent laws (not the first): derivable from the laws learned
    before it (proof found) = rediscovered; a small model (size 2 or 3) of the earlier
    laws violating it or a terminated completion = certified new; else unknown.
    "Before" is the position in the snapshot's arrival-ordered law list (law times restart
    in probes); only laws and definitions already present when a law arrived are used."""
    k, prims, bank, w = bank_world(world, snap["concepts"])
    indexed = []
    all_defs = []
    def_pos = {}
    nullary = {c["sym"] for c in snap["concepts"] if c["arity"] == 0}
    for pos, L in enumerate(snap["laws"]):
        if not L.get("active", True):
            continue
        if L["origin"] == "def":
            all_defs.append((pos, (bank.from_nested(L["lhs"]), bank.from_nested(L["rhs"]))))
            for side in (L["lhs"], L["rhs"]):
                if isinstance(side, list) and len(side) == 1 and side[0] in nullary:
                    def_pos.setdefault(side[0], pos)
            continue
        if agent == "FKC1" and L.get("kind", "axiom") != "axiom":
            continue
        if agent == "FKC2" and L["kind"] != "axiom":
            continue
        indexed.append((pos, L))
    laws = [L for _, L in indexed]
    positions = [pos for pos, _ in indexed]
    bodies = {c["sym"]: representative(bank, bank.from_nested(c["body"]), c["arity"])
              for c in snap["concepts"]}
    if len(laws) < 2:
        return dict(n=len(laws), sampled=0, derivable=0, new_certified=0, unknown=0, contradictions=0)
    rng = np.random.default_rng(seed)
    idx = sorted(rng.choice(np.arange(1, len(laws)), size=min(sample, len(laws) - 1), replace=False))
    sig = [(s, a) for s, _, a in w.prims]
    sms = [SmallModels(bank, sig, n) for n in (2, 3)]
    memo = {}
    unf = lambda t: unfold_concepts(bank, t, bodies, memo)
    folded_const = []
    for c in snap["concepts"]:
        if c["arity"] == 0 and c.get("mode", "fold") == "fold" and c["sym"] in def_pos:
            cl = constancy_law(bank, unf(bank.from_nested(c["body"])))
            if cl is not None:
                folded_const.append((def_pos[c["sym"]], cl))
    eqs = [(bank.from_nested(L["lhs"]), bank.from_nested(L["rhs"])) for L in laws]
    der = new = unk = 0
    detail = []
    for i in idx:
        pos = positions[int(i)]
        l, r = eqs[i]
        earlier = eqs[:i]
        prior_const = [cl for p, cl in folded_const if p < pos]
        prior_defs = [eq for p, eq in all_defs if p < pos]
        ue = prior_const + [(unf(x), unf(y)) for x, y in earlier]
        status = None
        for sm in sms:
            rows = sm.models_of(ue)
            if len(rows) and not np.all(sm.holds(unf(l), unf(r), rows)):
                status = "new_model"
                break
        if status is None:
            p = prove(bank, earlier + prior_defs, l, r, budget_s=budget)
            status = {True: "derivable", False: "new_completion", None: "unknown"}[p]
        der += status == "derivable"
        new += status.startswith("new")
        unk += status == "unknown"
        L = laws[int(i)]
        agent_cert = bool(L.get("cert")) or str(L.get("gap", "")).startswith("theory")
        detail.append(dict(i=int(i), status=status, agent_certified=agent_cert, origin=L["origin"]))
    return dict(n=len(laws), sampled=len(idx), derivable=der, new_certified=new, unknown=unk,
                contradictions=sum(1 for d in detail if d["status"] == "derivable" and d["agent_certified"]),
                detail=detail)


def basis(snap, world, bank, nf, k, prims, budget=2.0):
    ax = known_basis(world)
    if not ax:
        return None
    w = World(k, prims)
    symmap = {name: sym for sym, name, _ in w.prims}
    sem = gt.IndependentSemantics(k, prims, [])
    laws = [(bank.from_nested(L["lhs"]), bank.from_nested(L["rhs"])) for L in snap["laws"]
            if L.get("active", True)]
    by_nf = proved = 0
    for l, r in ax:
        lt, rt = gt.parse(l, bank, symmap), gt.parse(r, bank, symmap)
        assert sem.holds(bank.to_nested(lt), bank.to_nested(rt)), (world, l, r)
        by_nf += int(nf(lt) == nf(rt))
        proved += int(prove(bank, laws, lt, rt, budget_s=budget) is True)
    return dict(size=len(ax), decided_by_nf=by_nf, proved_from_axioms=proved)


def assess(snap, world, agent, full=True, n_terms=3000, smax=10):
    t0 = time.process_time()
    k, prims, bank, nf, nf_R = rebuild(snap, world, agent)
    out = dict(world=world, agent=agent, frac=snap["frac"], t=snap["t"])
    out["soundness"] = soundness(snap, k, prims)
    laws = theory_laws(snap, agent)
    out["n_theory"] = len(laws)
    out["n_concepts"] = len(snap["concepts"])
    out["concept_modes"] = [c.get("mode", "fold") for c in snap["concepts"]]
    out["concept_names"] = [gt.name_concept(c, k) for c in snap["concepts"]]
    if agent == "FKC2":
        out["n_demoted"] = sum(1 for L in snap["laws"] if L["kind"] == "lemma")
        out["n_certified"] = sum(1 for L in laws if L["cert"] or L["gap"].startswith("theory"))
        out["R"] = len(snap["R"])
        out["R_status"] = snap["R_status"]
        out["M"] = len(snap["bridges"])
        out["M_memory"] = sum(1 for x in snap["bridges"] if x.get("origin", "memory") == "memory")
        out["stop_reason"] = snap.get("stop_reason")
    else:
        out["n_lemmas"] = sum(1 for L in snap["laws"] if L.get("active", True) and L.get("kind") == "lemma")
    out["canon"] = {m: canonicity(nf, bank, k, prims, m, n_terms, smax, eval_seed(world, m)) for m in GRID[k]}
    out["certified_levels"] = [int(m) for m, L in snap["levels"].items() if L["certified"]]
    measured = [out["canon"][m]["PC"] for m in out["certified_levels"]
                if m in out["canon"] and out["canon"][m]["PC"] is not None]
    out["cert_levels_canonical"] = all(pc == 1.0 for pc in measured) if measured else None
    out["level_states"] = {str(m): L["state"] for m, L in snap["levels"].items()}
    if full:
        if agent == "FKC2":
            out["certificate_audit"] = certificate_audit(snap, bank, k, prims, nf_R)
        out["rediscovery"] = rediscovery(snap, world, agent)
        out["basis"] = basis(snap, world, bank, nf, k, prims)
        if k == 2:
            ms0 = gt.min_sizes(k, prims, [], 3, smax=12)
            ms1 = gt.min_sizes(k, prims, snap["concepts"], 3, smax=12)
            out["capability_m3"] = dict(
                mean_size_prim=float(np.mean(list(ms0.values()))),
                mean_size_vocab=float(np.mean([ms1[t] for t in ms0 if t in ms1])) if ms1 else None,
                within4_prim=sum(1 for v in ms0.values() if v <= 4),
                within4_vocab=sum(1 for v in ms1.values() if v <= 4))
    out["eval_cpu"] = round(time.process_time() - t0, 2)
    return out
