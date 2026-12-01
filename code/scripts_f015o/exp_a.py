"""Study A1-A3: cross-cell minimal relaxation search on new DEV roots 990201-990240 (pre-registration
registry_f015o/HYPOTHESES_PREREGISTERED_F015O_A.json). Core-initialised (multi-start + delay profile on the training
data; no truth-centred initial values), Core-generated candidates (lcn1.relax.generate on the Core's own graph).
Methods: neighbourhood search (main), exhaustive search (all shared / prior cells, all functions), single-cell
(LCN-0-style), truth-list (S4a2-style evaluator-given candidates; s1 only, comparison with F014-O). Abstention ->
inquiry: 2 more episodes, neighbourhood search again."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from worlds_a import AUniverse, Life  # noqa: E402  (EVALUATOR_ONLY)
from lcn0 import fitting as F  # noqa: E402
from lcn1 import relax as RX  # noqa: E402
import budget15 as B  # noqa: E402

ROOTS = list(range(990201, 990241))
SCEN = [("s1", 0.0), ("s1", 0.02), ("s1", 0.05), ("s1", 0.10), ("s2", 0.10), ("s3", 0.10), ("s4", 0.10), ("s5", 0.10), ("s6", 0.10)]
TRUTH = {"s1": [("untie", "K", (3,))], "s2": [("untie", "K", (3,)), ("local", 5)], "s3": [("untie", "K", (3,)), ("untie", "R", (3,))],
         "s4": [("drop_prior", "R")], "s5": [], "s6": [("untie", "K", (3,)), ("drop_prior", "R")]}


def core_graph(scen, U):
    """the Core's CURRENT hypothesis graph (structure only; values are Core-fitted). In s4 / s6 the R cell carries a
    contaminated borrowed prior (sender value off by (-0.04, +0.25) in (rho, theta), precision 1e5)."""
    wrong_tie = scen in ("s1", "s2", "s3", "s6")
    cells = dict(R=dict(type="res", v=[0.88, 0.5, 0.88 * np.cos(0.5)]), D=dict(type="delay", v=[10]))
    if wrong_tie:
        cells["K"] = dict(type="pole", v=[0.75]); kf1 = kf2 = "K"
    else:
        cells["Ka"] = dict(type="pole", v=[0.75]); cells["Kb"] = dict(type="pole", v=[0.75]); kf1, kf2 = "Ka", "Kb"
    if scen in ("s4", "s6"):
        r0, t0 = U.rho - 0.04, U.theta + 0.25; mu = np.array([r0, t0, r0 * np.cos(t0)])
        cells["R"]["prior"] = (mu, np.eye(3) * 1e5); cells["R"]["v"] = list(mu)            # EVALUATOR builds the corrupted sender value
    funcs = {3: [dict(src=0, word=[(kf1, 1), ("R", 1)])], 4: [dict(src=1, word=[(kf2, 1)])], 5: [dict(src=2, word=[("R", 1), ("D", 1)])],
             6: [dict(src=0, word=[(kf2, 1), ("D", 1)])]}
    return RX.Graph(cells, funcs)


def core_init(g, lds):
    """Core-side initialisation: delay profile (6..18) then multi-start over leak / resonance values (data only)."""
    best = None
    for d in range(6, 19):
        h = g.copy(); h.cells["D"]["v"] = np.array([d], float); h, nl = RX.fit(h, lds, maxiter=60)
        if best is None or nl < best[0]:
            best = (nl, d)
    g.cells["D"]["v"] = np.array([best[1]], float); best = None
    for kv in (0.6, 0.85):
        for rho in (0.85, 0.93):
            for th in (0.4, 0.7):
                h = g.copy()
                for a, c in h.cells.items():
                    if c["type"] == "pole":
                        c["v"] = np.array([kv])
                    if c["type"] == "res" and c["prior"] is None:
                        c["v"] = np.array([rho, th, rho * np.cos(th)])
                h, nl = RX.fit(h, lds)
                if best is None or nl < best[0]:
                    best = (nl, h)
    return best[1]


def truth_graph(scen, U):
    cells = dict(Ka=dict(type="pole", v=[U.pa]), Kb=dict(type="pole", v=[U.pb]), Ra=dict(type="res", v=[U.rho, U.theta, U.rho * np.cos(U.theta)]),
                 Rb=dict(type="res", v=[U.rho, U.theta_b, U.rho * np.cos(U.theta_b)]), D=dict(type="delay", v=[U.d]))
    f5 = [("Rb", 1), ("D", 1)]
    if scen == "s2":
        cells["X"] = dict(type="pole", v=[U.px]); f5 = f5 + [("X", 1)]
    funcs = {3: [dict(src=0, word=[("Ka", 1), ("Ra", 1)])], 4: [dict(src=1, word=[("Kb", 1)])], 5: [dict(src=2, word=f5)], 6: [dict(src=0, word=[("Kb", 1), ("D", 1)])]}
    return RX.Graph(cells, funcs)


def canon(ops):
    out = set()
    for o in ops:
        o = tuple(o)
        if o[0] == "untie":
            out.add(("untie", o[1].split("~")[0], tuple(sorted(int(x) for x in o[2]))))
        elif o[0] == "local":
            out.add(("local", int(o[1])))
        else:
            out.add((o[0], o[1].split("~")[0]))
    return out


def judge(ops, truth, users):
    """exact / partial / wrong / keep; untie subsets are compared up to complement within the cell's users."""
    got = set()
    for o in canon(ops):
        if o[0] == "untie":
            us = users.get(o[1], ()); S = tuple(sorted(o[2])); comp = tuple(u for u in us if u not in S); o = ("untie", o[1], min(S, comp))
        got.add(o)
    tr = set(truth)
    if got == tr:
        return "exact"
    if not tr:
        return "false_alarm"
    if not got:
        return "keep_miss"
    return "partial" if got & tr else "wrong"


def run(job):
    root = job["root"]; out = dict(id=job["id"], root=root, scen={})
    for scen, delta in SCEN:
        U = AUniverse(root, scen, delta); L = Life(U, U.tasks(), root * 100 + int(delta * 100) + 7)
        O, A, _ = L.collect(2, 0); Ot, At, _ = L.collect(8, 1); lds = [F.LifeData(O, A)]; lts = [F.LifeData(Ot, At)]
        g = core_init(core_graph(scen, U), lds); users = {a: g.users(a) for a in g.cells}
        truth = TRUTH[scen] if not (scen == "s1" and delta == 0.0) else []
        rec = dict(delta=delta, init=dict(values={a: c["v"].tolist() for a, c in g.cells.items()}), truth=[list(map(str, t)) for t in truth])
        tg, _ = RX.fit(truth_graph(scen, U), lds); rec["nmse_truth"] = RX.test_nmse(tg, lds, lts); rec["nmse_keep"] = RX.test_nmse(g, lds, lts)
        for meth in ("neighbourhood", "exhaustive", "single", "truthlist"):
            if meth == "truthlist" and scen != "s1":
                continue
            if meth == "single":
                r = RX.single_cell(g, lds)
            elif meth == "truthlist":
                c0 = dict(RX.COUNT); g0, nl0 = RX.fit(g.copy(), lds); cands = [((), RX.score(g0, lds, nl0), g0)]
                for op in [("untie", "K", frozenset({3})), ("untie", "K", frozenset({4})), ("untie", "K", frozenset({6})), ("untie", "R", frozenset({3}))]:
                    h, nl = RX.fit(RX.apply(g0, op), lds); cands.append(((RX.op_key(op),), RX.score(h, lds, nl), h))
                b = min(cands, key=lambda t: t[1]); r = dict(choice=[list(map(str, o)) for o in b[0]], ops=b[0], graph=b[2], n_fits=RX.COUNT["fits"] - c0["fits"])
            else:
                r = RX.search(g, lds, scope=meth)
            res = dict(choice=r["choice"], verdict=judge(r.get("ops", ()), truth, users), n_fits=r.get("n_fits"), fired=r.get("fired"),
                       nmse=RX.test_nmse(r["graph"], lds, lts))
            for k in ("abstain", "runner_up", "d_runner", "residual_fired", "strains", "n_evals", "n_candidates", "top", "score", "score_keep"):
                if k in r:
                    res[k] = r[k]
            if meth == "neighbourhood" and r.get("abstain"):
                O2, A2, _ = L.collect(2, 2); lds2 = [F.LifeData(np.concatenate([O, O2]), np.concatenate([A, A2]))]
                r2 = RX.search(g, lds2, scope="neighbourhood")
                res["after_inquiry"] = dict(choice=r2["choice"], verdict=judge(r2["ops"], truth, users), abstain=r2["abstain"], n_fits=r2["n_fits"], nmse=RX.test_nmse(r2["graph"], lds2, lts))
            rec[meth] = res; B.check()
        out["scen"][f"{scen}_{delta}"] = rec
    return out


def jobs():
    return [dict(id=f"a_{r}", root=r, cap_s=900) for r in ROOTS]
