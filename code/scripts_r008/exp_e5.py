"""R8-E5 - temporal representation and the OMEGA v4.2 packet cross-check. Roots 960901-960908 x 6 families (48 jobs).
Read-only OMEGA copy (C:/Users/Home1/NOUS_R005/ref/omega_v42); the Core receives FIXED packet rows (no action
choice -> no active-inquiry claim). Strong baselines from OMEGA's own state.run on the new root: Compact (RPI
state, 'learned'), window3/8/32/96, kernel, full_prefix, history_gru (OMEGA's GRU, 24 AdamW steps, registered).
R008 arms (selection on the 64 source packets only, 48/16 split, 3 rounds x 150 screens, <= 2 admitted per round,
FWL gain >= 0.02 over the OMEGA Compact base = bias + last-row channels 0-3; closed-form ridge readout 0.3):
  TT_<rep>_<gen>   rep in {r7: R007 ops + POLES_T, temporal: + wide poles + sum / first / lag / win / rmax}
                   gen in {knowledge: children of admitted trees + depth-1, enum: depth-ordered enumeration}
                   -> the 2 x 2 separates the representation gain from the recursive-generator gain
  TK_direct        ridge on the whole depth-1 temporal bank (no selection, no generation; penalty chosen on the split)
Metrics (EVALUATOR_ONLY, OMEGA units): risk on 24 new packets, pair_risk on 32 exact-alias packets; selected trees,
depth, generation; CPU."""
import os, sys, time
import numpy as np
from kcg import ttrees as TT

REF = os.environ.get("OMEGA_V42_REF", r"C:\Users\Home1\NOUS_R005\ref\omega_v42")
FAMILIES = ("markov", "short", "delay", "integrator", "variable", "impossible")


def jobs():
    return [dict(id=f"E5_{f}_{r}", root=r, family=f, cost=4) for f in FAMILIES for r in range(960901, 960909)]


def p1_jobs():
    return [dict(id=f"P1E5_{f}_960191", root=960191, family=f, cost=4) for f in ("delay", "integrator", "variable")]


def _omega():
    if REF not in sys.path:
        sys.path.insert(0, REF)
    import state, world
    return state, world


def select(rep, gen, Xs, Ms, y, base, st, rng, rounds=3, budget=150, k=2, thr=0.02):
    n = len(y); ii = rng.permutation(n); f_, j_ = ii[: int(.75 * n)], ii[int(.75 * n):]
    chosen, gens, screened, log = [], {}, set(), []; Xc = np.zeros((n, 0)); d = Xs.shape[2]
    for rd in range(rounds):
        pool = TT.knowledge_cands(chosen, d, rep) if gen == "knowledge" else TT.enum_iter(d, rep)
        cands = []
        for e in pool:
            s = TT.sig(e)
            if s in screened or s in gens:
                continue
            cands.append(e)
            if len(cands) >= budget:
                break
        if not cands:
            break
        screened.update(TT.sig(e) for e in cands)
        V = TT.last_values(cands, Xs, Ms); V = (V - V.mean(0)) / (V.std(0) + 1e-6)
        for _ in range(k):
            X0 = np.c_[base, Xc]; w0 = st.ridge(X0[f_], y[f_], .3); b0 = np.mean((X0[j_] @ w0 - y[j_]) ** 2)
            g = np.full(V.shape[1], -np.inf)
            for c in range(V.shape[1]):
                if TT.sig(cands[c]) in gens:
                    continue
                X1 = np.c_[X0, V[:, c]]; w1 = st.ridge(X1[f_], y[f_], .3); g[c] = 1 - np.mean((X1[j_] @ w1 - y[j_]) ** 2) / b0
            c = int(np.argmax(g))
            if not np.isfinite(g[c]) or g[c] < thr:
                break
            e = cands[c]; s = TT.sig(e); chosen.append(e); Xc = np.c_[Xc, V[:, c]]
            par = [TT.sig(p) for p in chosen[:-1] if TT.sig(p) in s and TT.sig(p) != s]
            gens[s] = 1 + max([gens[p] for p in par] or [-1])
            log.append(dict(round=rd, sig=s, gain=float(g[c]), depth=TT.depth(e), gen=gens[s]))
    return chosen, log


def run(job):
    t0 = time.process_time()
    st, wd = _omega()
    root, fam = job["root"], job["family"]
    om = st.run(root, fam)
    out = {"arms": {k: dict(risk=v["risk"], pair_risk=v["pair_risk"], source_cpu=v.get("source_cpu")) for k, v in om["arms"].items()}}
    out["omega_cpu"] = time.process_time() - t0
    ancestry, new, shots, paired, _ = wd.state_world(root, fam)
    target = new + paired
    y = np.array([a[2][-1] for a in ancestry]); y2 = np.array([a[2][-1] for a in target])
    rows = [wd.masked_inputs(p) for p in ancestry]; rows2 = [wd.masked_inputs(p) for p in target]
    Rall = np.vstack(rows); mu, sd = Rall.mean(0), Rall.std(0) + 1e-6
    Xs, Ms = TT.pad(rows, mu, sd); X2, M2 = TT.pad(rows2, mu, sd)
    base = st.bias(np.array([r[-1, :4] for r in rows])); base2 = st.bias(np.array([r[-1, :4] for r in rows2]))
    for rep in ("r7", "temporal"):
        for gen in ("knowledge", "enum"):
            t1 = time.process_time(); rng = np.random.default_rng([root, 31, len(out["arms"])])
            chosen, log = select(rep, gen, Xs, Ms, y, base, st, rng)
            if chosen:
                V = TT.last_values(chosen, Xs, Ms); V2 = TT.last_values(chosen, X2, M2)
                m_, s_ = V.mean(0), V.std(0) + 1e-6; X = np.c_[base, (V - m_) / s_]; Xt = np.c_[base2, (V2 - m_) / s_]
            else:
                X, Xt = base, base2
            w = st.ridge(X, y, .3); p = Xt @ w
            out["arms"][f"TT_{rep}_{gen}"] = dict(risk=st.mse(p[:24], y2[:24]), pair_risk=st.mse(p[24:], y2[24:]), selected=log,
                                                   max_depth=max([x["depth"] for x in log] or [0]), max_gen=max([x["gen"] for x in log] or [0]),
                                                   cpu=time.process_time() - t1)
    t1 = time.process_time(); bank = TT.level1(Xs.shape[2], "temporal")
    V = TT.last_values(bank, Xs, Ms); V2 = TT.last_values(bank, X2, M2); m_, s_ = V.mean(0), V.std(0) + 1e-6
    X = np.c_[base, (V - m_) / s_]; Xt = np.c_[base2, (V2 - m_) / s_]
    rng = np.random.default_rng([root, 32]); ii = rng.permutation(len(y)); f_, j_ = ii[:48], ii[48:]
    pens = (0.3, 3.0, 30.0, 300.0); errs = [np.mean((X[j_] @ st.ridge(X[f_], y[f_], pn) - y[j_]) ** 2) for pn in pens]
    pn = pens[int(np.argmin(errs))]; p = Xt @ st.ridge(X, y, pn)
    out["arms"]["TK_direct"] = dict(risk=st.mse(p[:24], y2[:24]), pair_risk=st.mse(p[24:], y2[24:]), penalty=pn, n_features=len(bank),
                                    cpu=time.process_time() - t1)
    out["cpu"] = time.process_time() - t0
    return out
