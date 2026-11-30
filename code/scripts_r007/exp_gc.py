"""R7-GC — cross-check of recursive knowledge formation in the OMEGA v4.2 RPI packet environment (official-style
environment, read-only copy; new DEV roots 958201-958208; no OMEGA root reused).

The packet environment gives the Core FIXED factual rows masked_inputs(packet) = [sensor(3), previous y,
previous action one-hot(4)] and the final y; the Core does NOT choose actions -> no active-inquiry claim here.
GC-R5   the R005 G-C adapter re-run on the new roots (OMEGA's own arms, KC-AF, KC-AF_L, ledger between providers):
        replication on new DEV roots.
GC-D    KC-LOOM-D tree coordinates over the 8 row channels (mem / prod / gate, poles POLES_T), values at the
        packet's last row, closed-form ridge readout (penalty 0.3) on [OMEGA Compact base (bias + last row
        channels 0-3), selected trees]. Selection is Core-side on the 64 source packets only: 3 rounds, each round
        the generator proposes 150 trees (P1: 40 did not cover the depth-1 trees of 8 channels), the FWL gain on a 48/16 split (as R005 select_bank) admits up to 2 trees
        with gain >= 0.02 (greedy, sequential). Generators with the same budget:
          KCD_knowledge  depth-1 trees + trees built on the admitted trees (recursive; parents = admitted)
          KCD_enum       leaf-built trees in depth order (novelty-first walk)
          KCD_random     random leaf-built trees (depth <= 3)
          *_wide         knowledge / enum with OMEGA's memory poles (0.45 ... 0.993; EXTERNAL_DESIGN prior) instead of
                         POLES_T (0.78, 0.91, 0.97): separates the generator from the pole vocabulary
        P1 (957191 delay): with POLES_T and budget 40 every KCD arm was at the mean-prediction level (risk ~2,
        Compact 0.17): the delay family needs memory longer than POLES_T provides.
        Deployed fit on all 64 source packets.
Metrics (EVALUATOR_ONLY, OMEGA units): risk on 24 new packets, pair_risk on 32 exact-alias packets; selected trees,
their depth and generation. ASTRA K2 / EBOF: not run in R007 (documented limitation)."""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.environ.get("OMEGA_V42_REF", r"C:\Users\Home1\NOUS_R005\ref\omega_v42")
FAMILIES = ("markov", "short", "delay", "integrator", "variable", "impossible")
GENS = ("knowledge", "enum", "random")
WIDE_POLES = (0.45, 0.78, 0.91, 0.97, 0.993)            # OMEGA POLES without 0 and 1 (EXTERNAL_DESIGN)


def jobs():
    return [dict(id=f"GC_{f}_{r}", root=r, family=f, cost=3) for f in FAMILIES for r in range(958201, 958209)]


def p1_jobs():
    return [dict(id=f"P1GC_{f}_957191", root=957191, family=f, cost=3) for f in ("delay", "integrator")]


def tree_values(trees, rows, mu, sd):
    import torch
    from kcd import trees as T
    L = T.TreeLift([T.tree_coord(e) for e in trees]); out = []
    for R in rows:
        X = (np.asarray(R, float) - mu) / sd
        out.append(L.episode(X, np.zeros(len(X) - 1, int))[-1])
    return np.array(out)


def select_trees(gen, rows, y, base, mu, sd, rng, om_state, rounds=3, budget=150, k=2, thr=0.02):
    from kcd import trees as T
    ii = rng.permutation(len(rows)); f_, j_ = ii[: int(.75 * len(rows))], ii[int(.75 * len(rows)):]
    chosen, gens, screened = [], {}, set(); d_o = rows[0].shape[1]; Xc = np.zeros((len(rows), 0)); log = []
    for rd in range(rounds):
        ex = [T.sig(e) for e in chosen]
        if gen == "knowledge":
            live = [T.tree_coord(e) for e in chosen]
            cands = [e for e, _ in T.generate("knowledge", d_o, live, budget, rng, 3, ex, None, "all", None, screened)]
        elif gen == "enum":
            cands = [e for e, _ in T.generate("enum", d_o, [], budget, rng, 3, ex, None, "all", None, screened)]
        else:
            cands = [e for e, _ in T.generate("random", d_o, [], budget, rng, 3, ex, None, "all", None, screened)]
        screened.update(T.sig(e) for e in cands)
        if not cands:
            break
        V = tree_values(cands, rows, mu, sd); V = (V - V.mean(0)) / (V.std(0) + 1e-6)
        born = 0
        for _ in range(k):
            X0 = np.c_[base, Xc]; w0 = om_state.ridge(X0[f_], y[f_], .3); b0 = np.mean((X0[j_] @ w0 - y[j_]) ** 2)
            g = np.full(V.shape[1], -np.inf)
            for c in range(V.shape[1]):
                if T.sig(cands[c]) in ex:
                    continue
                X1 = np.c_[X0, V[:, c]]; w1 = om_state.ridge(X1[f_], y[f_], .3); g[c] = 1 - np.mean((X1[j_] @ w1 - y[j_]) ** 2) / b0
            c = int(np.argmax(g))
            if not np.isfinite(g[c]) or g[c] < thr:
                break
            e = cands[c]; chosen.append(e); ex.append(T.sig(e)); Xc = np.c_[Xc, V[:, c]]; born += 1
            par = [p for p in chosen[:-1] if T.sig(p) in T.sig(e) and T.sig(p) != T.sig(e)]
            gens[T.sig(e)] = 1 + max([gens[T.sig(p)] for p in par] or [-1])
            log.append(dict(round=rd, sig=T.sig(e), gain=float(g[c]), depth=T.depth(e), gen=gens[T.sig(e)]))
    return chosen, log


def run(job):
    import importlib
    t0 = time.time()
    g5 = importlib.import_module("scripts_r005.exp_gc"); g5.REF = REF
    out = g5.run(job)                                            # GC-R5 replication on the new root
    om_state, om_world = g5._omega()
    root, fam = job["root"], job["family"]
    ancestry, new, shots, paired, _ = om_world.state_world(root, fam)
    target = new + paired
    y = np.array([a[2][-1] for a in ancestry]); y2 = np.array([a[2][-1] for a in target])
    rows = [om_world.masked_inputs(p) for p in ancestry]; rows2 = [om_world.masked_inputs(p) for p in target]
    Rall = np.vstack(rows); mu, sd = Rall.mean(0), Rall.std(0) + 1e-6
    base = om_state.bias(np.array([r[-1, :4] for r in rows])); base2 = om_state.bias(np.array([r[-1, :4] for r in rows2]))
    D = {}
    from kcd import trees as T
    arms = [(g, T.POLES_T) for g in GENS] + [(g + "_wide", WIDE_POLES) for g in ("knowledge", "enum")]
    for gen, poles in arms:
        rng = np.random.default_rng([root, 31, len(D)])
        keep = T.POLES_T; T.POLES_T = tuple(poles)
        try:
            chosen, log = select_trees(gen.replace("_wide", ""), rows, y, base, mu, sd, rng, om_state)
        finally:
            T.POLES_T = keep
        if chosen:
            V = tree_values(chosen, rows, mu, sd); V2 = tree_values(chosen, rows2, mu, sd)
            m_, s_ = V.mean(0), V.std(0) + 1e-6; X = np.c_[base, (V - m_) / s_]; X2 = np.c_[base2, (V2 - m_) / s_]
        else:
            X, X2 = base, base2
        w = om_state.ridge(X, y, .3); p = X2 @ w
        D["KCD_" + gen] = dict(risk=om_state.mse(p[:24], y2[:24]), pair_risk=om_state.mse(p[24:], y2[24:]), selected=log, poles=list(poles),
                               max_depth=max([x["depth"] for x in log] or [0]), max_gen=max([x["gen"] for x in log] or [0]))
    out["arms"].update(D); out["wall"] = time.time() - t0
    return out
