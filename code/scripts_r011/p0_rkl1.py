"""R011 P0 machine checks for RKL-1. python scripts_r011/p0_rkl1.py OUT.json"""
import os, sys, json, re, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE); sys.path.insert(0, HERE)
from rkl1.expr1 import Library, Ev, sel_run, impulse, apply_filter, BANK0, episode_ev, key
from rkl1 import preq as PQ
from rkl1 import distill1 as DS

res = {}
rng = np.random.default_rng(978001)

# 1. incremental prequential column gains == brute force refits
n, p, m = 400, 4, 6
D = np.c_[np.ones(n), rng.normal(size=(n, p - 1))]; y = D @ rng.normal(size=p) + rng.normal(size=n); C = rng.normal(size=(n, m)); C[:, 0] += y
S = PQ.Splits(PQ.episode_blocks(8, 50, 8), PQ.forward_splits(8))
g, sseD = PQ.col_gains(D, y, S, C)
bf = []
for k in range(m):
    bf.append(PQ.code_gain(PQ.design_sse(D, y, S), PQ.design_sse(np.c_[D, C[:, k]], y, S), S.Nv))
res["preq_col_gain_vs_bruteforce_maxabs"] = float(np.max(np.abs(np.array(bf) - g)))
res["preq_sseD_vs_bruteforce"] = float(abs(sseD - PQ.design_sse(D, y, S)))

# 2. selective recurrences: latch, reset-count, sign toggle, integrator against explicit loops
E, T = 3, 30
x = rng.normal(size=(E, T)); gte = (rng.random((E, T)) < 0.3).astype(float)
out = sel_run(x, gte, [(1, 0, 1), (1, 0, 0), (1, -1, 0), (1, 1, 0)])
ref = np.zeros((4, E, T))
for e in range(E):
    L = N = s = I = 0.0
    for t in range(T):
        L = x[e, t] if gte[e, t] else L
        N = 1.0 if gte[e, t] else N + 1.0
        s = (-s if gte[e, t] else s) + (1.0 if t == 0 else 0.0) * x[e, t] * 0 + 0.0
        I = I + x[e, t]
        ref[0, e, t], ref[1, e, t], ref[3, e, t] = L, N * x[e, t] if False else None or 0, I
ref1 = np.zeros((E, T))
for e in range(E):
    m_ = 0.0
    for t in range(T):
        m_ = (0.0 if gte[e, t] else 1.0) * m_ + x[e, t]; ref1[e, t] = m_
res["sel_latch_maxabs"] = float(np.abs(out[0] - ref[0]).max())
res["sel_resetsum_maxabs"] = float(np.abs(out[1] - ref1).max())
res["sel_integrator_maxabs"] = float(np.abs(out[3] - np.cumsum(x, 1)).max())
st = np.zeros((E, T)); st[:, 0] = 1.0
tog = sel_run(st, gte, [(1, -1, 0)])[0]; reft = np.zeros((E, T))
for e in range(E):
    s = 0.0
    for t in range(T):
        s = (-s if gte[e, t] else s) + st[e, t]; reft[e, t] = s
res["sel_toggle_maxabs"] = float(np.abs(tog - reft).max())

# 3. kernel composition: impulse(k o f) == conv(impulse(k), impulse(f))
lib = Library(); k = lib.add_kern({3: 1.0, 5: -0.5}, (0.6,)); k2 = lib.add_kern({1: 1.0}, (1.2, -0.5))
errs = []
for f in [("lag", 4), ("exp", 0.85), ("kern", k2)]:
    c = lib.compose(k, f); h = impulse(("kern", c), lib, 80)
    ref = np.convolve(impulse(("kern", k), lib, 80), impulse(f, lib, 80))[:80]
    errs.append(float(np.abs(h - ref).max()))
res["compose_impulse_maxabs"] = max(errs)

# 4. packet readout: last-step readout equals full[:, -1]; start = onset of the mask
X = rng.normal(size=(5, 12, 3)); M = np.zeros((5, 12));
for i, L in enumerate([12, 8, 5, 10, 3]):
    M[i, 12 - L:] = 1; X[i, :12 - L] = 0
ev = Ev(X, None, 0, Library(), mask=M, readout="last")
res["packet_readout_ok"] = bool(np.allclose(ev.col(("ch", 1)), X[:, -1, 1]))
stv = ev.full(("start",)); res["packet_start_ok"] = bool(all(stv[i].sum() == 1 and stv[i, 12 - L] == 1 for i, L in enumerate([12, 8, 5, 10, 3])))
first = ev.col(("sel", Library().add_sel(1, 0, 1), ("ch", 0), ("start",))) if False else None
lib2 = Library(); sid = lib2.add_sel(1, 0, 1); ev2 = Ev(X, None, 0, lib2, mask=M, readout="last")
res["packet_first_via_latch_ok"] = bool(np.allclose(ev2.col(("sel", sid, ("ch", 0), ("start",))), [X[i, 12 - L, 0] for i, L in enumerate([12, 8, 5, 10, 3])]))

# 5. latent growth: K=1 forward gain == brute force with selection inside each split (toy)
E, T = 8, 40; O = rng.normal(size=(E, T + 1, 2)); A = rng.integers(0, 2, (E, T))
lib3 = Library(); ev3 = episode_ev(O, A, 2, lib3)
z = apply_filter(O[:, :-1, 0], ("lag", 12), lib3)
ev3.Y = ev3.Y.copy(); ev3.Y[:, :, 1] = 0.8 * z + 0.1 * rng.normal(size=(E, T))
y = ev3.ro(ev3.Y[:, :, 1]); Dm = np.c_[np.ones(E * T), ev3.col(("ch", 1))]
descs = [("L", ("ch", 0), tuple(BANK0)), ("L", ("ch", 1), tuple(BANK0))]
S3 = PQ.Splits(PQ.episode_blocks(E, T, 8), PQ.forward_splits(8))
lat = PQ.grow_latent(ev3, y, Dm, descs, [None], S3, Ks=(1,), lam_frac=0.01)
sse = 0.0
for tr, te in S3.splits:
    rows = np.concatenate([S3.bidx[b] for b in tr]); ix = S3.bidx[te]
    beta = np.linalg.lstsq(Dm[rows], y[rows], rcond=None)[0]; r = y[rows] - Dm[rows] @ beta
    best = None
    for d in descs:
        Xb = ev3.block(d)[rows]; Mx = Xb.T @ Xb; Mx = Mx + np.diag(0.01 * np.diag(Mx) + 1e-9 * np.diag(Mx).mean() + 1e-12)
        sc = (Xb.T @ r) @ np.linalg.solve(Mx, Xb.T @ r)
        if best is None or sc > best[0]:
            best = (sc, d, np.linalg.solve(Mx, Xb.T @ r))
    e = y[ix] - Dm[ix] @ beta - ev3.block(best[1])[ix] @ best[2]; sse += float(e @ e)
G_bf = PQ.code_gain(lat["sseD"], sse, S3.Nv) - lat["idx_cost"]
res["latent_K1_gain_vs_bruteforce_rel"] = float(abs(G_bf - lat["G"]) / abs(G_bf))
res["latent_lag12_beyond_bank_G"] = float(lat["G"])

# 6. distillation recovers a long lag from a knowledge-generated basis: lift with library lag-9 composed with lag 4
lib4 = Library(); k9 = lib4.add_kern({9: 1.0}, ()); lib4.kern[k9]["status"] = "admitted"
F = list(BANK0) + [("kern", k9), ("kern", lib4.compose(k9, ("lag", 4)))]
W = np.zeros(len(F)); W[-1] = 1.3
cs, kappa = DS.lti_candidates(lib4, ("L", ("ch", 0), tuple(F)), W, None, 400, None)
rat = [c for c in cs if c["kind"] == "new_operator" and c["cls"] == (0, 1)]
res["distill_lag13_tap"] = int(list(rat[0]["b"].keys())[0]) if rat else -1
res["distill_lag13_beyond_base_relsse"] = DS.base_reachable(impulse(("kern", lib4.compose(k9, ("lag", 4))), lib4, DS.H))

# 7. information boundary: Core modules import no world / evaluator code
bad = []
for f in glob.glob(os.path.join(CODE, "rkl1", "*.py")):
    s = open(f, encoding="utf-8").read()
    if re.search(r"^\s*(from|import)\s+\S*(worlds|scripts_r0|exp_)", s, re.M) or re.search(r"functional_formation|collect_with_state|\.hidden\(", s):
        bad.append(os.path.basename(f))
res["core_imports_evaluator"] = bad

res["tolerance_note"] = "preq / latent tolerances cover the ridge parameterisation (1e-9 s on the bordered column, relative 1e-6 ridge on designs) vs lstsq brute force"
checks = {"preq_col": res["preq_col_gain_vs_bruteforce_maxabs"] < 1e-3, "preq_sse": res["preq_sseD_vs_bruteforce"] < 1e-6,
          "sel_latch": res["sel_latch_maxabs"] < 1e-12, "sel_reset": res["sel_resetsum_maxabs"] < 1e-12,
          "sel_int": res["sel_integrator_maxabs"] < 1e-9, "sel_toggle": res["sel_toggle_maxabs"] < 1e-12,
          "compose": res["compose_impulse_maxabs"] < 1e-9, "packet_readout": res["packet_readout_ok"], "packet_start": res["packet_start_ok"],
          "packet_first": res["packet_first_via_latch_ok"], "latent_bf": res["latent_K1_gain_vs_bruteforce_rel"] < 1e-4,
          "distill_lag13": res["distill_lag13_tap"] == 13, "beyond_base": res["distill_lag13_beyond_base_relsse"] > 0.1,
          "boundary": not bad}
res["checks"] = checks; res["verdict"] = "PASS" if all(checks.values()) else "FAIL"
json.dump(res, open(sys.argv[1], "w"), indent=1, default=float)
print(res["verdict"], {k: v for k, v in checks.items() if not v})
