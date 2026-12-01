"""R012 P0 machine checks for RKL-2. python scripts_r012/p0_rkl2.py OUT.json  (seed 981001)"""
import os, sys, json, re, glob, gc
import numpy as np
from scipy.signal import lfilter
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE); sys.path.insert(0, HERE)
from rkl2 import kse as KS
from rkl2.core2 import RKL2, Config2, Library, Ev, impulse_ba, key
res = {}; rng = np.random.default_rng(981001)

# 1. information boundary: Core never imports worlds / evaluator / experiment code
bad = []
for f in glob.glob(os.path.join(CODE, "rkl2", "*.py")):
    for l in open(f, encoding="utf-8"):
        if re.match(r"\s*(from|import)\s+", l) and re.search(r"worlds|scripts_r0|exp_|common1", l):
            bad.append((os.path.basename(f), l.strip()))
res["boundary_core_imports_evaluator"] = bad

# 2-3. KSE evidence and posterior mean == brute force (generic iso/TC + knowledge directions)
def fir(u, L):
    E, T = u.shape; P = np.zeros((E, T, L))
    for j in range(L):
        P[:, j:, j] = u[:, :T - j]
    return P.reshape(E * T, L)
L = 24; errs_ev, errs_w = [], []
for trial in range(6):
    u = lfilter([1], [1, -0.7], rng.normal(size=(2, 50)), axis=1); Phi = fir(u, L)
    wt = np.zeros(L); wt[rng.integers(3, 20)] = 1.0
    y = Phi @ wt + 0.3 * rng.normal(size=len(Phi)); D = np.c_[np.ones(len(y)), rng.normal(size=len(y))]
    H = np.c_[wt, rng.normal(size=(L, 3))]; H /= np.linalg.norm(H, axis=0)
    blk = KS.Blocks(Phi, D, y, np.array_split(np.arange(len(y)), 4))
    f = KS.fit(blk.upto(4), H if trial % 2 else None, KS.GEN_ALL)
    S, q, r2, m, DDi = KS.residualise(blk.upto(4))
    M = np.eye(len(y)) - D @ np.linalg.solve(D.T @ D + 1e-9 * np.eye(2), D.T); Pr, r = M @ Phi, M @ y
    P = np.eye(L) if f["gen"] is None else (lambda R: R @ R.T)(KS.tc_factor(L, f["gen"])[0])
    Sig = f["tau0"] * P + ((H * f["tau"]) @ H.T if trial % 2 else 0)
    C = np.eye(len(y)) + Pr @ Sig @ Pr.T
    lev = -(m / 2) * np.log(r @ np.linalg.solve(C, r) / m) - 0.5 * np.linalg.slogdet(C)[1]
    errs_ev.append(abs(lev - f["logev"])); errs_w.append(float(np.abs(Sig @ Pr.T @ np.linalg.solve(C, r) - f["w"]).max()))
res["kse_logev_vs_bruteforce_maxabs"] = float(max(errs_ev)); res["kse_w_vs_bruteforce_maxabs"] = float(max(errs_w))

# 4. time order: perturbing blocks > b changes neither block-b forward predictions nor forward latent values of blocks <= b
u = lfilter([1], [1, -0.7], rng.normal(size=(4, 50)), axis=1); Phi = fir(u, L); wt = np.zeros(L); wt[7] = 1
y = Phi @ wt + 0.3 * rng.normal(size=len(Phi)); D = np.c_[np.ones(len(y)), rng.normal(size=len(y))]
bidx = np.array_split(np.arange(len(y)), 8); H = np.c_[wt, rng.normal(size=L)]; H /= np.linalg.norm(H, axis=0)
z1 = KS.fwd_values(KS.Blocks(Phi, D, y, bidx), H)
y2 = y.copy(); y2[np.concatenate(bidx[5:])] += 5 * rng.normal(size=sum(len(b) for b in bidx[5:]))
z2 = KS.fwd_values(KS.Blocks(Phi, D, y2, bidx), H)
res["fwd_values_time_order_maxabs_blocks_le4"] = float(np.abs(z1[np.concatenate(bidx[:5])] - z2[np.concatenate(bidx[:5])]).max())
res["fwd_values_later_blocks_changed"] = bool(np.abs(z1[bidx[6]] - z2[bidx[6]]).max() > 1e-6)

# 5. composition closure: impulse(compose) == convolution of impulses
lib = Library(); lib.L = 60
a = lib.add_lti({3: 1.0}, (), status="admitted"); b = lib.add_lti({0: 0.5, 1: -0.2}, (1.2, -0.5), level="structured", status="admitted")
bb, aa = lib.compose(a, b)
res["compose_closure_maxabs"] = float(np.abs(impulse_ba(bb, aa, 60) - np.convolve(lib.impulse(a, 60), lib.impulse(b, 60))[:60]).max())

# 6. evaluator isolation (R011 D11-06 class): forward values live in the training evaluator only
lib = Library(); lib.L = 24; core = RKL2(3, 2, Config2(L=24, sel=False, snap=False, targets=[2], max_feat=1), lib)
O = rng.normal(size=(4, 41, 3)); A = rng.integers(2, size=(4, 40))
O[:, 1:, 2] = 0.8 * np.concatenate([np.zeros((4, 5)), O[:, :35, 0]], 1) + 0.05 * rng.normal(size=(4, 40))
ev = Ev(O, A, 2, lib); core.form(ev); e = core.S[2][0]
fwd_used = key(e) in ev.fwd; viol = 0
del ev; gc.collect()
for t in range(50):
    et = Ev(O, A, 2, lib, use_fwd=True)                    # same shape as training: id() reuse would be silent in R011
    ref = Ev(O, A, 2, lib, use_fwd=False).full(e)
    viol += int(not np.allclose(et.full(e), ref)); del et; gc.collect()
res["eval_isolation_fwd_stored_in_training_ev"] = bool(fwd_used); res["eval_isolation_violations_of_50"] = viol
res["library_holds_no_evaluator_values"] = not any(isinstance(v, np.ndarray) and v.ndim == 2 for M in lib.mods.values() for v in M.values())

# 7. irrelevant directions refused: 20 random-direction fits at n = 400, fraction of nonzero tau
nz = []
for t in range(20):
    u = lfilter([1], [1, -0.7], rng.normal(size=(8, 50)), axis=1); Phi = fir(u, L); wt = np.zeros(L); wt[5] = 1
    y = Phi @ wt + 0.3 * rng.normal(size=len(Phi)); D = np.ones((len(y), 1)); Hr = rng.normal(size=(L, 5)); Hr /= np.linalg.norm(Hr, axis=0)
    f = KS.fit(KS.Blocks(Phi, D, y, [np.arange(len(y))]).upto(1), Hr); nz.append(float(sum(f["share"].values())))
res["random_directions_posterior_energy_share_mean"] = float(np.mean(nz))

# 8. carried library keeps stored knowledge only
lib = Library(); lib.add_lti({2: 1.0}, (), status="admitted"); lib.add_lti({4: 1.0}, (), status="working"); lib.add_lti({5: 1.0}, (), status="candidate")
res["carried_library_size_expected1"] = len(lib.carried().mods)

ok = (not bad and res["kse_logev_vs_bruteforce_maxabs"] < 1e-5 and res["kse_w_vs_bruteforce_maxabs"] < 1e-6 and
      res["fwd_values_time_order_maxabs_blocks_le4"] == 0.0 and res["fwd_values_later_blocks_changed"] and res["compose_closure_maxabs"] < 1e-9
      and res["eval_isolation_fwd_stored_in_training_ev"] and res["eval_isolation_violations_of_50"] == 0 and res["library_holds_no_evaluator_values"]
      and res["random_directions_posterior_energy_share_mean"] < 0.05 and res["carried_library_size_expected1"] == 1)
res["P0"] = "PASS" if ok else "FAIL"
json.dump(res, open(sys.argv[1], "w"), indent=1, default=str); print(json.dumps(res, default=str))
