"""R013 P0 machine checks for RKL-3. python scripts_r013/p0_rkl3.py OUT.json  (seed 984001)"""
import os, sys, json, re, glob
import numpy as np
from scipy.signal import lfilter
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE); sys.path.insert(0, HERE)
from rkl2 import kse as KS2
from rkl3 import kse3 as KS
from rkl3.algebra import factorise, word_ba, word_impulse, deconvolve, log_bf_same, Concepts
from rkl3.schema import Schema
from rkl3.core3 import RKL3, Config3, Library3, consolidate
from rkl2.core2 import Ev, impulse_ba
res = {}; rng = np.random.default_rng(984001)

# 1. information boundary: rkl3 never imports worlds / evaluator / experiment code
bad = []
for f in glob.glob(os.path.join(CODE, "rkl3", "*.py")):
    for l in open(f, encoding="utf-8"):
        if re.match(r"\s*(from|import)\s+", l) and re.search(r"worlds|scripts_r0|exp_|common1|chain13", l):
            bad.append((os.path.basename(f), l.strip()))
res["boundary_core_imports_evaluator"] = bad


def fir(u, L):
    E, T = u.shape; P = np.zeros((E, T, L))
    for j in range(L):
        P[:, j:, j] = u[:, :T - j]
    return P.reshape(E * T, L)


# 2. kse3 with pen=None reproduces rkl2 kse exactly; a large inclusion cost removes every knowledge direction
L = 24; d_ev, d_w, nz_big, nz_none = [], [], [], []
for t in range(6):
    u = lfilter([1], [1, -0.7], rng.normal(size=(2, 50)), axis=1); Phi = fir(u, L); wt = np.zeros(L); wt[rng.integers(3, 20)] = 1.0
    y = Phi @ wt + 0.3 * rng.normal(size=len(Phi)); D = np.c_[np.ones(len(y)), rng.normal(size=len(y))]
    H = np.c_[wt, rng.normal(size=(L, 3))]; H /= np.linalg.norm(H, axis=0); st = KS.Blocks(Phi, D, y, [np.arange(len(y))]).upto(1)
    f2 = KS2.fit(st, H); f3 = KS.fit(st, H); d_ev.append(abs(f2["logev"] - f3["logev"])); d_w.append(float(np.abs(f2["w"] - f3["w"]).max()))
    nz_none.append(int((f3["tau"] > 0).sum())); nz_big.append(int((KS.fit(st, H, pen=np.full(4, 1e6))["tau"] > 0).sum()))
res["kse3_pen_none_equals_kse2_ev"] = float(max(d_ev)); res["kse3_pen_none_equals_kse2_w"] = float(max(d_w))
res["kse3_true_direction_used_without_pen"] = int(min(nz_none)); res["kse3_huge_pen_active_directions"] = int(max(nz_big))

# 3. random directions at small n: inclusion prior lowers chance inclusion (100 fits, n = 64, 30 random directions)
inc0, inc1 = [], []
for t in range(100):
    u = lfilter([1], [1, -0.7], rng.normal(size=(1, 64)), axis=1); Phi = fir(u, L); wt = np.zeros(L); wt[5] = 1
    y = Phi @ wt + 0.5 * rng.normal(size=len(Phi)); D = np.ones((len(y), 1)); Hr = rng.normal(size=(L, 30)); Hr /= np.linalg.norm(Hr, axis=0)
    st = KS.Blocks(Phi, D, y, [np.arange(len(y))]).upto(1)
    inc0.append(int((KS.fit(st, Hr)["tau"] > 0).sum())); inc1.append(int((KS.fit(st, Hr, pen=np.full(30, np.log(29.0)))["tau"] > 0).sum()))
res["random_dirs_included_mean_no_pen"] = float(np.mean(inc0)); res["random_dirs_included_mean_pen_log29"] = float(np.mean(inc1))

# 4. algebra round trip: factorise(word_ba(factors)) reproduces the impulse; deconvolution inverts a known part
errs, derr = [], []
for t in range(30):
    fs = [("delay", int(rng.integers(1, 9))), ("pole", float(rng.uniform(0.3, 0.9))), ("pair", float(rng.uniform(0.6, 0.95)), float(rng.uniform(0.2, 1.2)))]
    if t % 2:
        fs.append(("zero", float(rng.uniform(-0.8, 0.8))))
    b, a = word_ba(fs); h = impulse_ba(b, a, 60); h2 = word_impulse(factorise(b, a), 60)
    errs.append(float(np.abs(h / h[np.argmax(np.abs(h))] - h2 / h2[np.argmax(np.abs(h))]).max()))
    r = deconvolve(h, fs[:2], 60); derr.append(float(np.abs(r[:40] - word_impulse(fs[2:], 60)[:40]).max()))
res["factorise_roundtrip_maxabs"] = float(max(errs)); res["deconvolve_maxabs_first40"] = float(max(derr))

# 5. Bayes-factor sharing test: same estimate -> positive, distant -> negative, delays exact
res["bf_same_pole_positive"] = bool(log_bf_same("pole", np.array([0.8]), np.array([0.01]), np.array([0.805]), np.array([0.01])) > 0)
res["bf_distant_pole_negative"] = bool(log_bf_same("pole", np.array([0.8]), np.array([0.01]), np.array([0.7]), np.array([0.01])) < 0)
res["bf_delay_exact"] = bool(log_bf_same("delay", np.array([12]), None, np.array([12]), None) > 0 and log_bf_same("delay", np.array([12]), None, np.array([13]), None) < 0)

# 6. concepts: monotone revision ids; a Live word follows the active revision after promotion; retired revisions are never proposed
K = Concepts(); c, r0 = K.new("delay", [5], None, 0, "test"); r1 = K.revise(c, [7], None, 1)
res["revision_ids_monotone"] = bool(r1 > r0 and K.c[c]["revs"][r1]["status"] == "hold")
lib = Library3(); lib.K = K; mid = lib._new(dict(kind="lti", b={5: 1.0}, a=(), level="exact", exact=True, status="admitted", word=[(c, r0, 2)]))
K.c[c]["revs"][r0]["status"] = "historical"; K.c[c]["revs"][r1]["status"] = "active"; K.c[c]["active"] = r1; lib.refresh(mid)
res["live_word_follows_active_revision"] = bool(lib.mods[mid]["b"] == {14: 1.0})
K.c[c]["revs"][r0]["status"] = "retired"; sch = Schema(K, [lib.mods[mid]["word"]])
res["retired_revision_never_proposed"] = bool(all(rid != r0 for u, _ in sch.enumerate() for (cc, rid, m) in u))

# 7. end-to-end: one small life forms structure; consolidation runs; carried library holds no evaluator arrays
lib = Library3(); lib.L = 24; core = RKL3(3, 2, Config3(L=24, sel=False, targets=[2], max_feat=1), lib)
O = rng.normal(size=(4, 41, 3)); A = rng.integers(2, size=(4, 40))
O[:, 1:, 2] = 0.8 * np.concatenate([np.zeros((4, 5)), O[:, :35, 0]], 1) + 0.05 * rng.normal(size=(4, 40))
core.form(Ev(O, A, 2, lib)); nxt = core.lib.carried(1.0); rep = consolidate(nxt, 0, core.proposed, core.cfg)
res["e2e_structures"] = [repr(e) for e in core.S.get(2, [])]; res["e2e_n_concepts"] = len(nxt.K.c)
res["library_holds_no_evaluator_values"] = not any(isinstance(v, np.ndarray) and v.ndim == 2 for M in nxt.mods.values() for v in M.values())

ok = (not bad and res["kse3_pen_none_equals_kse2_ev"] == 0.0 and res["kse3_pen_none_equals_kse2_w"] == 0.0 and res["kse3_huge_pen_active_directions"] == 0
      and res["kse3_true_direction_used_without_pen"] >= 1 and res["random_dirs_included_mean_pen_log29"] <= res["random_dirs_included_mean_no_pen"]
      and res["factorise_roundtrip_maxabs"] < 1e-6 and res["deconvolve_maxabs_first40"] < 1e-6 and res["bf_same_pole_positive"] and res["bf_distant_pole_negative"]
      and res["bf_delay_exact"] and res["revision_ids_monotone"] and res["live_word_follows_active_revision"] and res["retired_revision_never_proposed"]
      and len(res["e2e_structures"]) >= 1 and res["library_holds_no_evaluator_values"])
res["P0"] = "PASS" if ok else "FAIL"
json.dump(res, open(sys.argv[1], "w"), indent=1, default=str); print(json.dumps(res, default=str))
