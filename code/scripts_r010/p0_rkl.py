"""R010 P0 machine checks for the RKL-0 core. Writes registry_r010/P0_RKL_R010.json.
 1 parity: RKL-0 with M2/M3 off reproduces CPS-0 (R009 core0) structures and NMSE on CompWorld8 (roots 975001-975002)
 2 information boundary: rkl/ imports no world / evaluator module
 3 evaluator identities: kern lag == shift; lat node == latent.latent_values
 4 distillation recovers known kernels (lag 4, box 6, leak 0.9, damped oscillation rho 0.9 theta 0.8)"""
import os, sys, json, re, glob
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); sys.path.insert(0, CODE); sys.path.insert(0, HERE)
import numpy as np
from scipy.signal import lfilter
from common10 import episodes
res = {}
# 2 boundary
bad = []
for f in glob.glob(os.path.join(CODE, "rkl", "*.py")):
    s = open(f, encoding="utf-8").read()
    for m in re.finditer(r"^\s*(?:from|import)\s+([\w.]+)", s, re.M):
        if re.search(r"worlds|kcg|kcd|loom0|scripts_", m.group(1)):
            bad.append((os.path.basename(f), m.group(1)))
res["boundary"] = dict(ok=not bad, bad=bad)
# 4 distillation
from rkl import distill as DST
H = DST.H; imp = lambda b, a: lfilter(b, a, np.r_[1.0, np.zeros(H - 1)])
th, rho = 0.8, 0.9
tests = {"lag4": imp([0, 0, 0, 0, 1], [1]), "box6": imp(np.ones(6), [1]), "leak0.9": imp([1], [1, -0.9]),
         "osc": imp([1], [1, -2 * rho * np.cos(th), rho ** 2])}
d4 = {}
for name, kap in tests.items():
    cb = DST.class_best(kap)
    best = min(cb.items(), key=lambda kv: kv[1][2] / (kap ** 2).sum() + 1e-6 * (kv[0][0] + kv[0][1]))
    d4[name] = dict(cls=list(best[0]), b={str(k): round(float(v), 3) for k, v in best[1][0].items()}, a=[round(float(x), 3) for x in best[1][1]],
                    rel_sse=float(best[1][2] / (kap ** 2).sum()))
ok4 = all(v["rel_sse"] < 1e-6 for v in d4.values())
res["distill_recovery"] = dict(ok=ok4, detail=d4)
# 3 evaluator identities
from rkl.expr import Evaluator, Registry, BANK
from rkl import latent as LAT
rng = np.random.default_rng(975003)
O = rng.normal(size=(5, 31, 3)); A = rng.integers(0, 2, size=(5, 30)); reg = Registry()
kid = reg.add_kern({3: 1.0}, ()); ev = Evaluator(O, A, 2, reg)
lagv = ev(("kern", kid, ("ch", 1))); ref = np.zeros((5, 30)); ref[:, 3:] = O[:, :27, 1]
W = rng.normal(size=(2, len(BANK))); srcs = [("ch", 0), ("prod", ("ch", 1), ("ch", 2))]
reg.lat["zt"] = dict(sources=srcs, W=W, mu=np.zeros_like(W), sd=np.ones_like(W))
blocks = [ev.filtered(s).reshape(len(BANK), -1).T for s in srcs]
_, z = LAT.latent_values(blocks, [0, 1], W, np.ones(150))
res["evaluator"] = dict(ok=bool(np.allclose(lagv, ref) and np.allclose(ev.col(("lat", "zt")), z)))
# 1 parity
from cps.core0 import CPS0, Config as C0, Evaluator as E0
from rkl.core import RKL, Config as C1
from kcg.worlds8 import CompWorld8
par = []
for world, root in (("comp8", 975001), ("comp8h", 975002)):
    r = np.random.default_rng(root); Wd = CompWorld8(r, hidden=world == "comp8h")
    O, A = episodes(Wd, r, 64); Ot, At = episodes(Wd, r, 32)
    base = dict(grammar="generic", objective="per_target", poles=(0.5, 0.75, 0.9, 0.97), refine=True, swap=True, vocab=True, seed=root)
    c0 = CPS0(8, 4, C0(**base)).form(E0(O, A, 4), born=64)
    c1 = RKL(8, 4, C1(latent=False, seed=root)).form(Evaluator(O, A, 4, Registry()), born=64)
    s0 = {j: [repr(e) for e in v] for j, v in c0.S.items()}; s1 = {j: [repr(e) for e in v] for j, v in c1.S.items()}
    n0 = c0.predict_nmse(E0(O, A, 4), E0(Ot, At, 4), range(8)); n1 = c1.predict_nmse(Evaluator(O, A, 4, Registry()), Evaluator(Ot, At, 4, Registry()), range(8))
    par.append(dict(world=world, root=root, same_structures=s0 == s1, max_nmse_diff=float(max(abs(n0[j] - n1[j]) for j in range(8))),
                    cand_evals=[int(c0.n_cand_evals), int(c1.n_cand_evals)]))
res["parity"] = dict(ok=all(p["same_structures"] and p["max_nmse_diff"] < 1e-6 for p in par), detail=par)
res["all_ok"] = all(v["ok"] for v in res.values() if isinstance(v, dict))
os.makedirs(os.path.join(os.path.dirname(CODE), "registry_r010"), exist_ok=True)
json.dump(res, open(os.path.join(os.path.dirname(CODE), "registry_r010", "P0_RKL_R010.json"), "w"), indent=1)
print(json.dumps({k: (v["ok"] if isinstance(v, dict) else v) for k, v in res.items()}), json.dumps(par))
print(json.dumps(d4))
