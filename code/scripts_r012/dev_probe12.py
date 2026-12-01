"""R012 development probe (roots 981011-981019 only; excluded from experiments): parent life -> child life know / fresh."""
import sys, time, json, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from rkl2.core2 import RKL2, Config2, Library, Ev
from worlds12 import Universe, Life, task_set, formation, mechanism_modules
root = int(sys.argv[1]) if len(sys.argv) > 1 else 981011
ns = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "2").split(",")]
uni = Universe(root); print("physics", dict(delta=uni.delta, rho=round(uni.rho, 3), theta=round(uni.theta, 3), p=round(uni.p, 3)))
P = Life(uni, task_set("parent", np.random.default_rng([root, 3])), root * 10 + 1)
O, A, Z = P.collect(16, 0); Ot, At, Zt = P.collect(16, 1)
t = time.process_time(); core = RKL2(7, 3, Config2(targets=[3, 4, 5, 6]))
core.form(Ev(O, A, 3, core.lib)); tp = time.process_time() - t
nm = core.predict_nmse(O, A, Ot, At, [3, 4, 5, 6]); fm = formation(core, Ot, At, Zt)
print("PARENT cpu %.1fs" % tp, {j: round(v, 3) for j, v in nm.items()}, {j: round(v["corr"], 3) for j, v in fm.items()})
for j, fs in core.S.items(): print("  y", j, fs)
for k, M in core.lib.mods.items(): print("  ", k, M["kind"], M["level"], {kk: M[kk] for kk in ("b", "a", "sel", "how", "parents", "gen", "usage") if kk in M and not (kk == "b" and len(M["b"]) > 6)})
print("  mech", mechanism_modules(core.lib, uni))
C = Life(uni, task_set("child", np.random.default_rng([root, 4])), root * 10 + 2)
Oc, Ac, Zc = C.collect(32, 0); Oct, Act, Zct = C.collect(16, 1)
for n in ns:
    for arm in ("know", "fresh"):
        lib = core.lib.carried() if arm == "know" else Library()
        t = time.process_time(); c2 = RKL2(7, 3, Config2(targets=[3, 4, 5, 6]), lib)
        c2.form(Ev(Oc[:n], Ac[:n], 3, lib)); tc = time.process_time() - t
        nm = c2.predict_nmse(Oc[:n], Ac[:n], Oct, Act, [3, 4, 5, 6]); fm = formation(c2, Oct, Act, Zct)
        print("CHILD n=%d %s cpu %.1fs cands %d fits %d" % (n, arm, tc, c2.n_cand, c2.n_fit), {j: round(v, 3) for j, v in nm.items()}, {j: round(v["corr"], 2) for j, v in fm.items()})
        for j, fs in c2.S.items(): print("    y", j, fs, [c2.lib.mods[e[1]].get("how") for e in fs], [c2.lib.mods[e[1]].get("parents") for e in fs])
