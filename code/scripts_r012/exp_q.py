"""R12-Q: when does storage-aware MDL quantise a representation into exact / structured knowledge, and when does it keep
an approximate one? (R012 directive sec. 6: exact structure is NOT assumed to be always better.)

Roots 981201-981212 (one universe each). One life per (root, variant, n) with 4 targets of known kernel class:
  y3  D(x_a)              exact pure delay                         -> expected: exact delay
  y4  G(x_b)              smooth gamma kernel (t^3 e^{-t/3}, outside the 1-2 pole rational family) -> expected: NOT exact
  y5  S(x_c) = leak(0.5) . D   exact structured (delay + 1 pole)  -> expected: structured rational with the delay
  y6  D(x_a), process noise 0.3 (15x)                              -> exact only if identified
Variants: normal drivers (lambda in [0.6, 0.9]) / slow drivers (lambda in [0.95, 0.99], near-collinear lags: hard to identify).
n in {2, 8} episodes. Arms: snap (RKL-2 default) / nosnap (latents only). Empty library (quantisation from experience alone).
EVALUATOR_ONLY scoring of the admitted forms: level (exact / structured / approx / working), impulse corr with the true
kernel, false exact snaps (exact delay admitted for y4), NMSE."""
import time
import numpy as np
import budget12 as B
from common12 import code_hash, geo
from worlds12 import Universe, Life
from rkl2.core2 import RKL2, Config2, Library, Ev
from scipy.signal import lfilter

ROOTS = list(range(981201, 981213)); Y = (3, 4, 5, 6); M = 3
CODE_FILES = ["rkl2/core2.py", "rkl2/kse.py", "scripts_r012/exp_q.py", "scripts_r012/worlds12.py"]


def true_kernels(uni, L=48):
    x = np.zeros(L); x[0] = 1.0; d = np.zeros(L); d[uni.delta] = 1.0
    g = np.arange(48.0) ** 3 * np.exp(-np.arange(48.0) / 3.0); g /= g.sum()
    return {3: d, 4: g, 5: lfilter([0.5], [1.0, -0.5], d), 6: d}


def run(job):
    root = job["root"]; out = dict(id=job["id"], root=root, lives={}, code_sha=code_hash(CODE_FILES))
    uni = Universe(root); r = np.random.default_rng([root, 30]); a, b, c = (int(i) for i in r.permutation(3))
    tasks = [("D", ("x", a)), ("G", ("x", b)), ("S", ("x", c)), ("D", ("x", a))]
    K = true_kernels(uni); out["delta"] = uni.delta
    for variant, lam in (("normal", (0.6, 0.9)), ("slow", (0.95, 0.99))):
        L = Life(uni, tasks, root * 10 + (1 if variant == "normal" else 2), noise=(0.02, 0.02, 0.02, 0.3), lam=lam)
        O, A, Z = L.collect(8, 0); Ot, At, Zt = L.collect(16, 1)
        for n in (2, 8):
            for arm in ("snap", "nosnap"):
                B.STATE["phase"] = f"{variant}_{n}_{arm}"
                t0 = time.process_time(); core = RKL2(7, M, Config2(targets=list(Y), snap=(arm == "snap"), check=B.check), Library())
                core.form(Ev(O[:n], A[:n], M, core.lib)); cpu = time.process_time() - t0
                nm = core.predict_nmse(O[:n], A[:n], Ot, At, Y)
                forms = {}
                for j in Y:
                    fl = []
                    for e in core.S.get(j, []):
                        Mm = core.lib.mods[e[1]]; rec = dict(expr=repr(e), how=Mm.get("how"), level=Mm.get("level"), status=Mm.get("status"))
                        if Mm["kind"] == "lti":
                            h = core.lib.impulse(e[1]); k = K[j]
                            rec["corr_true"] = abs(float(h @ k) / (np.linalg.norm(h) * np.linalg.norm(k) + 1e-300))
                            rec["peak"] = int(np.argmax(np.abs(h)))
                        fl.append(rec)
                    forms[str(j)] = fl
                out["lives"][f"{variant}_n{n}_{arm}"] = dict(nmse={str(j): nm[j] for j in Y}, nmse_y_geo=geo(nm.values()), forms=forms, cpu_s=cpu)
    out["provenance"] = dict(world="EVALUATOR (worlds12)", kernel_match="EVALUATOR_ONLY", knowledge="CORE_GENERATED")
    return out


def jobs():
    return [dict(id=f"q_{root}", root=root) for root in ROOTS]
