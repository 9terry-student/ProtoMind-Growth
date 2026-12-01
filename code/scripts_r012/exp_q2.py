"""R12-Q2 (extension, D12-05): exp Q with minimal-realisation candidates. Same roots, data and targets as Q; arms
snap (Q default), real (snap + Ho-Kalman realisation of order 1..6, state dimension formed from the kernel), nosnap.
Question: can the Core form a NEW state dimension for a kernel outside the human 1-2 pole family (y4 gamma kernel,
true order: 4 repeated poles) and store it compactly instead of an approximate FIR, without false structure elsewhere?"""
import time
import numpy as np
import budget12 as B
from common12 import code_hash, geo
from worlds12 import Universe, Life
from rkl2.core2 import RKL2, Config2, Library, Ev
from exp_q import true_kernels, ROOTS, Y, M

CODE_FILES = ["rkl2/core2.py", "rkl2/kse.py", "rkl2/realize.py", "scripts_r012/exp_q2.py", "scripts_r012/exp_q.py", "scripts_r012/worlds12.py"]


def run(job):
    root = job["root"]; out = dict(id=job["id"], root=root, lives={}, code_sha=code_hash(CODE_FILES))
    uni = Universe(root); r = np.random.default_rng([root, 30]); a, b, c = (int(i) for i in r.permutation(3))
    tasks = [("D", ("x", a)), ("G", ("x", b)), ("S", ("x", c)), ("D", ("x", a))]
    K = true_kernels(uni); out["delta"] = uni.delta
    for variant, lam in (("normal", (0.6, 0.9)), ("slow", (0.95, 0.99))):
        L = Life(uni, tasks, root * 10 + (1 if variant == "normal" else 2), noise=(0.02, 0.02, 0.02, 0.3), lam=lam)
        O, A, Z = L.collect(8, 0); Ot, At, Zt = L.collect(16, 1)
        for n in (2, 8):
            for arm in ("snap", "real", "nosnap"):
                B.STATE["phase"] = f"{variant}_{n}_{arm}"
                t0 = time.process_time()
                core = RKL2(7, M, Config2(targets=list(Y), snap=(arm != "nosnap"), realize=(arm == "real"), check=B.check), Library())
                core.form(Ev(O[:n], A[:n], M, core.lib)); cpu = time.process_time() - t0
                nm = core.predict_nmse(O[:n], A[:n], Ot, At, Y)
                forms = {}
                for j in Y:
                    fl = []
                    for e in core.S.get(j, []):
                        Mm = core.lib.mods[e[1]]; rec = dict(expr=repr(e), how=Mm.get("how"), level=Mm.get("level"), status=Mm.get("status"))
                        if Mm["kind"] == "lti":
                            h = core.lib.impulse(e[1]); k = K[j]
                            rec["corr_true"] = abs(float(h @ k) / (np.linalg.norm(h) * np.linalg.norm(k) + 1e-300)); rec["order"] = len(Mm["a"])
                            rec["peak"] = int(np.argmax(np.abs(h)))
                        fl.append(rec)
                    forms[str(j)] = fl
                out["lives"][f"{variant}_n{n}_{arm}"] = dict(nmse={str(j): nm[j] for j in Y}, nmse_y_geo=geo(nm.values()), forms=forms, cpu_s=cpu)
    out["provenance"] = dict(world="EVALUATOR (worlds12)", kernel_match="EVALUATOR_ONLY", knowledge="CORE_GENERATED")
    return out


def jobs():
    return [dict(id=f"q2_{root}", root=root) for root in ROOTS]
