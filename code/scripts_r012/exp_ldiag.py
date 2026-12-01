"""R12-L diagnostic (added after L, D12-07): WHY did carrying the library not help in the natural chains of L when it helped
strongly from a clean parent in K? Re-runs the L 'carry' chains (same roots, data, code path; realisation off) and records,
after every life, the stored library and its EVALUATOR_ONLY quality: each stored LTI operator is matched (impulse |corr|)
against the true physics kernels and all their compositions up to depth 3; selective operators are classified.
Library hygiene = fraction of stored operators that implement some true composition (corr >= 0.95)."""
import itertools, time
import numpy as np
import budget12 as B
from common12 import code_hash, geo
from worlds12 import Universe, Life
from rkl2.core2 import RKL2, Config2, Library, Ev
from exp_l import life_tasks, ROOTS, Y, M, LIVES, N_EP

CODE_FILES = ["rkl2/core2.py", "rkl2/kse.py", "scripts_r012/exp_ldiag.py", "scripts_r012/exp_l.py", "scripts_r012/worlds12.py"]


def truth_bank(uni, L=48):
    K = uni.kernels(L); out = {}
    for d in (1, 2, 3):
        for combo in itertools.product("DRK", repeat=d):
            h = K[combo[0]]
            for c in combo[1:]:
                h = np.convolve(h, K[c])[:L]
            out["".join(combo)] = h / (np.linalg.norm(h) + 1e-300)
    return out


def audit(lib, bank):
    rec = dict(stored_lti=0, match=0, approx=0, structured=0, exact=0, stored_sel=0, latch_like=0, match_names=[])
    for k, Mm in lib.mods.items():
        if Mm.get("status") not in ("admitted", None):
            continue
        if Mm["kind"] == "lti":
            rec["stored_lti"] += 1; rec[Mm["level"]] = rec.get(Mm["level"], 0) + 1
            h = lib.impulse(k); h = h / (np.linalg.norm(h) + 1e-300)
            best = max(bank.items(), key=lambda kv: abs(float(kv[1] @ h)))
            if abs(float(best[1] @ h)) >= 0.95:
                rec["match"] += 1; rec["match_names"].append(best[0])
        else:
            rec["stored_sel"] += 1
            if Mm["kind"] == "sel" and Mm["sel"][2] == 1 and abs(Mm["sel"][0] - 1) < 0.05 and abs(Mm["sel"][1]) < 0.05:
                rec["latch_like"] += 1
    return rec


def run(job):
    root = job["root"]; out = dict(id=job["id"], root=root, lives=[], code_sha=code_hash(CODE_FILES))
    lib = Library(); meta = dict(gate_counts={}); bank = truth_bank(Universe(root))
    for g in range(LIVES):
        B.STATE["phase"] = f"life{g}"
        uni = Universe(root); L = Life(uni, life_tasks(root, g), root * 100 + g)
        O, A, Z = L.collect(N_EP, 0); Ot, At, Zt = L.collect(16, 1)
        start = lib.carried(0.5) if g else Library()
        core = RKL2(7, M, Config2(targets=list(Y), check=B.check, meta=meta), start); core.form(Ev(O, A, M, core.lib), born=g)
        nm = core.predict_nmse(O, A, Ot, At, Y)
        out["lives"].append(dict(life=g, nmse_y_geo=geo(nm.values()), audit_end=audit(core.lib, bank), audit_start=audit(start, bank) if g else None))
        lib = core.lib
        for k, v in core.gate_use.items():
            meta["gate_counts"][k] = meta["gate_counts"].get(k, 0.0) + v
    out["provenance"] = dict(audit="EVALUATOR_ONLY (true kernels)", knowledge="CORE_GENERATED")
    return out


def jobs():
    return [dict(id=f"ld_{root}", root=root) for root in ROOTS]
