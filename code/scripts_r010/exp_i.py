"""R10-I: identity and role of knowledge when the representation is re-learned (research question Q6).
TempWorld10 roots 975211-975215 (A/B roots), 64 episodes split into halves H1 (even episodes) and H2 (odd episodes);
an RKL-0 life is formed independently on each half, for arm rkl (distillation on) and rkl_nod (latents stay continuous).
Per target j, the knowledge element admitted through the representation path in H1 is compared with H2's:
  signature identity  |corr| of the two elements' values on the Core's own 64 episodes (no evaluator data)
  role preservation   code-length gain of H1's element when it REPLACES H2's element in H2's design, relative to H2's own
                      element (evaluated on H2 data; readout refit) -> 1.0 = role fully preserved
  operator identity   for distilled kernels: relative L2 distance of the two kernels' impulse responses (48 taps)
Core-side quantities only (own data); formation against hidden quantities is not used here."""
import time
import numpy as np
from scipy.signal import lfilter
import budget10 as B
from common10 import code_hash
from worlds10 import make_world, collect_with_state
from rkl.core import RKL, Config
from rkl.expr import Evaluator, Registry, key, subexprs, uses
from cps.core0 import Target


def rep_elements(core):
    """target -> admitted elements that came from the representation path (latent / distilled)."""
    out = {}
    for j, fs in core.S.items():
        for f in fs:
            if uses(f, "lat") or uses(f, "kern"):
                out.setdefault(j, []).append(f)
    return out


def impulse(reg, kid, H=48):
    b, a = reg.kern_filter(kid); d = np.zeros(H); d[0] = 1.0
    return lfilter(b, a, d)


def run(job):
    root, arm = job["root"], job["arm"]
    rng = np.random.default_rng(root); W = make_world("tw", rng)
    O, A, S = collect_with_state(W, rng, 64)
    halves = [np.arange(0, 64, 2), np.arange(1, 64, 2)]
    cores, regs = [], []
    for h in halves:
        reg = Registry()
        c = RKL(W.d_o, W.m, Config(seed=root, distill=(arm == "rkl"), check=B.check), reg).form(Evaluator(O[h], A[h], W.m, reg), born=32)
        cores.append(c); regs.append(reg)
    res = []
    # evaluate both cores' elements on all 64 episodes: share one registry view per core
    evs = [Evaluator(O, A, W.m, regs[0]), Evaluator(O, A, W.m, regs[1])]
    ev2 = Evaluator(O[halves[1]], A[halves[1]], W.m, regs[1])
    e1s, e2s = rep_elements(cores[0]), rep_elements(cores[1])
    for j in sorted(set(e1s) & set(e2s)):
        for f1 in e1s[j]:
            v1 = evs[0].col(f1)
            best = max(e2s[j], key=lambda f2: abs(np.corrcoef(v1, evs[1].col(f2))[0, 1]))
            corr = float(abs(np.corrcoef(v1, evs[1].col(best))[0, 1]))
            # role: in H2's design for target j, replace `best` by f1 (values of f1 computed with H1's registry on H2 data)
            ev1_on2 = Evaluator(O[halves[1]], A[halves[1]], W.m, regs[0])
            y = cores[1]._y(ev2, j); base = cores[1]._base(ev2, j)
            others = [ev2.col(x) for x in cores[1].S[j] if key(x) != key(best)]
            t = Target(y, base + others)
            g_own = float(t.gains(ev2.col(best)[:, None])[0]); g_swap = float(t.gains(ev1_on2.col(f1)[:, None])[0])
            row = dict(target=j, e1=repr(f1), e2=repr(best), sig_corr=corr, gain_own=g_own, gain_swapped=g_swap,
                       role_ratio=g_swap / g_own if g_own > 0 else None, kind="latent" if uses(f1, "lat") else "operator")
            k1 = [x[1] for x in [f1] + subexprs(f1) if x[0] == "kern"]; k2 = [x[1] for x in [best] + subexprs(best) if x[0] == "kern"]
            if k1 and k2:
                i1, i2 = impulse(regs[0], k1[0]), impulse(regs[1], k2[0])
                row["kernel_rel_l2"] = float(min(np.linalg.norm(i1 - i2), np.linalg.norm(i1 + i2)) / max(np.linalg.norm(i1), 1e-12))
                row["same_operator_id"] = k1[0] == k2[0]
            res.append(row)
    return dict(id=job["id"], root=root, arm=arm, pairs=res, n_rep=[sum(len(v) for v in e1s.values()), sum(len(v) for v in e2s.values())],
                code_sha=code_hash(["rkl/core.py", "scripts_r010/exp_i.py"]))


def jobs():
    return [dict(id=f"i_{arm}_{975211 + i}", root=975211 + i, arm=arm, cap_s=900) for i in range(5) for arm in ("rkl", "rkl_nod")]
