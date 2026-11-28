"""LUK-INQUIRY-G002 (follow-up after G001's null failure): same units/policies/data as G001; the
decision rule is a two-sided betting e-process on paired squared-error differences
x_t = e0_t - e1_t (mean 0 under the constructed null, a martingale-difference sequence).
Wealth W^+ = prod(1 + l_t x_t / c_t), W^- = prod(1 - l_t x_t / c_t) with predictable c_t = 2 * max_{s<t}|x_s|
(first episode only initialises c), l_t = clip(m/(v+m^2), 0, 0.5) from past mean m and variance v (sign per side).
Decide when either wealth >= 40 (alpha 0.05 two-sided, Ville). Cap 64 episodes (follow-up 32 per region)."""
import json, sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import inquiry_luk as G
from nn_np import F32, seed

THR = 40.0


def eproc(E0, E1, Y, policy, rng, allowed=None, cap=64):
    A, N, _ = E0.shape
    allowed = list(range(A)) if allowed is None else allowed
    xs, wp, wm = [], 1.0, 1.0
    for ep in range(min(N, cap)):
        if policy == "Inquiry":
            a = allowed[int(np.argmax(((E1[allowed, ep] - E0[allowed, ep]) ** 2).sum(-1)))]
        elif policy == "Random":
            a = allowed[int(rng.integers(len(allowed)))]
        else:
            a = allowed[-1]
        x = float(((E0[a, ep] - Y[a, ep]) ** 2).sum() - ((E1[a, ep] - Y[a, ep]) ** 2).sum())
        if xs:
            c = 2 * max(abs(v) for v in xs)
            m = float(np.mean(xs)); v = float(np.var(xs)) if len(xs) > 1 else m * m
            lp = float(np.clip(m / (v + m * m + 1e-12), 0, 0.5)) if m > 0 else 0.0
            lm = float(np.clip(-m / (v + m * m + 1e-12), 0, 0.5)) if m < 0 else 0.0
            z = float(np.clip(x / max(c, 1e-12), -1, 1))
            wp *= 1 + lp * z
            wm *= 1 - lm * z
        xs.append(x)
        if wp >= THR or wm >= THR:
            return {"decision": 1 if wp >= THR else -1, "episodes": ep + 1, "wealth": max(wp, wm)}
    return {"decision": 0, "episodes": len(xs), "wealth": max(wp, wm)}


def unit(job):
    G.run_policy = eproc            # reuse G001 pipeline with the replaced rule
    return G.unit(job)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    pop = G.population()
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(unit, pop))
    json.dump(res, open(sys.argv[1], "w"), indent=1)
