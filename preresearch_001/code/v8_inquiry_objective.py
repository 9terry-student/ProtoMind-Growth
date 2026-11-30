"""V8 (rev1). What should inquiry maximize? Closed-form linear-Gaussian check.

Parameters theta ~ N(0, Sigma0), observation y = x^T theta + e, e ~ N(0, s2).
For Gaussian models the posterior covariance does not depend on y, so the expected squared
prediction error of every design is exact (no sampling needed).

V8a  Identification vs prediction (R008 E4b: K2 inquiry raised mode identification but worsened
     query MSE). u = latent-mode direction; Q_now = current queries (weak u component);
     Q_fut = queries of a later task (strong u component).
     Greedy designs (budget 10, 16 candidates, 4 of them mode-discriminating):
       ID         maximise variance reduction of u^T theta
       EPIG_now   maximise variance reduction on Q_now (V-optimal / expected predictive info)
       EPIG_fut   Q_now + Q_fut (anticipated future queries)
       MIX_l      EPIG_now + l * ID  (R008 R9-G proposal), l in {0.5, 2}
       RANDOM     uniform candidate choice (mean of 50 draws)
V8b  Who chose the data (R008 H8-3, self vs yoked). Learner K has knowledge (small prior variance
     on 4 directions), learner N has none. Each consumes its own and the other's design.
     For a likelihood-based learner the design is ignorable given the data, so a self-selection
     advantage can only come from the two learners' priors differing.

Exploratory, numpy, seeds 971301-971320.
"""
import numpy as np
from common import lower_priority, tci, label, save

lower_priority()
D, S2, BUDGET = 8, 0.5, 10


def post_cov(S0, X):
    if len(X) == 0:
        return S0
    X = np.asarray(X)
    return np.linalg.inv(np.linalg.inv(S0) + X.T @ X / S2)


def gain(S, x, targets):
    Sx = S @ x
    return float(((targets @ Sx) ** 2).sum() / (S2 + x @ Sx))


def greedy(S0, C, targets):
    S, chosen = S0.copy(), []
    for _ in range(BUDGET):
        g = [gain(S, x, targets) for x in C]
        x = C[int(np.argmax(g))]
        chosen.append(x)
        Sx = S @ x
        S = S - np.outer(Sx, Sx) / (S2 + x @ Sx)
    return chosen


def risk(S, Q):
    return float(np.mean([q @ S @ q for q in Q]))


def instance(seed):
    rng = np.random.default_rng(seed)
    B = np.linalg.qr(rng.normal(size=(D, D)))[0]
    u = B[:, 0]
    Qnow = np.array([B[:, 1:5] @ rng.normal(size=4) + 0.15 * u for _ in range(4)])
    Qfut = np.array([1.5 * u + 0.5 * B[:, 5:] @ rng.normal(size=3) for _ in range(4)])
    disc = np.array([1.6 * u + 0.2 * rng.normal(size=D) for _ in range(4)])
    rand = rng.normal(size=(12, D))
    C = np.vstack([disc, rand])
    return rng, B, u, Qnow, Qfut, C


def v8a(seed):
    rng, B, u, Qnow, Qfut, C = instance(seed)
    S0 = np.eye(D)
    designs = {"ID": greedy(S0, C, u[None, :]), "EPIG_now": greedy(S0, C, Qnow),
               "EPIG_fut": greedy(S0, C, np.vstack([Qnow, Qfut])),
               "MIX_0.5": greedy(S0, C, np.vstack([Qnow, np.sqrt(0.5) * u[None, :]])),
               "MIX_2": greedy(S0, C, np.vstack([Qnow, np.sqrt(2.0) * u[None, :]]))}
    out = {}
    for k, X in designs.items():
        S = post_cov(S0, X)
        out[k] = {"risk_now": risk(S, Qnow), "risk_fut": risk(S, Qfut), "var_mode": float(u @ S @ u),
                  "n_disc": int(sum(any(np.allclose(x, d) for d in C[:4]) for x in X))}
    rr = []
    for _ in range(50):
        X = C[rng.integers(0, len(C), BUDGET)]
        S = post_cov(S0, X)
        rr.append((risk(S, Qnow), risk(S, Qfut), float(u @ S @ u)))
    rr = np.array(rr).mean(0)
    out["RANDOM"] = {"risk_now": float(rr[0]), "risk_fut": float(rr[1]), "var_mode": float(rr[2])}
    for k in out:
        out[k]["risk_total"] = out[k]["risk_now"] + out[k]["risk_fut"]
    return out


def v8b(seed):
    rng, B, u, Qnow, Qfut, C = instance(seed)
    SN = np.eye(D)
    SK = B @ np.diag([1, 0.05, 0.05, 0.05, 0.05, 1, 1, 1]) @ B.T     # K already knows Q_now directions
    Q = np.vstack([Qnow, Qfut])
    dN, dK = greedy(SN, C, Q), greedy(SK, C, Q)
    return {"K_own": risk(post_cov(SK, dK), Q), "K_on_N_design": risk(post_cov(SK, dN), Q),
            "N_own": risk(post_cov(SN, dN), Q), "N_on_K_design": risk(post_cov(SN, dK), Q),
            "K_replay_own_design": risk(post_cov(SK, list(dK)), Q)}


if __name__ == "__main__":
    A = [v8a(971301 + i) for i in range(20)]
    arms = list(A[0].keys())
    summ = {a: {m: float(np.median([r[a][m] for r in A])) for m in ("risk_now", "risk_fut", "var_mode", "risk_total")} for a in arms}
    comps = {}
    for a, b, m in (("ID", "EPIG_now", "risk_now"), ("ID", "EPIG_now", "var_mode"), ("EPIG_fut", "EPIG_now", "risk_fut"),
                    ("EPIG_fut", "EPIG_now", "risk_now"), ("EPIG_fut", "EPIG_now", "risk_total"), ("EPIG_fut", "ID", "risk_total"),
                    ("MIX_0.5", "EPIG_fut", "risk_total"), ("MIX_2", "EPIG_fut", "risk_total"), ("EPIG_now", "RANDOM", "risk_now"),
                    ("ID", "RANDOM", "risk_now")):
        c = tci([np.log(r[a][m] / r[b][m]) for r in A]); c["label"] = label(c); comps[f"{a}/{b}:{m}"] = c
    Bres = [v8b(971301 + i) for i in range(20)]
    compsB = {}
    for a, b in (("K_on_N_design", "K_own"), ("N_on_K_design", "N_own"), ("K_replay_own_design", "K_own")):
        c = tci([np.log(r[a] / r[b]) for r in Bres]); c["label"] = label(c) if c["ratio"] != 1 else "IDENTICAL"; compsB[f"{a}/{b}"] = c
    res = {"V8a": {"median": summ, "comparisons": comps, "n_disc_median": {a: float(np.median([r[a].get("n_disc", -1) for r in A])) for a in arms}, "rows": A},
           "V8b": {"comparisons": compsB, "rows": Bres}}
    for k, v in summ.items():
        print(k, {m: round(x, 4) for m, x in v.items()})
    for k, v in {**comps, **compsB}.items():
        print(k, round(v["ratio"], 3), round(v["lo"], 3), round(v["hi"], 3), v["wins"], v["label"])
    print("sha", save("V8_INQUIRY_OBJECTIVE_RESULTS.json", res))
