"""RKL-0 expressions, created operators and latent channels (CORE module: never imports worlds/evaluators).
Nodes:
  ("ch", i) ("act", b)          observation channel / action indicator at t                    HUMAN_SPECIFIED_PRIOR
  ("prod", e1, e2) ("leak", p, e) primitive operators (as CPS-0)                                HUMAN_SPECIFIED_PRIOR
  ("kern", kid, e)              created rational kernel operator  y_t = sum_d b_d e_{t-d} + a1 y_{t-1} + a2 y_{t-2}
                                (registered in Registry.kern; CORE_GENERATED when distilled from a latent;
                                 HUMAN_SPECIFIED_PRIOR when it is one of the human temporal primitives lag/win)
  ("lat", lid)                  continuous latent channel z_t = sum_{s,f} W[s,f] (h_f * s)_t (Registry.lat), CORE_GENERATED
Evaluation is causal within each episode (arrays (E, T))."""
import numpy as np
from scipy.signal import lfilter

BANK = [("lag", k) for k in range(8)] + [("exp", p) for p in (0.7, 0.85, 0.93, 0.97)]   # lift filter bank (HSP)


def key(e):
    t = e[0]
    if t in ("ch", "act", "lat", "glat"):
        return e
    if t == "prod":
        return ("prod",) + tuple(sorted([key(e[1]), key(e[2])], key=repr))
    if t == "leak":
        return ("leak", round(float(e[1]), 3), key(e[2]))
    if t == "kern":
        return ("kern", e[1], key(e[2]))
    raise ValueError(e)


def children(e):
    t = e[0]
    if t in ("ch", "act", "lat", "glat"):
        return []
    if t == "prod":
        return [e[1], e[2]]
    return [e[2]]


def depth(e):
    c = children(e)
    return 0 if not c else 1 + max(depth(x) for x in c)


def size(e):
    c = children(e)
    return 0 if not c else 1 + sum(size(x) for x in c)


def subexprs(e):
    c = children(e)
    return [] if not c else [e] + [s for x in c for s in subexprs(x)]


def leaves(e):
    c = children(e)
    return [e] if not c else [l for x in c for l in leaves(x)]


def has_act(e):
    return any(l[0] == "act" for l in leaves(e))


def uses(e, kind):
    return e[0] == kind or any(uses(x, kind) for x in children(e))


def apply_filter(s, f):
    """filter bank element f on (E, T) array s (causal, zero initial state)."""
    if f[0] == "lag":
        k = f[1]
        if k == 0:
            return s
        out = np.zeros_like(s); out[:, k:] = s[:, :-k]; return out
    p = f[1]
    return lfilter([1.0 - p], [1.0, -p], s, axis=1)


def bank_impulse(H=48):
    """impulse responses (|BANK|, H) of the lift filters."""
    M = np.zeros((len(BANK), H))
    for i, f in enumerate(BANK):
        if f[0] == "lag":
            M[i, f[1]] = 1.0
        else:
            M[i] = (1 - f[1]) * f[1] ** np.arange(H)
    return M


class Registry:
    """created operators and latent channels of one Core (knowledge components with provenance)."""
    def __init__(self):
        self.kern = {}     # kid -> dict(b={lag: coef}, a=(a1, a2), origin, born, ...)
        self.lat = {}      # lid -> dict(sources=[expr], W=(K, |BANK|), mu, sd, gate, born, ...)
        self.glat = {}     # gid -> dict(obj=grad.GLatent, born, target, G_cf, info)  (gradient latent channels)

    def add_kern(self, b, a, **meta):
        bb = tuple(sorted((int(d), round(float(v), 3)) for d, v in b.items() if abs(v) > 1e-9))
        aa = tuple(round(float(x), 3) for x in a)
        kid = "k[" + ",".join(f"{d}:{v:g}" for d, v in bb) + "|" + ",".join(f"{x:g}" for x in aa) + "]"
        if kid not in self.kern:
            self.kern[kid] = dict(b=dict(bb), a=aa, **meta)
        return kid

    def kern_filter(self, kid):
        k = self.kern[kid]; L = max(k["b"]) + 1
        bvec = np.zeros(L)
        for d, v in k["b"].items():
            bvec[d] = v
        avec = np.r_[1.0, -np.asarray(k["a"], float)] if k["a"] else np.array([1.0])
        return bvec, avec


class Evaluator:
    """expression values on a dataset at positions t = 0..T-1 (O (E, T+1, d), A (E, T))."""
    def __init__(self, O, A, n_act, reg):
        self.O, self.A, self.m, self.reg = O, A, n_act, reg
        self.E, self.T = A.shape
        self.cache = {}
        self.fcache = {}

    def __call__(self, e):
        k = key(e)
        v = self.cache.get(k)
        if v is not None:
            return v
        t = e[0]
        if t == "ch":
            v = self.O[:, :self.T, e[1]]
        elif t == "act":
            v = (self.A == e[1]).astype(float)
        elif t == "prod":
            v = self(e[1]) * self(e[2])
        elif t == "leak":
            v = lfilter([1.0], [1.0, -float(e[1])], self(e[2]), axis=1)
        elif t == "kern":
            b, a = self.reg.kern_filter(e[1]); v = lfilter(b, a, self(e[2]), axis=1)
        elif t == "lat":
            L = self.reg.lat[e[1]]
            v = np.zeros((self.E, self.T))
            for s, w, mu, sd in zip(L["sources"], L["W"], L["mu"], L["sd"]):
                F = self.filtered(s)
                v += np.tensordot((F - mu[:, None, None]) / sd[:, None, None], w, axes=([0], [0]))
        elif t == "glat":
            v = self.reg.glat[e[1]]["obj"].values(self)
        else:
            raise ValueError(e)
        if len(self.cache) > 30000:
            self.cache.clear(); self.fcache.clear()
        self.cache[k] = v
        return v

    def filtered(self, s):
        """(|BANK|, E, T) lift block of source s."""
        k = key(s)
        F = self.fcache.get(k)
        if F is None:
            x = self(s); F = np.stack([apply_filter(x, f) for f in BANK]); self.fcache[k] = F
        return F

    def col(self, e, rows=None):
        v = self(e).reshape(-1)
        return v if rows is None else v[rows]
