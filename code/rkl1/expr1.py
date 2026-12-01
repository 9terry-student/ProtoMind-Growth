"""RKL-1 expressions, operator library and evaluator (CORE module: never imports worlds / evaluators).

Signals are (E, T) arrays on a time grid; `readout` picks the prediction rows: "all" (every t of every episode) or
"last" (last step of each front-padded packet). Nodes:
  ("ch", i) ("act", b)                 channel / action indicator at t                                   HUMAN_SPECIFIED_PRIOR
  ("one",)  ("start",)                 validity mask (1 on real rows) / onset of the mask (public boundary)  HSP
  ("prod", a, b) ("leak", p, e)        primitive operators (CPS-0)                                       HSP
  ("kern", kid, e)                     rational LTI operator  y_t = sum_d b_d e_{t-d} + sum_i a_i y_{t-i}    created: CORE_GENERATED
  ("sel", sid, x, g)                   SELECTIVE operator (input-dependent state), g in [0, 1]:
                                         m_t = (p_off + (p_on - p_off) g_t) m_{t-1} + (g_t if w else 1) x_t
                                       latch (1,0,w=1), reset-count (1,0,w=0, x=one), hold-while (0,1), integrator (1,1),
                                       sign flip (1,-1), ...  The FAMILY is HSP; each admitted (p_off, p_on, w) is CORE_GENERATED
  ("evt", e)                           salience event 1[|e - mu| > 2.5 sd] (mu, sd fixed on first (training) evaluation) HSP
  ("lat", lid)                         continuous latent channel (Library.lat), CORE_GENERATED
Lift filters (representation basis, latent only): ("lag", k) ("exp", p) from BANK0 (HSP) and ("kern", kid) for library
operators and their compositions (knowledge-generated basis)."""
import itertools
import numpy as np
from scipy.signal import lfilter

_EV_UID = itertools.count(1)

BANK0 = [("lag", k) for k in range(8)] + [("exp", p) for p in (0.7, 0.85, 0.93, 0.97)]
SEL_GRID = [(1., 0.), (0., 1.), (1., 1.), (.9, 0.), (0., .9), (1., -1.), (.5, 1.), (1., .5)]
SEL_COLS = [(po, pn, w) for po, pn in SEL_GRID for w in (0, 1)]
EVT_C = 2.5


def key(e):
    t = e[0]
    if t in ("ch", "act", "one", "start", "lat"):
        return e
    if t == "prod":
        return ("prod",) + tuple(sorted([key(e[1]), key(e[2])], key=repr))
    if t == "leak":
        return ("leak", round(float(e[1]), 3), key(e[2]))
    if t == "kern":
        return ("kern", e[1], key(e[2]))
    if t == "sel":
        return ("sel", e[1], key(e[2]), key(e[3]))
    if t == "evt":
        return ("evt", key(e[1]))
    raise ValueError(e)


def children(e):
    t = e[0]
    if t in ("ch", "act", "one", "start", "lat"):
        return []
    if t == "prod":
        return [e[1], e[2]]
    if t == "sel":
        return [e[2], e[3]]
    if t == "evt":
        return [e[1]]
    return [e[2]]


def depth(e):
    c = children(e)
    return 0 if not c else 1 + max(depth(x) for x in c)


def subexprs(e):
    c = children(e)
    return [] if not c else [e] + [s for x in c for s in subexprs(x)]


def leaves(e):
    c = children(e)
    return [e] if not c else [l for x in c for l in leaves(x)]


def uses(e, kind):
    return e[0] == kind or any(uses(x, kind) for x in children(e))


def sig(e):
    """structural signature (operator content, leaves abstracted) used by the library prior."""
    t = e[0]
    if t in ("ch", "act", "one", "start"):
        return "_"
    if t == "lat":
        return "lat"
    if t == "prod":
        return "prod(" + ",".join(sorted([sig(e[1]), sig(e[2])])) + ")"
    if t == "leak":
        return f"leak{round(float(e[1]), 2)}(" + sig(e[2]) + ")"
    if t == "kern":
        return f"{e[1]}(" + sig(e[2]) + ")"
    if t == "sel":
        return f"{e[1]}(" + sig(e[2]) + ";" + sig(e[3]) + ")"
    if t == "evt":
        return "evt(" + sig(e[1]) + ")"
    raise ValueError(e)


def ops_in(e):
    """library operator ids used by e."""
    out = []
    if e[0] in ("kern", "sel"):
        out.append(e[1])
    for c in children(e):
        out += ops_in(c)
    return out


# ------------------------------------------------------------------ operators
def _den(a):
    return np.r_[1.0, -np.asarray(a, float)] if len(a) else np.array([1.0])


def _a_of(den):
    return tuple(float(x) for x in -np.asarray(den[1:], float))


def sel_run(x, g, cols):
    """selective recurrences for a list of (p_off, p_on, w); x, g (E, T) -> (len(cols), E, T)."""
    po = np.array([c[0] for c in cols], float)[:, None]; pn = np.array([c[1] for c in cols], float)[:, None]
    w = np.array([c[2] for c in cols], float)[:, None]
    E, T = x.shape
    out = np.empty((len(cols), E, T)); m = np.zeros((len(cols), E))
    for t in range(T):
        gt = g[None, :, t]; xt = x[None, :, t]
        m = (po + (pn - po) * gt) * m + (w * gt + (1 - w)) * xt
        out[:, :, t] = m
    return out


class Library:
    """created operators (kern, sel), latent channels, salience statistics and usage counts (the library prior)."""
    def __init__(self):
        self.kern = {}; self.sel = {}; self.lat = {}; self.evt = {}
        self.counts = {}            # signature -> usage count (current life + carried, decayed)

    # kernels
    def add_kern(self, b, a, **meta):
        bb = tuple(sorted((int(d), round(float(v), 3)) for d, v in b.items() if abs(v) > 1e-9))
        aa = tuple(round(float(x), 3) for x in a)
        kid = "k[" + ",".join(f"{d}:{v:g}" for d, v in bb) + "|" + ",".join(f"{x:g}" for x in aa) + "]"
        if kid not in self.kern:
            self.kern[kid] = dict(b=dict(bb), a=aa, status="candidate", **meta)
        return kid

    def kern_filter(self, kid):
        k = self.kern[kid]; L = max(k["b"]) + 1
        bvec = np.zeros(L)
        for d, v in k["b"].items():
            bvec[d] = v
        return bvec, _den(k["a"])

    def compose(self, kid, f, origin="compose"):
        """kernel kid followed by lift filter f (lag / exp / kern) -> registered kernel id (status candidate)."""
        b, den = self.kern_filter(kid)
        if f[0] == "lag":
            b2, d2 = np.r_[np.zeros(f[1]), 1.0], np.array([1.0])
        elif f[0] == "exp":
            b2, d2 = np.array([1.0 - f[1]]), np.array([1.0, -f[1]])
        else:
            b2, d2 = self.kern_filter(f[1])
        bc = np.convolve(b, b2); dc = np.convolve(den, d2)
        return self.add_kern({i: v for i, v in enumerate(bc)}, _a_of(dc), origin=(origin, kid, f))

    # selective operators
    def add_sel(self, p_off, p_on, w, **meta):
        sid = f"s[{round(float(p_off), 2):g},{round(float(p_on), 2):g},{int(w)}]"
        if sid not in self.sel:
            self.sel[sid] = dict(p_off=round(float(p_off), 2), p_on=round(float(p_on), 2), w=int(w), status="candidate", **meta)
        return sid

    def admitted(self, kind):
        d = self.kern if kind == "kern" else self.sel
        return [k for k, v in d.items() if v.get("status") == "admitted"]

    def bump(self, e, amount=1.0):
        for s in [e] + subexprs(e):
            if s[0] not in ("ch", "act", "one", "start"):
                k = sig(s); self.counts[k] = self.counts.get(k, 0.0) + amount
        for oid in ops_in(e):
            self.counts["op:" + oid] = self.counts.get("op:" + oid, 0.0) + amount

    def usage(self, oid):
        return self.counts.get("op:" + oid, 0.0)


def impulse(f, lib, H):
    d = np.zeros((1, H)); d[0, 0] = 1.0
    return apply_filter(d, f, lib)[0]


def apply_filter(s, f, lib):
    """lift filter f on (E, T) array s (causal, zero state)."""
    if f[0] == "lag":
        k = f[1]
        if k == 0:
            return s
        out = np.zeros_like(s)
        if k < s.shape[1]:
            out[:, k:] = s[:, :-k]
        return out
    if f[0] == "exp":
        p = f[1]; return lfilter([1.0 - p], [1.0, -p], s, axis=1)
    b, a = lib.kern_filter(f[1]); return lfilter(b, a, s, axis=1)


class Ev:
    """expression values. X (E, T, d) inputs at t; A (E, T) actions or None; mask (E, T) validity or None."""
    def __init__(self, X, A, m, lib, mask=None, readout="all"):
        self.X, self.A, self.m, self.lib = X, A, m, lib
        self.E, self.T = X.shape[:2]
        self.mask = np.ones((self.E, self.T)) if mask is None else np.asarray(mask, float)
        self.readout = readout
        self.cache = {}; self.bcache = {}
        self.uid = next(_EV_UID)          # unique token (id() is reused by CPython after an evaluator is freed)

    def n(self):
        return self.E * self.T if self.readout == "all" else self.E

    def ro(self, v):
        """readout rows of an (..., E, T) array -> (..., n)."""
        return v.reshape(v.shape[:-2] + (-1,)) if self.readout == "all" else v[..., -1]

    def full(self, e):
        k = key(e)
        v = self.cache.get(k)
        if v is not None:
            return v
        t = e[0]
        if t == "ch":
            v = self.X[:, :, e[1]]
        elif t == "act":
            v = (self.A == e[1]).astype(float)
        elif t == "one":
            v = self.mask
        elif t == "start":
            v = self.mask * (1.0 - np.c_[np.zeros(self.E), self.mask[:, :-1]])
        elif t == "prod":
            v = self.full(e[1]) * self.full(e[2])
        elif t == "leak":
            v = lfilter([1.0], [1.0, -float(e[1])], self.full(e[2]), axis=1)
        elif t == "kern":
            b, a = self.lib.kern_filter(e[1]); v = lfilter(b, a, self.full(e[2]), axis=1)
        elif t == "sel":
            S = self.lib.sel[e[1]]
            v = sel_run(self.full(e[2]), self.full(e[3]), [(S["p_off"], S["p_on"], S["w"])])[0]
        elif t == "evt":
            x = self.full(e[1]); kk = key(e[1])
            if kk not in self.lib.evt:
                vals = x[self.mask > 0]; self.lib.evt[kk] = (float(vals.mean()), float(vals.std() + 1e-12))
            mu, sd = self.lib.evt[kk]
            v = (np.abs(x - mu) > EVT_C * sd).astype(float) * self.mask
        elif t == "lat":
            L = self.lib.lat[e[1]]
            v = L["oof"]["z"] if L.get("oof", {}).get("ev") == self.uid else latent_full(self, L)
        else:
            raise ValueError(e)
        if len(self.cache) > 20000:
            self.cache.clear()
        self.cache[k] = v
        return v

    def col(self, e):
        return self.ro(self.full(e))

    def block_full(self, desc):
        """lift block (c, E, T). desc = ("L", src, filters) | ("S", src, gate)."""
        k = (desc[0], key(desc[1]), tuple(desc[2]) if desc[0] == "L" else key(desc[2]))
        v = self.bcache.get(k)
        if v is None:
            x = self.full(desc[1])
            if desc[0] == "L":
                v = np.stack([apply_filter(x, f, self.lib) for f in desc[2]])
            else:
                v = sel_run(x, self.full(desc[2]), SEL_COLS)
            if len(self.bcache) > 600:
                self.bcache.clear()
            self.bcache[k] = v
        return v

    def block(self, desc):
        """(n, c) readout matrix of a lift block."""
        return self.ro(self.block_full(desc)).T


def latent_full(ev, L):
    """latent channel values (E, T): readout gate * sum_k block_k . W_k."""
    z = 0.0
    for desc, W in zip(L["blocks"], L["W"]):
        z = z + np.tensordot(W, ev.block_full(desc), axes=([0], [0]))
    g = L.get("gate")
    return z * (ev.full(g) if g is not None else 1.0)


def episode_ev(O, A, m, lib):
    """evaluator for episodes O (E, T+1, d), A (E, T): inputs at t = O[:, t], targets Y[:, t] = O[:, t+1]."""
    ev = Ev(O[:, :-1], A, m, lib, readout="all"); ev.Y = O[:, 1:]
    return ev
