"""v3.9 EDI: interactive environment and the operational Core.

Time order of every step t:  sensors(t) revealed -> Core issues its prediction and chooses an action
-> env.act(t, a) returns the outcome -> Core.observe updates.  Everything inside Env except sensors(),
default() and act() outputs is evaluator-only.  The Core never sees the panel, true laws or roles."""
import json

from common_edi import seed
import numpy as np

from core_mdi import features
from learn_akt import LAM, centred, prequential
from world_akt import D, NOISE

FLOOR_S2 = .0005
ETA = .0002          # EDIA: minimum gain of a question over the default action's row (registered)
TAU = .004           # EDIStop risk bound (registered)
TARGET_OWN = .0045   # own prequential error target (v3.8)


def phi(a, s):
    return features(np.array([[a, s[0], s[1]]], float))[0]


class Env:
    def __init__(self, key, n, law_at, policy, interface):
        g = np.random.default_rng(seed("edi-stream", *key))
        self.u = g.uniform(size=(n, 3))
        self.e = g.uniform(-1, 1, size=(n, 5))
        self.law_at = law_at                     # evaluator-only: t -> true coefficients
        p = np.asarray(policy, float)
        self.cum = np.cumsum(p / p.sum())
        self.interface = tuple(interface)
        self.n_acts = 0

    def sensors(self, t):
        return (-1. if self.u[t, 1] < .5 else 1., -1. if self.u[t, 2] < .5 else 1.)

    def default(self, t):
        """The Core's default behaviour draw for step t (exogenous task behaviour)."""
        return int(min(np.searchsorted(self.cum, self.u[t, 0] * self.cum[-1], side="right"), 4))

    def act(self, t, a):
        assert a in self.interface
        self.n_acts += 1
        return float(phi(a, self.sensors(t)) @ self.law_at(t) + NOISE * self.e[t, a])


class Core:
    """Context sufficient statistics, competing explanations (none + bank fits) and the EDI risk."""

    def __init__(self, cands, interface, key, lam=LAM):
        self.C = np.stack([np.zeros(D) if c is None else np.asarray(c, float) for c in cands])
        self.interface = tuple(interface)
        self.lam = lam
        self.rng = np.random.default_rng(seed("edi-core", *key))
        self.offset = int(self.rng.integers(len(self.interface)))
        self.reset_context()

    # ---- state -------------------------------------------------------------------------------
    def reset_context(self):
        self.XtX = np.zeros((D, D)); self.Xty = np.zeros(D); self.yy = 0.; self.n = 0
        self.rows = []          # [t, a, s1, s2, y, asked]
        self.asks = 0; self.plan = None; self.centre = None

    def observe(self, t, a, s, y, asked):
        x = phi(a, s)
        self.XtX += np.outer(x, x); self.Xty += x * y; self.yy += y * y; self.n += 1
        self.rows.append([int(t), int(a), float(s[0]), float(s[1]), float(y), bool(asked)])

    def to_state(self):
        return {"arrays": {"C": self.C, "XtX": self.XtX, "Xty": self.Xty},
                "meta": json.dumps({"yy": self.yy, "n": self.n, "rows": self.rows, "asks": self.asks, "plan": self.plan,
                                    "centre": self.centre, "offset": self.offset, "interface": self.interface,
                                    "lam": self.lam, "rng": self.rng.bit_generator.state})}

    @classmethod
    def from_state(cls, st):
        m = json.loads(st["meta"])
        c = cls.__new__(cls)
        c.C = np.array(st["arrays"]["C"]); c.XtX = np.array(st["arrays"]["XtX"]); c.Xty = np.array(st["arrays"]["Xty"])
        c.yy, c.n, c.rows, c.asks, c.plan, c.centre, c.offset = m["yy"], m["n"], m["rows"], m["asks"], m["plan"], m["centre"], m["offset"]
        c.interface, c.lam = tuple(m["interface"]), m["lam"]
        c.rng = np.random.default_rng(); c.rng.bit_generator.state = m["rng"]
        return c

    # ---- inference ------------------------------------------------------------------------------
    def xy(self):
        r = np.array(self.rows, float).reshape(-1, 6)
        return features(r[:, 1:4]), r[:, 4]

    def fits(self):
        A = self.XtX + self.lam * np.eye(D)
        Ainv = np.linalg.inv(A)
        W = (Ainv @ (self.Xty[:, None] + self.lam * self.C.T)).T
        return Ainv, W

    def log_post(self):
        """Marginal likelihood of each centre (d-dimensional form of learn_akt.log_evidence)."""
        if self.n == 0:
            return np.zeros(len(self.C))
        A = self.XtX + self.lam * np.eye(D)
        _, ld = np.linalg.slogdet(np.eye(D) + self.XtX / self.lam)
        out = []
        for c in self.C:
            rr = self.yy - 2 * c @ self.Xty + c @ self.XtX @ c
            xr = self.Xty - self.XtX @ c
            q = max(rr - xr @ np.linalg.solve(A, xr), 1e-12)
            out.append(-.5 * self.n * np.log(q) - .5 * ld)
        return np.array(out)

    def sigma2(self, w, Ainv):
        rss = self.yy - 2 * w @ self.Xty + w @ self.XtX @ w
        df = float(np.trace(Ainv @ self.XtX))
        return max(FLOOR_S2, rss / max(1., self.n - df))

    def use_points(self):
        sens = sorted({(r[2], r[3]) for r in self.rows[-16:]})
        return features(np.array([[a, s1, s2] for a in self.interface for s1, s2 in sens], float))

    def epistemic(self):
        Ainv, W = self.fits()
        lp = self.log_post(); pi = np.exp(lp - lp.max()); pi /= pi.sum()
        lead = int(np.argmax(pi))
        s2 = self.sigma2(W[lead], Ainv)
        U = self.use_points()
        Dl = W[lead] - W
        d = np.mean((U @ Dl.T) ** 2, axis=0)
        V = s2 * float(np.mean(np.sum((U @ Ainv) * U, axis=1)))
        return {"Ainv": Ainv, "W": W, "pi": pi, "lead": lead, "s2": s2, "U": U, "Dl": Dl, "d": d,
                "V": V, "Dis": float(pi @ d), "R": V + float(pi @ d)}

    def edi_scores(self, Xc, ep=None):
        ep = ep or self.epistemic()
        Ax = Xc @ ep["Ainv"]; q = np.sum(Xc * Ax, axis=1)
        dV = ep["s2"] * np.mean((ep["U"] @ Ax.T) ** 2, axis=0) / (1 + q)
        delta = Xc @ ep["Dl"].T
        red = (ep["pi"] * ep["d"] * (1 - np.exp(-delta ** 2 / (8 * ep["s2"] * (1 + q)[:, None])))).sum(axis=1)
        return dV + red

    def probe_select(self, upto=None):
        x, y = self.xy()
        if upto is not None:
            x, y = x[:upto], y[:upto]
        cands = [None] + list(self.C[1:])
        return int(np.argmin([prequential(x, y, c, start=2) for c in cands]))

    def model(self, centre):
        x, y = self.xy()
        return centred(x, y, None if centre in (None, 0) else self.C[centre])

    # ---- acquisition ------------------------------------------------------------------------------
    def choose(self, kind, s, a0, slot, Q):
        """Return (action, asked). slot = index of this question slot (0..Q-1)."""
        acts = self.interface
        Xc = features(np.array([[a, s[0], s[1]] for a in acts], float))
        if kind == "Passive":
            return a0, False
        if kind == "Random":
            return int(acts[int(self.rng.integers(len(acts)))]), True
        if kind == "Uniform":
            return int(acts[(self.offset + slot) % len(acts)]), True
        if kind == "Least":
            cnt = np.array([sum(r[1] == a for r in self.rows) for a in acts], float)
            best = np.flatnonzero(cnt == cnt.min())
            return int(acts[int(best[self.rng.integers(len(best))])]), True
        if kind == "Info":
            Ainv = np.linalg.inv(self.XtX + self.lam * np.eye(D))
            return int(acts[int(np.argmax(np.sum((Xc @ Ainv) * Xc, axis=1)))]), True
        if kind == "Disagree":
            ep = self.epistemic()
            j1, j2 = np.argsort(-ep["pi"])[:2]
            return int(acts[int(np.argmax(np.abs(Xc @ (ep["W"][j1] - ep["W"][j2]))))]), True
        if kind == "DisagreeFixed":
            if self.plan is None:
                x, y = self.xy()
                cands = [None] + list(self.C[1:])
                top = np.argsort([prequential(x, y, c, start=2) for c in cands])[:2]
                sens = sorted({(r[2], r[3]) for r in self.rows})
                gap = []
                for a in acts:
                    Xa = features(np.array([[a, s1, s2] for s1, s2 in sens], float))
                    gap.append(float(np.mean(np.abs(np.clip(Xa @ self.C[top[0]], -1, 1) - np.clip(Xa @ self.C[top[1]], -1, 1)))))
                self.plan = int(acts[int(np.argmax(gap))]) if max(gap) > .05 else -1
            return (self.plan, True) if self.plan >= 0 else (a0, False)
        if kind == "EDI":
            return int(acts[int(np.argmax(self.edi_scores(Xc)))]), True
        if kind == "EDIA":
            sc = self.edi_scores(Xc)
            j = int(np.argmax(sc))
            return (int(acts[j]), True) if sc[j] - sc[acts.index(a0)] >= ETA else (a0, False)
        if kind == "EDIPlan":
            if self.plan is None:
                ep = self.epistemic()
                sens = sorted({(r[2], r[3]) for r in self.rows})
                m = [float(np.mean(self.edi_scores(features(np.array([[a, s1, s2] for s1, s2 in sens], float)), ep))) for a in acts]
                self.plan = int(acts[int(np.argmax(m))])
            return self.plan, True
        raise ValueError(kind)
