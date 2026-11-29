"""Grammar knowledge coordinates L_t of KC-LOOM (LOOM grammar x OMEGA RPI filter states).

Families (all CORE_GENERATED instances of HUMAN_SPECIFIED_PRIOR families):
  prod(i,j)       x_i x_j                                   (LOOM prod)
  tanh(w,b)       tanh(w.x + b)                            (LOOM tanh; w from the Core's own data PCA + noise)
  gate(i,c,j)     x_j * sigmoid(4 (x_i - c))               (LOOM gate, smooth)
  mem(l,i)        m_{t} = l m_{t-1} + (1-l) x_{i,t}          (LOOM mem == OMEGA RPI decay state, poles menu)
  amem(l,b)       m_{t} = l m_{t-1} + [a_{t-1} == b]         (OMEGA RPI action integrator)
  lagprod(i,j)    x_{i,t-1} x_{j,t-1}                        (LOOM mem0(prod), delayed product; 2 state cols)
Coordinates are computed on standardised observations x (Core statistics) and are valid on any input; the
`support` record (range of each coordinate on the data it was born and admitted on) is what scope uses.
Everything is torch so the same code is used in rollouts (relift: coordinates recomputed from predicted x).
Provenance: EXTERNAL_RESEARCH_AGENT."""
import numpy as np
import torch

POLES = (0.45, 0.78, 0.91, 0.97)


class Coord:
    def __init__(self, kind, args, sig, born=-1, provenance="CORE_GENERATED"):
        self.kind, self.args, self.sig, self.born, self.provenance = kind, tuple(args), sig, born, provenance
        self.support = None

    @property
    def hist(self):
        return self.kind in ("mem", "amem", "lagprod")

    @property
    def nstate(self):
        return 2 if self.kind == "lagprod" else (1 if self.hist else 0)

    def to_json(self):
        a = [list(map(float, x)) if isinstance(x, (list, tuple, np.ndarray)) else (float(x) if isinstance(x, (float, np.floating)) else x)
             for x in self.args]
        return dict(kind=self.kind, args=a, sig=self.sig, born=self.born, provenance=self.provenance, support=self.support)

    @staticmethod
    def from_json(d):
        args = [np.array(x) if isinstance(x, list) else x for x in d["args"]]
        c = Coord(d["kind"], args, d["sig"], d.get("born", -1), d.get("provenance", "CORE_GENERATED"))
        c.support = d.get("support"); return c


def meas_value(c, x):
    """x: (B, d_o) torch -> (B,)"""
    if c.kind == "prod":
        i, j = c.args; return x[:, i] * x[:, j]
    if c.kind == "tanh":
        w, b = c.args; return torch.tanh(x @ torch.as_tensor(np.asarray(w), dtype=x.dtype) + float(b))
    if c.kind == "gate":
        i, cc, j = c.args; return x[:, j] * torch.sigmoid(4.0 * (x[:, i] - float(cc)))
    raise ValueError(c.kind)


class Lift:
    """Ordered set of grammar coordinates. state = history coordinate values (B, n_hist)."""

    def __init__(self, coords=None):
        self.coords = list(coords or [])

    @property
    def k(self):
        return len(self.coords)

    def copy(self):
        return Lift(list(self.coords))

    def sigs(self):
        return [c.sig for c in self.coords]

    def init_state(self, B, dtype=torch.float64):
        return torch.zeros(B, sum(c.nstate for c in self.coords), dtype=dtype)

    def advance(self, S, x_new, a_prev):
        """History coordinates after observing x_new following action a_prev (B,) long."""
        if S.shape[1] == 0:
            return S
        cols = []; j = 0
        for c in self.coords:
            if not c.hist:
                continue
            if c.kind == "lagprod":
                i_, k_ = int(c.args[0]), int(c.args[1])
                cols.append(x_new[:, i_] * x_new[:, k_]); cols.append(S[:, j])   # [current product, lagged]
                j += 2; continue
            l = float(c.args[0])
            if c.kind == "mem":
                cols.append(l * S[:, j] + (1 - l) * x_new[:, int(c.args[1])])
            else:
                cols.append(l * S[:, j] + (a_prev == int(c.args[1])).to(S.dtype))
            j += 1
        return torch.stack(cols, 1)

    def values(self, x, S):
        """All coordinate values (B, k) at the current step."""
        if self.k == 0:
            return x[:, :0]
        cols = []; j = 0
        for c in self.coords:
            if c.kind == "lagprod":
                cols.append(S[:, j + 1]); j += 2
            elif c.hist:
                cols.append(S[:, j]); j += 1
            else:
                cols.append(meas_value(c, x))
        return torch.stack(cols, 1)

    def episode(self, X, A):
        """X (T+1, d_o) np standardised, A (T,) -> (T+1, k) np (teacher forced)."""
        with torch.no_grad():
            Xt = torch.as_tensor(X, dtype=torch.float64)
            S = self.init_state(1)
            out = [self.values(Xt[:1], S)]
            for t in range(len(A)):
                S = self.advance(S, Xt[t + 1:t + 2], torch.tensor([int(A[t])]))
                out.append(self.values(Xt[t + 1:t + 2], S))
            return torch.cat(out, 0).numpy()

    def episodes(self, Xs, As):
        """Batched teacher-forced evaluation over equal-length episodes: Xs (N,T+1,d_o), As (N,T) -> (N,T+1,k)."""
        with torch.no_grad():
            Xt = torch.as_tensor(Xs, dtype=torch.float64); At = torch.as_tensor(As)
            N, T1, _ = Xt.shape
            S = self.init_state(N)
            out = [self.values(Xt[:, 0], S)]
            for t in range(T1 - 1):
                S = self.advance(S, Xt[:, t + 1], At[:, t])
                out.append(self.values(Xt[:, t + 1], S))
            return torch.stack(out, 1).numpy()

    def to_json(self):
        return [c.to_json() for c in self.coords]


def candidates(d_o, m, X, rng, existing=(), families=("prod", "tanh", "gate", "mem", "amem", "lagprod"), born=-1):
    """Candidate coordinates from the Core's own standardised observations X (N, d_o)."""
    ex = set(existing); C = []
    def add(c):
        if c.sig not in ex:
            ex.add(c.sig); C.append(c)
    if "prod" in families:
        for i in range(d_o):
            for j in range(i, d_o):
                add(Coord("prod", (i, j), f"prod({i},{j})", born))
    if "tanh" in families:
        U, s, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
        for r in range(6):
            w = Vt[r % d_o] * (1.0 + 0.5 * r // d_o) + rng.normal(0, 0.3, d_o)
            b = float(rng.normal(0, 0.5))
            add(Coord("tanh", (w, b), f"tanh[{r}]({','.join(f'{v:.2f}' for v in w)};{b:.2f})", born))
    if "gate" in families:
        for i in range(d_o):
            for cc in (-0.7, 0.0, 0.7):
                for j in range(d_o):
                    add(Coord("gate", (i, cc, j), f"gate({i},{cc},{j})", born))
    if "mem" in families:
        for l in POLES:
            for i in range(d_o):
                add(Coord("mem", (l, i), f"mem{l}({i})", born))
    if "lagprod" in families:
        for i in range(d_o):
            for j in range(i, d_o):
                add(Coord("lagprod", (i, j), f"lagprod({i},{j})", born))
    if "amem" in families:
        for l in POLES:
            for b in range(m):
                add(Coord("amem", (l, b), f"amem{l}(a{b})", born))
    return C


def support_of(vals):
    """Support record of coordinate values (N,) -> dict(lo, hi, mu, sd) (1st/99th pct + full range)."""
    v = np.asarray(vals, float)
    return dict(lo=float(v.min()), hi=float(v.max()), p01=float(np.quantile(v, 0.01)), p99=float(np.quantile(v, 0.99)),
                mu=float(v.mean()), sd=float(v.std() + 1e-9))
