"""NOUS-LOOM-0 stage A: closed-form lifted observable-operator machine.

One continuous experience/learning loop:
  experience -> lifted state Psi (shared coordinates) -> per-action operators (closed form)
  -> defect detection (residual screening) -> grammar generation (LIFT prod/tanh/mem/gate, library
  templates and composite units) -> SHADOW -> prospective admission -> LIVE
  -> law extraction (operator invariants, law-lift) -> library abstraction for later lives.

Provenance: the meta-grammar, admission rules and all thresholds are HUMAN_SPECIFIED_PRIOR, designed by an
EXTERNAL_RESEARCH_AGENT. Which coordinates/operators/templates/laws are formed from experience inside a life
is PROTOMIND_CORE_GENERATED (in this independent prototype; it is not the official ProtoMind Core).
The Core never sees world parameters, latent states, noise-free targets or evaluator data.
"""
import itertools
import re
import numpy as np
from scipy.signal import lfilter
from .util import CPU


# =============================================================== coordinates
class Coord:
    __slots__ = ("kind", "args", "sig", "born", "origin")

    def __init__(self, kind, args=(), sig="", born=-1, origin="init"):
        self.kind, self.args, self.sig, self.born, self.origin = kind, args, sig, born, origin

    def is_mem(self):
        """History-dependent coordinates (linear memory or nonlinear recurrent block)."""
        return self.kind in ("mem", "res")


def template_of(sig):
    """ABSTRACT: replace concrete observation/action indices by variables in order of appearance."""
    mapping_o, mapping_a = {}, {}

    def ro(mt):
        k = mt.group(1)
        mapping_o.setdefault(k, f"X{len(mapping_o)}")
        return mapping_o[k]

    def ra(mt):
        k = mt.group(1)
        mapping_a.setdefault(k, f"A{len(mapping_a)}")
        return mapping_a[k]

    s = re.sub(r"\bo(\d+)", ro, sig)
    s = re.sub(r"\bact(\d+)", ra, s)
    return s


class LiftSet:
    def __init__(self, d_o, m):
        self.d_o, self.m = d_o, m
        self.coords = [Coord("const", (), "1")] + [Coord("obs", (i,), f"o{i}") for i in range(d_o)]

    def copy(self):
        L = LiftSet(self.d_o, self.m)
        L.coords = list(self.coords)
        return L

    @property
    def d(self):
        return len(self.coords)

    def meas_idx(self):
        return [k for k, c in enumerate(self.coords) if not c.is_mem()]

    def mem_idx(self):
        return [k for k, c in enumerate(self.coords) if c.kind == "mem"]

    def res_groups(self):
        g = {}
        for k, c in enumerate(self.coords):
            if c.kind == "res":
                g.setdefault(c.args[0]["id"], (c.args[0], []))[1].append(k)
        return g

    def tgt_idx(self):
        return [k for k, c in enumerate(self.coords) if (not c.is_mem()) and c.kind != "const"]

    def sigs(self):
        return {c.sig for c in self.coords}

    def find(self, sig):
        for k, c in enumerate(self.coords):
            if c.sig == sig:
                return k
        return None

    # ---- measurement coordinates: functions of the current observation only
    @staticmethod
    def meas_value(c, O, M):
        if c.kind == "const":
            return np.ones(len(O))
        if c.kind == "obs":
            return O[:, c.args[0]]
        if c.kind == "prod":
            p, q = c.args
            return M[:, p] * M[:, q]
        if c.kind == "tanh":
            w, b, mu, sd = c.args
            return np.tanh(((O - mu) / sd) @ w + b)
        if c.kind == "gate":
            i, thr, src = c.args
            return (O[:, i] > thr).astype(float) * M[:, src]
        if c.kind == "tanh_enc":   # stage-B hook: frozen encoder output column (no training in stage A)
            model, j = c.args
            return model.encode(O)[0][:, j]
        if c.kind == "quad":
            pairs, wq, wl, w0 = c.args
            v = w0 + O @ wl
            for (p, q), w in zip(pairs, wq):
                v = v + w * O[:, p] * O[:, q]
            return v
        raise ValueError(c.kind)

    def eval_meas(self, O, coords=None):
        coords = self.coords if coords is None else coords
        M = np.zeros((len(O), len(coords)))
        for k, c in enumerate(coords):
            if not c.is_mem():
                M[:, k] = self.meas_value(c, O, M)
        return M

    @staticmethod
    def mem_series(c, Psi, A):
        lam, src = c.args
        T = len(A)
        if src[0] == "act":
            u = (A == src[1]).astype(float)
        else:
            u = Psi[:T, src[1]]
        z = np.zeros(T + 1)
        if T:
            z[1:] = lfilter([1.0], [1.0, -lam], u)
        return z

    @staticmethod
    def res_series(blk, O, A):
        """Nonlinear recurrent block (LOOM-R): r_{t+1} = (1-a) r_t + a tanh(W r_t + U [z(o_t), e(a_t)] + b)."""
        T = len(A); N = blk["N"]
        R = np.zeros((T + 1, N))
        if T == 0:
            return R
        Uin = np.hstack([(O[:T] - blk["mu"]) / blk["sd"], np.eye(blk["m"])[A]]) @ blk["U"].T + blk["b"]
        W = blk["W"]; a = blk["leak"]
        for t in range(T):
            R[t + 1] = (1 - a) * R[t] + a * np.tanh(R[t] @ W.T + Uin[t])
        return R

    def eval_episode(self, O, A, coords=None):
        coords = self.coords if coords is None else coords
        Psi = self.eval_meas(O, coords)
        blocks = {}
        for k, c in enumerate(coords):
            if c.kind == "mem":
                Psi[:, k] = self.mem_series(c, Psi, A)
            elif c.kind == "res":
                bid = c.args[0]["id"]
                if bid not in blocks:
                    blocks[bid] = self.res_series(c.args[0], O, A)
                Psi[:, k] = blocks[bid][:, c.args[1]]
        return Psi

    def col_for(self, c, O, A, Psi):
        """Value of one new coordinate given the existing columns (incremental growth)."""
        if c.kind == "res":
            return self.res_series(c.args[0], O, A)[:, c.args[1]]
        if c.is_mem():
            return self.mem_series(c, Psi, A)
        return self.meas_value(c, O, Psi)


# =============================================================== operators
def fit_ops(X, Y, acts, m, ridge=1e-4):
    """Per-action ridge (posterior mean of a Gaussian operator prior). Column-standardised, constant column 0
    unpenalised. Returns list of (d, q) matrices so that Y ~ X @ K_b."""
    d = X.shape[1]
    K = []
    pooled = None
    for b in range(m):
        idx = acts == b
        Xb, Yb = X[idx], Y[idx]
        if len(Xb) < 3:
            if pooled is None:
                pooled = fit_ops(X, Y, np.zeros(len(X), int), 1, ridge)[0]
            K.append(pooled); continue
        mu = Xb[:, 1:].mean(0); sd = Xb[:, 1:].std(0) + 1e-8
        Z = (Xb[:, 1:] - mu) / sd
        ym = Yb.mean(0)
        G = Z.T @ Z + ridge * len(Z) * np.eye(d - 1)
        Wz = np.linalg.solve(G, Z.T @ (Yb - ym))
        W = Wz / sd[:, None]
        c0 = ym - mu @ W
        K.append(np.vstack([c0[None, :], W]))
    return K


class Predictor:
    """A fitted operator system: lift + per-action operators + rollout mode."""

    def __init__(self, lift, K, mode, obs_sd):
        self.lift, self.K, self.mode, self.obs_sd = lift, K, mode, obs_sd
        self.tgt = lift.tgt_idx()
        self.meas = lift.meas_idx()
        self.mem = lift.mem_idx()
        self.res = list(lift.res_groups().values())
        self.obs_pos = [self.tgt.index(1 + i) for i in range(lift.d_o)]

    def rollout(self, P0, futA, mode=None):
        mode = self.mode if mode is None else mode
        lift, K = self.lift, self.K
        N, H = futA.shape
        P = P0.copy()
        out = np.zeros((N, H, lift.d_o))
        for j in range(H):
            a = futA[:, j]
            Y = np.zeros((N, len(self.tgt)))
            for b in range(lift.m):
                idx = a == b
                if idx.any():
                    Y[idx] = P[idx] @ K[b]
            Y = np.clip(np.nan_to_num(Y, nan=0.0, posinf=1e4, neginf=-1e4), -1e4, 1e4)
            o_hat = Y[:, self.obs_pos]
            out[:, j] = o_hat
            Pn = np.zeros_like(P)
            if mode == "linear":
                Pn[:, 0] = 1.0
                Pn[:, self.tgt] = Y
            else:  # relift: recompute measurement coordinates from the predicted observation
                Pn[:, self.meas] = lift.eval_meas(o_hat)[:, self.meas]
            for k in self.mem:
                lam, src = lift.coords[k].args
                u = (a == src[1]).astype(float) if src[0] == "act" else P[:, src[1]]
                Pn[:, k] = lam * P[:, k] + u
            for blk, idxs in self.res:
                R = P[:, idxs]
                uin = np.hstack([(P[:, 1:1 + lift.d_o] - blk["mu"]) / blk["sd"], np.eye(blk["m"])[a]])
                Pn[:, idxs] = (1 - blk["leak"]) * R + blk["leak"] * np.tanh(R @ blk["W"].T + uin @ blk["U"].T + blk["b"])
            P = np.clip(Pn, -1e4, 1e4)
        return out

    def transition_matrices(self):
        """Full linear-mode transition T_b with E[Psi_{t+1}] = T_b Psi_t (for law extraction)."""
        lift = self.lift; d = lift.d
        Ts = []
        for b in range(lift.m):
            T = np.zeros((d, d))
            T[0, 0] = 1.0
            T[self.tgt, :] = self.K[b].T
            for k in self.mem:
                lam, src = lift.coords[k].args
                T[k, k] = lam
                if src[0] == "act":
                    T[k, 0] += float(src[1] == b)
                else:
                    T[k, src[1]] += 1.0
            Ts.append(T)
        return Ts


# =============================================================== data helpers
def stack_transitions(eps, cols=None):
    X, Y, A = [], [], []
    for e in eps:
        P = e["Psi"] if cols is None else e["Psi"][:, cols]
        X.append(P[:-1]); Y.append(P[1:]); A.append(e["A"])
    return np.vstack(X), np.vstack(Y), np.concatenate(A)


def kstep_items(eps, k, stride=2, cap=1500, rng=None):
    P0, FA, FO = [], [], []
    for e in eps:
        T = len(e["A"])
        for t in range(0, T - k + 1, stride):
            P0.append(e["Psi"][t]); FA.append(e["A"][t:t + k]); FO.append(e["O"][t + 1:t + k + 1])
    P0, FA, FO = np.array(P0), np.array(FA, int), np.array(FO)
    if rng is not None and len(P0) > cap:
        sel = rng.choice(len(P0), cap, replace=False)
        P0, FA, FO = P0[sel], FA[sel], FO[sel]
    return P0, FA, FO


def split_eps(eps, frac=0.2):
    """80/20 split by episode order; a single episode is split in time (70/30)."""
    n = len(eps)
    if n >= 2:
        nv = max(1, int(round(frac * n)))
        return eps[: n - nv], eps[n - nv:]
    e = eps[0]; T = len(e["A"]); cut = max(2, int(0.7 * T))
    tr = {k: (v[: cut + 1] if k in ("O", "Psi") else v[:cut]) for k, v in e.items()}
    va = {k: (v[cut:]) for k, v in e.items()}
    return [tr], [va]


def nmse(pred, true, sd):
    return float(np.mean(((pred - true) / sd) ** 2))


# =============================================================== library (cross-life knowledge)
class Library:
    def __init__(self):
        self.concrete = {}      # sig -> count of lives in which it ended LIVE
        self.templates = {}     # template sig -> {"succ":, "trials":}
        self.fam = {f: [1.0, 1.0] for f in ("prod", "tanh", "mem", "gate", "res", "basis")}
        self.laws = []
        self.lives = 0

    def to_json(self):
        return dict(concrete=self.concrete, templates=self.templates, fam=self.fam, laws=self.laws, lives=self.lives)

    def n_floats(self):
        return 2 * len(self.templates) + len(self.concrete) + 2 * len(self.fam)


_TOK = re.compile(r"\s*(prod|mem[0-9.]+|gate|o\d+|act\d+|X\d+|A\d+|q\d+|1|>|\(|\)|,)")


def parse_sig(s):
    toks = _TOK.findall(s)
    pos = [0]

    def nxt():
        t = toks[pos[0]]; pos[0] += 1; return t

    def expr():
        t = nxt()
        if t == "prod":
            nxt(); a = expr(); nxt(); b = expr(); nxt(); return ("prod", a, b)
        if t.startswith("mem"):
            lam = float(t[3:]); nxt(); a = expr(); nxt(); return ("mem", lam, a)
        if t == "gate":
            nxt(); a = expr(); nxt(); q = nxt(); nxt(); src = expr(); nxt(); return ("gate", a, int(q[1:]), src)
        return ("leaf", t)

    return expr()


# =============================================================== the Core
DEFAULT_CFG = dict(
    families=("prod", "tanh", "mem", "gate"),
    rounds=(2, 4, 6, 8, 10, 13, 16, 20, 25, 30, 35, 40, 50, 60, 70, 80),
    S_full=6, gamma_sel=0.03, gamma_adm=0.02, adm_min_eps=2, k_sel=3, max_coords=24,
    lam_menu=(0.0, 0.5, 0.8, 0.95), n_tanh=24, ridge_grid=(1e-6, 1e-4, 1e-2), max_deg=3,
    lib_mode="none", lib_first=True, mode_policy="auto",
)


class LoomCore:
    def __init__(self, d_o, m, seed, cfg=None, library=None):
        self.cfg = dict(DEFAULT_CFG); self.cfg.update(cfg or {})
        self.d_o, self.m = d_o, m
        self.rng = np.random.default_rng(seed)
        self.lift = LiftSet(d_o, m)
        self.eps = []
        self.shadows = []            # dict(coords, fam, born_ep, sel_gain, template)
        self.library = library if library is not None else Library()
        self.ridge = 1e-4
        self.log = []                # P17-style event log
        self.cpu = CPU()
        self.n_screen = 0; self.n_full = 0; self.n_rounds = 0
        self.templates_tried = set()
        self.fam_outcomes = {f: [0, 0] for f in ("prod", "tanh", "mem", "gate", "res", "basis")}
        self.law_registry = []

    # ------------------------------------------------------------ experience
    def observe_episode(self, ep):
        with self.cpu:
            e = dict(O=ep["O"], A=ep["A"], prop=ep["prop"])
            e["Psi"] = self.lift.eval_episode(e["O"], e["A"])
            self.eps.append(e)
            if len(self.eps) in self.cfg["rounds"] and self.cfg["families"]:
                self.grammar_round()

    def obs_sd(self, eps=None):
        eps = self.eps if eps is None else eps
        O = np.vstack([e["O"] for e in eps])
        return O.std(0) + 1e-6

    # ------------------------------------------------------------ fitting / evaluation on own data
    def _fit(self, lift, eps, cols=None, ridge=None):
        X, Y, A = stack_transitions(eps, cols)
        tgt = lift.tgt_idx()
        K = fit_ops(X, Y[:, tgt], A, self.m, self.ridge if ridge is None else ridge)
        return Predictor(lift, K, "linear", self.obs_sd())

    def _kerr(self, pred, eps, k, cols=None, modes=("linear", "relift")):
        if cols is not None:
            eps = [dict(O=e["O"], A=e["A"], Psi=e["Psi"][:, cols]) for e in eps]
        P0, FA, FO = kstep_items(eps, k, rng=self.rng)
        if len(P0) == 0:
            return {md: np.inf for md in modes}
        return {md: nmse(pred.rollout(P0, FA, md), FO, pred.obs_sd) for md in modes}

    def _split(self, eps):
        return split_eps(eps)

    def _with_cols(self, eps, newcols_list):
        return [dict(O=e["O"], A=e["A"], Psi=np.hstack([e["Psi"], nc]) if nc.size else e["Psi"]) for e, nc in zip(eps, newcols_list)]

    def _cand_cols(self, cand_coords, eps, lift_after):
        """Columns for a block of new coordinates (coords reference indices in lift_after)."""
        base_d = self.lift.d
        out = []
        if cand_coords and all(c.kind == "res" for c in cand_coords) and len({id(c.args[0]) for c in cand_coords}) == 1:
            blk = cand_coords[0].args[0]; units = [c.args[1] for c in cand_coords]
            return [LiftSet.res_series(blk, e["O"], e["A"])[:, units] for e in eps]
        for e in eps:
            P = e["Psi"]
            cols = []
            for c in cand_coords:
                Pc = np.hstack([P] + [np.array(cols).T]) if cols else P
                cols.append(lift_after.col_for(c, e["O"], e["A"], Pc))
            out.append(np.array(cols).T)
        return out

    # ------------------------------------------------------------ candidate generation
    def _degree(self, k):
        c = self.lift.coords[k]
        if c.kind == "obs":
            return 1
        if c.kind == "prod":
            return self._degree(c.args[0]) + self._degree(c.args[1])
        return 2

    def _mk(self, kind, args, sig, origin="grammar"):
        return Coord(kind, args, sig, born=len(self.eps), origin=origin)

    def _gen_family(self, fam, Odata):
        L = self.lift; sigs = L.sigs(); C = []
        meas = [k for k in L.meas_idx() if L.coords[k].kind in ("obs", "prod", "tanh", "quad")]
        if fam == "prod":
            for ii, p in enumerate(meas):
                for q in meas[ii:]:
                    if self._degree(p) + self._degree(q) > self.cfg["max_deg"]:
                        continue
                    s = "prod(" + ",".join(sorted([L.coords[p].sig, L.coords[q].sig])) + ")"
                    if s not in sigs:
                        C.append(dict(fam="prod", coords=[self._mk("prod", (p, q), s)]))
        elif fam == "mem":
            srcs = [("coord", k) for k in L.meas_idx() if L.coords[k].kind != "const"] + [("act", b) for b in range(self.m)]
            for lam in self.cfg["lam_menu"]:
                for src in srcs:
                    ss = L.coords[src[1]].sig if src[0] == "coord" else f"act{src[1]}"
                    if src[0] == "act" and lam == 0.0:
                        continue  # previous-action indicator is a weak duplicate of operator choice
                    s = f"mem{lam:g}({ss})"
                    if s not in sigs:
                        C.append(dict(fam="mem", coords=[self._mk("mem", (lam, src), s)]))
        elif fam == "tanh":
            mu = Odata.mean(0); sd = Odata.std(0) + 1e-6
            for r in range(self.cfg["n_tanh"]):
                w = self.rng.normal(0, 1.0, self.d_o) * self.rng.choice([0.7, 1.5])
                b = self.rng.uniform(-1.5, 1.5)
                s = f"tanh#{len(self.eps)}_{r}"
                C.append(dict(fam="tanh", coords=[self._mk("tanh", (w, b, mu, sd), s)]))
        elif fam == "res":
            n_have = len(L.res_groups())
            if n_have >= self.cfg.get("max_res_blocks", 2):
                return C
            mu = Odata.mean(0); sd = Odata.std(0) + 1e-6
            for r in range(self.cfg.get("n_res_cands", 3)):
                N = self.cfg.get("res_N", 50)
                rho = self.rng.choice([0.6, 0.9]); ins = self.rng.choice([0.5, 1.5]); leak = self.rng.choice([0.4, 1.0])
                W = self.rng.normal(0, 1, (N, N)) * (self.rng.random((N, N)) < 0.2)
                W *= rho / (np.max(np.abs(np.linalg.eigvals(W))) + 1e-9)
                U = self.rng.uniform(-1, 1, (N, self.d_o + self.m)) * ins
                blk = dict(id=f"R{len(self.eps)}_{r}", N=N, W=W, U=U, b=self.rng.uniform(-0.2, 0.2, N), leak=float(leak),
                           mu=mu, sd=sd, m=self.m, rho=float(rho), ins=float(ins))
                C.append(dict(fam="res", coords=[self._mk("res", (blk, u), f"res{blk['id']}[{u}]") for u in range(N)]))
        elif fam == "basis":
            mu = Odata.mean(0); sd = Odata.std(0) + 1e-6
            for r in range(2):
                sc = [0.7, 1.5][r]
                blk = []
                for j in range(self.cfg.get("basis_K", 16)):
                    w = self.rng.normal(0, 1.0, self.d_o) * sc; b = self.rng.uniform(-1.5, 1.5)
                    blk.append(self._mk("tanh", (w, b, mu, sd), f"basis#{len(self.eps)}_{r}[{j}]"))
                C.append(dict(fam="basis", coords=blk))
        elif fam == "gate":
            for i in range(self.d_o):
                for qq in (25, 50, 75):
                    thr = float(np.quantile(Odata[:, i], qq / 100))
                    for src in [0] + [1 + j for j in range(self.d_o)]:
                        s = f"gate(o{i}>q{qq},{L.coords[src].sig})"
                        if s not in sigs:
                            C.append(dict(fam="gate", coords=[self._mk("gate", (i, thr, src), s)]))
        return C

    def _build_from_expr(self, expr, binding, Odata, new_coords, sig_index):
        """Instantiate a parsed (template or concrete) expression; returns coordinate index in the extended lift."""
        kind = expr[0]
        if kind == "leaf":
            t = expr[1]
            if t.startswith("X"):
                t = f"o{binding['X'][int(t[1:])]}"
            elif t.startswith("A"):
                t = f"act{binding['A'][int(t[1:])]}"
            if t == "1":
                return 0
            if t.startswith("act"):
                return ("act", int(t[3:]))
            i = int(t[1:])
            if i >= self.d_o:
                raise KeyError
            return sig_index[f"o{i}"]
        if kind == "prod":
            a = self._build_from_expr(expr[1], binding, Odata, new_coords, sig_index)
            b = self._build_from_expr(expr[2], binding, Odata, new_coords, sig_index)
            sa = self._sig_at(a, new_coords); sb = self._sig_at(b, new_coords)
            s = "prod(" + ",".join(sorted([sa, sb])) + ")"
            if s in sig_index:
                return sig_index[s]
            idx = self.lift.d + len(new_coords)
            new_coords.append(self._mk("prod", (a, b), s, origin="library")); sig_index[s] = idx
            return idx
        if kind == "mem":
            lam = expr[1]
            a = self._build_from_expr(expr[2], binding, Odata, new_coords, sig_index)
            src = a if isinstance(a, tuple) else ("coord", a)
            ss = f"act{src[1]}" if src[0] == "act" else self._sig_at(src[1], new_coords)
            s = f"mem{lam:g}({ss})"
            if s in sig_index:
                return sig_index[s]
            idx = self.lift.d + len(new_coords)
            new_coords.append(self._mk("mem", (lam, src), s, origin="library")); sig_index[s] = idx
            return idx
        if kind == "gate":
            ax = self._build_from_expr(expr[1], binding, Odata, new_coords, sig_index)
            i = ax - 1
            qq = expr[2]
            src = self._build_from_expr(expr[3], binding, Odata, new_coords, sig_index)
            s = f"gate(o{i}>q{qq},{self._sig_at(src, new_coords)})"
            if s in sig_index:
                return sig_index[s]
            thr = float(np.quantile(Odata[:, i], qq / 100))
            idx = self.lift.d + len(new_coords)
            new_coords.append(self._mk("gate", (i, thr, src), s, origin="library")); sig_index[s] = idx
            return idx
        raise ValueError(expr)

    def _sig_at(self, idx, new_coords):
        if isinstance(idx, tuple):
            return f"act{idx[1]}"
        if idx < self.lift.d:
            return self.lift.coords[idx].sig
        return new_coords[idx - self.lift.d].sig

    def _gen_library(self, Odata):
        mode = self.cfg["lib_mode"]
        C = []
        if mode == "none":
            return C
        L = self.lift
        base_index = {c.sig: k for k, c in enumerate(L.coords)}
        if mode == "concrete":
            items = [(s, None) for s in sorted(self.library.concrete, key=lambda s: -self.library.concrete[s])]
        else:
            items = []
            for ts, st in sorted(self.library.templates.items(), key=lambda kv: -(kv[1]["succ"] + 1) / (kv[1]["trials"] + 2)):
                nX = len(set(re.findall(r"X\d+", ts))); nA = len(set(re.findall(r"A\d+", ts)))
                for bx in itertools.permutations(range(self.d_o), nX):
                    for ba in itertools.permutations(range(self.m), nA):
                        items.append((ts, dict(X=list(bx), A=list(ba))))
        for s, binding in items:
            try:
                expr = parse_sig(s)
                new = []
                idx = self._build_from_expr(expr, binding or dict(X=[], A=[]), Odata, new, dict(base_index))
            except (KeyError, IndexError, ValueError):
                continue
            if not new:
                continue
            C.append(dict(fam="lib", coords=new, template=template_of(new[-1].sig), libsig=s))
        # de-duplicate by final signature
        seen, out = set(), []
        for c in C:
            key = c["coords"][-1].sig
            if key not in seen:
                seen.add(key); out.append(c)
        return out

    # ------------------------------------------------------------ screening and full evaluation
    def _screen(self, cands, tr, base_pred):
        X, Y, A = stack_transitions(tr)
        # residual of one-step observation prediction (computed per action, then re-assembled)
        Rfull = np.zeros((len(X), self.d_o))
        for b in range(self.m):
            idx = A == b
            if idx.any():
                Rfull[idx] = Y[idx][:, 1:1 + self.d_o] - (X[idx] @ base_pred.K[b])[:, base_pred.obs_pos]
        Rn = Rfull / base_pred.obs_sd
        tot = float((Rn ** 2).sum()) + 1e-12
        Qs = {}
        for b in range(self.m):
            idx = A == b
            if idx.sum() > X.shape[1]:
                Qs[b] = (idx, np.linalg.qr(X[idx])[0])
        scores = []
        for c in cands:
            cols = self._cand_cols(c["coords"], tr, self._lift_after(c["coords"]))
            F = np.vstack([cc[:-1] for cc in cols])
            g = 0.0
            for b, (idx, Q) in Qs.items():
                Fb = F[idx]; Fp = Fb - Q @ (Q.T @ Fb)
                Gm = Fp.T @ Fp + 1e-9 * np.eye(Fp.shape[1])
                proj = Fp @ np.linalg.solve(Gm, Fp.T @ Rn[idx])
                g += float((proj ** 2).sum())
            scores.append(g / tot)
            self.n_screen += 1
        return np.array(scores)

    def _lift_after(self, new_coords):
        L = self.lift.copy(); L.coords = L.coords + list(new_coords); return L

    def _full_eval(self, cand, tr, va, base_err):
        L2 = self._lift_after(cand["coords"])
        tr2 = self._with_cols(tr, self._cand_cols(cand["coords"], tr, L2))
        va2 = self._with_cols(va, self._cand_cols(cand["coords"], va, L2))
        pred = Predictor(L2, fit_ops(*self._xy(tr2, L2), self.m, self.ridge), "linear", self.obs_sd())
        errs = self._kerr(pred, va2, self.cfg["k_sel"])
        self.n_full += 1
        e = min(errs.values())
        return (base_err - e) / base_err, e, errs

    def _xy(self, eps, lift):
        X, Y, A = stack_transitions(eps)
        return X, Y[:, lift.tgt_idx()], A

    # ------------------------------------------------------------ the grammar round
    def grammar_round(self):
        self.n_rounds += 1
        n_ep = len(self.eps)
        # (1) prospective admission of SHADOW candidates (evaluated only on data that arrived after birth)
        keep = []
        for sh in self.shadows:
            if n_ep - sh["born_ep"] < self.cfg["adm_min_eps"]:
                keep.append(sh); continue
            pre, post = self.eps[: sh["born_ep"]], self.eps[sh["born_ep"]:]
            # coordinates may need re-indexing if LIVE changed: rebuild through signatures when possible
            coords = self._rebase(sh)
            if coords is None:
                self.log.append(dict(ep=n_ep, ev="shadow_dropped", sig=sh["sig"])); continue
            base = self._fit(self.lift, pre)
            e0 = min(self._kerr(base, post, self.cfg["k_sel"]).values())
            L2 = self._lift_after(coords)
            pre2 = self._with_cols(pre, self._cand_cols(coords, pre, L2))
            post2 = self._with_cols(post, self._cand_cols(coords, post, L2))
            p2 = Predictor(L2, fit_ops(*self._xy(pre2, L2), self.m, self.ridge), "linear", self.obs_sd())
            e1 = min(self._kerr(p2, post2, self.cfg["k_sel"]).values())
            gain = (e0 - e1) / e0
            fam = sh["fam"] if sh["fam"] != "lib" else self._fam_of(coords[-1])
            if gain >= self.cfg["gamma_adm"]:
                self._promote(coords)
                self.fam_outcomes[fam][0] += 1
                self.log.append(dict(ep=n_ep, ev="PROMOTE", sig=coords[-1].sig, sigs=[c.sig for c in coords], fam=sh["fam"], gain_prospective=gain,
                                     gain_selection=sh["sel_gain"], template=sh.get("template"),
                                     audit=dict(born_ep=sh["born_ep"], n_pre=len(pre), n_post=len(post))))
            else:
                self.fam_outcomes[fam][1] += 1
                self.log.append(dict(ep=n_ep, ev="REJECT", sig=coords[-1].sig, fam=sh["fam"], gain_prospective=gain,
                                     gain_selection=sh["sel_gain"], template=sh.get("template"),
                                     audit=dict(born_ep=sh["born_ep"], n_pre=len(pre), n_post=len(post))))
        self.shadows = keep
        if sum(1 for c in self.lift.coords if c.kind != "res") >= self.cfg["max_coords"]:
            return
        # (2) defect detection + generation on pre-birth data
        tr, va = self._split(self.eps)
        if len(tr) == 0:
            return
        Odata = np.vstack([e["O"] for e in tr])
        # choose ridge for this round on the LIVE system
        best = None
        for rg in self.cfg["ridge_grid"]:
            p = self._fit(self.lift, tr, ridge=rg)
            e = min(self._kerr(p, va, self.cfg["k_sel"]).values())
            if best is None or e < best[0]:
                best = (e, rg, p)
        base_err, self.ridge, base_pred = best
        pending = {sh["sig"] for sh in self.shadows}
        pools = []
        if self.cfg["lib_mode"] != "none":
            lib = [c for c in self._gen_library(Odata) if c["coords"][-1].sig not in pending]
            for c in lib:
                if c.get("template"):
                    self.templates_tried.add(c["template"])
            if lib:
                pools.append(("library", lib))
        gen = []
        for fam in self.cfg["families"]:
            gen += [c for c in self._gen_family(fam, Odata) if c["coords"][-1].sig not in pending]
        pools.append(("grammar", gen))
        defect = {}
        for pname, pool in pools:
            if not pool:
                continue
            sc = self._screen(pool, tr, base_pred)
            for fam in set(c["fam"] for c in pool):
                defect[f"{pname}:{fam}"] = float(max(s for s, c in zip(sc, pool) if c["fam"] == fam))
            # bandit (Thompson) weighting over families / templates: proposal learning M2
            theta = np.array([self._theta(c) for c in pool])
            order = np.argsort(-(sc * theta))[: self.cfg["S_full"]]
            results = []
            for i in order:
                if sc[i] <= 1e-4:
                    continue
                g, e, errs = self._full_eval(pool[i], tr, va, base_err)
                results.append((g, i, errs))
            results.sort(key=lambda r: -r[0])
            chosen = []
            for g, i, errs in results:
                if g < self.cfg["gamma_sel"]:
                    break
                fam = pool[i]["fam"]
                if any(pool[j]["fam"] == fam for _, j, _ in chosen) or len(chosen) >= 2:
                    continue
                chosen.append((g, i, errs))
            for g, i, errs in chosen:
                c = pool[i]
                self.shadows.append(dict(coords=c["coords"], fam=c["fam"], born_ep=n_ep, sel_gain=g,
                                         sig=c["coords"][-1].sig, base_sigs=[cc.sig for cc in self.lift.coords],
                                         template=c.get("template")))
                self.log.append(dict(ep=n_ep, ev="SHADOW", sig=c["coords"][-1].sig, fam=c["fam"], sel_gain=g,
                                     pool=pname, modes=errs))
            if pname == "library" and chosen and self.cfg["lib_first"]:
                break  # library-first: skip the open grammar pool this round
        self.log.append(dict(ep=n_ep, ev="ROUND", d=self.lift.d, base_err=base_err, ridge=self.ridge, defect=defect))

    def _fam_of(self, c):
        return c.kind if c.kind in self.fam_outcomes else "prod"

    def _fam_key(self, sh):
        return sh["fam"] if sh["fam"] != "lib" else None

    def _theta(self, c):
        if c["fam"] == "lib":
            st = self.library.templates.get(c.get("template"), dict(succ=0, trials=0))
            return self.rng.beta(st["succ"] + 1, st["trials"] - st["succ"] + 1)
        a, b = self.library.fam.get(c["fam"], [1.0, 1.0])
        return self.rng.beta(a, b)

    def _rebase(self, sh):
        """Re-express a shadow block against the current LIVE lift (indices may have shifted)."""
        cur = [c.sig for c in self.lift.coords]
        if cur[: len(sh["base_sigs"])] == sh["base_sigs"]:
            # LIVE only grew at the end: new coords' indices into the block need shifting
            shift = len(cur) - len(sh["base_sigs"])
            if shift == 0:
                return sh["coords"]
            out = []
            old_d = len(sh["base_sigs"])
            for c in sh["coords"]:
                if c.sig in cur:
                    return None
                args = c.args
                def sh_idx(i):
                    return i + shift if (isinstance(i, int) and i >= old_d) else i
                if c.kind == "prod":
                    args = (sh_idx(args[0]), sh_idx(args[1]))
                elif c.kind == "mem" and args[1][0] == "coord":
                    args = (args[0], ("coord", sh_idx(args[1][1])))
                elif c.kind == "gate":
                    args = (args[0], args[1], sh_idx(args[2]))
                out.append(Coord(c.kind, args, c.sig, c.born, c.origin))
            return out
        return None

    def _promote(self, coords):
        if coords and all(c.kind == "res" for c in coords):
            cols = self._cand_cols(coords, self.eps, None)
            for e, cc in zip(self.eps, cols):
                e["Psi"] = np.hstack([e["Psi"], cc])
            self.lift.coords.extend(coords)
            return
        for c in coords:
            for e in self.eps:
                e["Psi"] = np.hstack([e["Psi"], self.lift.col_for(c, e["O"], e["A"], e["Psi"])[:, None]])
            self.lift.coords.append(c)

    # ------------------------------------------------------------ checkpoint: choose rollout mode, refit
    def checkpoint(self, mode_policy=None):
        with self.cpu:
            mode_policy = self.cfg["mode_policy"] if mode_policy is None else mode_policy
            tr, va = self._split(self.eps)
            best = None
            for rg in self.cfg["ridge_grid"]:
                p = self._fit(self.lift, tr, ridge=rg)
                errs = self._kerr(p, va, 5)
                for md, e in errs.items():
                    if best is None or e < best[0]:
                        best = (e, rg, md)
            _, rg, md = best
            if mode_policy in ("linear", "relift"):
                md = mode_policy
            pred = self._fit(self.lift, self.eps, ridge=rg)
            pred.mode = md
            return pred

    def predict(self, pred, ev, mode=None):
        P0 = np.array([self.lift.eval_episode(O, A)[-1] for O, A in zip(ev["ctxO"], ev["ctxA"])])
        return pred.rollout(P0, ev["futA"], mode)

    def model_floats(self):
        d, q = self.lift.d, len(self.lift.tgt_idx())
        par = 0
        for c in self.lift.coords:
            if c.kind == "tanh":
                par += self.d_o * 3 + 1
            elif c.kind in ("prod", "gate", "mem"):
                par += 2
            elif c.kind == "res":
                blk = c.args[0]
                par += int((blk["W"][c.args[1]] != 0).sum()) + blk["U"].shape[1] + 2
        return self.m * d * q + par

    # ------------------------------------------------------------ law extraction (EXTRACT-LAW, LAW-LIFT)
    def extract_laws(self, pred=None):
        out = []
        pred = pred if pred is not None else self._fit(self.lift, self.eps)
        out.append(dict(source="LIVE", **self._invariant(pred)))
        # LAW-LIFT: temporary analysis system with all degree-2 observation monomials
        L = LiftSet(self.d_o, self.m)
        pairs = [(i, j) for i in range(self.d_o) for j in range(i, self.d_o)]
        for (i, j) in pairs:
            L.coords.append(Coord("prod", (1 + i, 1 + j), "prod(" + ",".join(sorted([f"o{i}", f"o{j}"])) + ")"))
        eps2 = [dict(O=e["O"], A=e["A"], Psi=L.eval_episode(e["O"], e["A"])) for e in self.eps]
        X, Y, A = stack_transitions(eps2)
        p2 = Predictor(L, fit_ops(X, Y[:, L.tgt_idx()], A, self.m, 1e-6), "linear", self.obs_sd())
        inv = self._invariant(p2)
        inv["pairs"] = pairs
        out.append(dict(source="LAW_LIFT_deg2", **inv))
        return out

    def _invariant(self, pred):
        Ts = pred.transition_matrices()
        d = Ts[0].shape[0]
        B = np.vstack([T.T - np.eye(d) for T in Ts])
        c0 = B[:, :1]
        Pc = np.eye(B.shape[0]) - c0 @ np.linalg.pinv(c0)
        _, sv, Vt = np.linalg.svd(Pc @ B[:, 1:])
        w = Vt[-1]
        return dict(w=w, sv_min=float(sv[-1]), sv_next=float(sv[-2]) if len(sv) > 1 else float("nan"),
                    sigs=[c.sig for c in pred.lift.coords[1:]], lift=pred.lift)

    def tensor_laws(self, pred):
        """TLX: degree-2 invariants read directly from the learned operators, no refitting.
        With E[Psi'] = T_a Psi (closed, deterministic part), Psi'(x)Psi' = (T_a (x) T_a)(Psi (x) Psi) up to a
        noise term in the constant direction; quadratic laws q = Psi^T W Psi with W symmetric satisfy
        sym(T_a^T W T_a) = W (+ const). Solved over the symmetric subspace (antisymmetric W are identically 0)."""
        Ts = pred.transition_matrices()
        d = Ts[0].shape[0]
        keep = [k for k in range(d) if pred.lift.coords[k].kind != "res"]
        Ts = [T[np.ix_(keep, keep)] for T in Ts]; d = len(keep)
        pairs = [(i, j) for i in range(d) for j in range(i, d)]
        S = np.zeros((d * d, len(pairs)))
        for c, (i, j) in enumerate(pairs):
            S[i * d + j, c] += 1.0 if i == j else 0.5
            S[j * d + i, c] += 0.0 if i == j else 0.5
        rows = [S.T @ (np.kron(T, T).T - np.eye(d * d)) @ S for T in Ts]
        B = np.vstack(rows)
        c0 = B[:, :1]                      # the (0,0) pair = constant 1*1 is the trivial invariant
        Pc = np.eye(B.shape[0]) - c0 @ np.linalg.pinv(c0)
        _, sv, Vt = np.linalg.svd(Pc @ B[:, 1:])
        v = np.concatenate([[0.0], Vt[-1]])
        W = (S @ v).reshape(d, d)
        return dict(W=W, keep=keep, sv_min=float(sv[-1]), sv_next=float(sv[-2]), lift=pred.lift,
                    sigs=[f"{pred.lift.coords[keep[i]].sig}*{pred.lift.coords[keep[j]].sig}" for (i, j) in pairs])

    def test_tensor_law(self, law, eps):
        L, W, keep = law["lift"], law["W"], law["keep"]
        vals = []
        for e in eps:
            P = L.eval_episode(e["O"], e["A"])[:, keep]
            vals.append(np.einsum("ti,ij,tj->t", P, W, P))
        vals = np.array(vals)
        return float(vals.var(axis=1).mean() / (vals.mean(axis=1).var() + 1e-12))

    def test_law(self, law, eps):
        """Prospective test on episodes that arrived after extraction: within/across-episode variance ratio."""
        L = law["lift"]; w = law["w"]
        vals = []
        for e in eps:
            P = L.eval_episode(e["O"], e["A"])[:, 1:]
            vals.append(P @ w)
        vals = np.array(vals)
        within = vals.var(axis=1).mean(); across = vals.mean(axis=1).var()
        return float(within / (across + 1e-12))

    # ------------------------------------------------------------ life end: ABSTRACT into the library
    def end_life(self):
        lib = self.library
        lib.lives += 1
        live = [c for c in self.lift.coords if c.kind not in ("const", "obs")]
        live_templates = set()
        for c in live:
            if c.kind in ("tanh", "quad", "res"):
                continue
            lib.concrete[c.sig] = lib.concrete.get(c.sig, 0) + 1
            live_templates.add(template_of(c.sig))
        for t in self.templates_tried | live_templates:
            st = lib.templates.setdefault(t, dict(succ=0, trials=0))
            st["trials"] += 1
            if t in live_templates:
                st["succ"] += 1
        for f, (s, fl) in self.fam_outcomes.items():
            lib.fam[f][0] += s; lib.fam[f][1] += fl
        return dict(live=[c.sig for c in live], templates_formed=sorted(live_templates))
