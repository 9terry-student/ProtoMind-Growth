"""Recursive composition of admitted knowledge into new functional coordinates (R006 §8 'new operation structure').

R003-R005 coordinates were instances of human-given grammar families applied to raw observations. Here admitted
(LIVE) coordinates themselves become arguments of the grammar:
    cprod(u, v)     u_t * v_t          u, v in {LIVE coordinates} U {raw x_i}, at least one LIVE coordinate
    cmem(l, u)      m_t = l m_{t-1} + (1 - l) u_t     memory of a LIVE coordinate (e.g. memory of x0^2)
    cgate(u, j)     x_j * sigmoid(4 u_t)              gate driven by a LIVE coordinate
Depth = 1 + max depth of the arguments (grammar coordinates on raw x have depth 1). Composites are SHADOW
candidates screened and admitted by the same FWL screening and prequential ledger as every other coordinate; a
composite whose argument loses LIVE status is removed with it (dependency). This is a NEW COMPOSITION of existing
operations, not the discovery of a new primitive operation.
install() patches kcloom.knowledge / kcloom.grammar inside the running process only (the R005 files are unchanged):
  * Lift -> CLift (evaluates composites in order; composite states follow their argument)
  * candidates -> candidates + composites over the current LIVE lift (passed by KnowledgeCore.grammar_round)
Provenance: EXTERNAL_RESEARCH_AGENT (R006); composite instances CORE_GENERATED."""
import numpy as np
import torch
from kcloom import grammar as G
from kcloom.grammar import Coord, meas_value, POLES

COMP_KINDS = ("cprod", "cmem", "cgate")


def depth(c, by_sig):
    if c.kind not in COMP_KINDS:
        return 1
    if any(isinstance(a, dict) for a in c.args):
        return 2
    args = [a for a in c.args if isinstance(a, str) and a in by_sig]
    return 1 + max([depth(by_sig[a], by_sig) for a in args] or [0])


class CLift(G.Lift):
    """Lift with composite coordinates. Composite arguments are referenced by signature ('x0' = raw x_0)."""

    def _ok(self):
        sigs = {c.sig for c in self.coords}
        keep = []
        for c in self.coords:
            if c.kind in COMP_KINDS and any(isinstance(a, str) and not a.startswith("x") and a not in sigs and not a.replace(".", "").isdigit() for a in c.args):
                continue                                   # argument not present -> composite cannot be evaluated
            keep.append(c)
        self.coords = keep

    def __init__(self, coords=None):
        super().__init__(coords); self._ok()

    def copy(self):
        return CLift(list(self.coords))

    def _nstate(self, c):
        return 1 if c.kind == "cmem" else c.nstate

    def init_state(self, B, dtype=torch.float64):
        return torch.zeros(B, sum(self._nstate(c) for c in self.coords), dtype=dtype)

    def _arg(self, a, x, vals):
        if isinstance(a, dict):                      # nested measurement coordinate carried inside the composite
            return meas_value(Coord(a["kind"], a["args"], "inline"), x)
        return x[:, int(a[1:])] if a.startswith("x") else vals[a]

    def _values_dict(self, x, S):
        vals = {}; j = 0
        for c in self.coords:
            if c.kind == "lagprod":
                vals[c.sig] = S[:, j + 1]; j += 2
            elif c.kind == "cmem":
                vals[c.sig] = S[:, j]; j += 1
            elif c.hist:
                vals[c.sig] = S[:, j]; j += 1
            elif c.kind == "cprod":
                vals[c.sig] = self._arg(c.args[0], x, vals) * self._arg(c.args[1], x, vals)
            elif c.kind == "cgate":
                vals[c.sig] = x[:, int(c.args[1])] * torch.sigmoid(4.0 * self._arg(c.args[0], x, vals))
            else:
                vals[c.sig] = meas_value(c, x)
        return vals

    def values(self, x, S):
        if self.k == 0:
            return x[:, :0]
        v = self._values_dict(x, S)
        return torch.stack([v[c.sig] for c in self.coords], 1)

    def advance(self, S, x_new, a_prev):
        if S.shape[1] == 0:
            return S
        cols = []; j = 0; newvals = {}
        # measurement / composite values at the new observation (needed by cmem); history first pass uses old S
        tmp = self._values_dict(x_new, S)
        for c in self.coords:
            if c.kind == "lagprod":
                i_, k_ = int(c.args[0]), int(c.args[1])
                cols.append(x_new[:, i_] * x_new[:, k_]); cols.append(S[:, j]); j += 2; continue
            if c.kind == "cmem":
                a1 = c.args[1]; l = float(c.args[0])
                if isinstance(a1, dict):
                    u = self._arg(a1, x_new, tmp)
                elif a1.startswith("x"):
                    u = x_new[:, int(a1[1:])]
                else:
                    u = newvals.get(a1, tmp.get(a1))
                v = l * S[:, j] + (1 - l) * u; cols.append(v); newvals[c.sig] = v; j += 1; continue
            if not c.hist:
                continue
            l = float(c.args[0])
            v = l * S[:, j] + (1 - l) * x_new[:, int(c.args[1])] if c.kind == "mem" else l * S[:, j] + (a_prev == int(c.args[1])).to(S.dtype)
            cols.append(v); newvals[c.sig] = v; j += 1
        return torch.stack(cols, 1)

    def episode(self, X, A):
        with torch.no_grad():
            Xt = torch.as_tensor(X, dtype=torch.float64); S = self.init_state(1)
            out = [self.values(Xt[:1], S)]
            for t in range(len(A)):
                S = self.advance(S, Xt[t + 1:t + 2], torch.tensor([int(A[t])])); out.append(self.values(Xt[t + 1:t + 2], S))
            return torch.cat(out, 0).numpy()

    def episodes(self, Xs, As):
        with torch.no_grad():
            Xt = torch.as_tensor(Xs, dtype=torch.float64); At = torch.as_tensor(As)
            S = self.init_state(Xt.shape[0]); out = [self.values(Xt[:, 0], S)]
            for t in range(Xt.shape[1] - 1):
                S = self.advance(S, Xt[:, t + 1], At[:, t]); out.append(self.values(Xt[:, t + 1], S))
            return torch.stack(out, 1).numpy()


# monkeypatch helpers: grammar hist/nstate for composite kinds
_orig_hist = Coord.hist


def _hist(self):
    return self.kind in ("mem", "amem", "lagprod", "cmem")


def _nstate(self):
    return 2 if self.kind == "lagprod" else (1 if self.kind in ("mem", "amem", "cmem") else 0)


def composite_candidates(d_o, live, existing=(), born=-1, max_depth=3):
    by = {c.sig: c for c in live}; ex = set(existing); C = []
    args = [c.sig for c in live if c.kind != "amem"]
    raw = [f"x{i}" for i in range(d_o)]
    for i, u in enumerate(args):
        if depth(by[u], by) >= max_depth:
            continue
        for v in args[i:] + raw:
            sig = f"cprod({u},{v})"
            if sig not in ex:
                C.append(Coord("cprod", (u, v), sig, born))
        for l in POLES[1:]:
            sig = f"cmem{l}({u})"
            if sig not in ex:
                C.append(Coord("cmem", (l, u), sig, born))
        for j in range(d_o):
            sig = f"cgate({u},{j})"
            if sig not in ex:
                C.append(Coord("cgate", (u, j), sig, born))
    return C


def make_core_class():
    """KnowledgeCore subclass whose grammar rounds also screen composites of the LIVE lift."""
    from kcloom import knowledge as K
    from kcloom.knowledge import KnowledgeCore, Item, SHADOW, DEFER
    from kcloom.opstats import OperatorStats
    Coord.hist = property(_hist); Coord.nstate = property(_nstate)
    K.Lift = CLift

    class CKnowledgeCore(KnowledgeCore):
        compose = True

        def __init__(self, *a, **k):
            super().__init__(*a, **k); self.lift = CLift()

        def grammar_round(self, now=None):
            now = len(self.eps) if now is None else now
            if self.mu is None or len(self.eps) < 4:
                return []
            self.n_rounds += 1
            if len(self.ledger.by_state(SHADOW, DEFER, kind="grammar")) >= self.max_shadow:
                return []
            tr = self.eps[: max(2, int(0.75 * len(self.eps)))]
            Xs, As = self._stack(self.eps); X = self.X(Xs)
            existing = [i.sig for i in self.ledger.items if i.kind == "grammar"] + self.lift.sigs()
            C = K.candidates(self.d_o, self.m, X.reshape(-1, self.d_o), self.rng, existing=existing, families=self.families, born=now)
            if self.compose:
                C += nested_candidates(self.d_o, existing=existing + [c.sig for c in C], born=now)
                if self.lift.k:
                    C += composite_candidates(self.d_o, self.lift.coords, existing=existing + [c.sig for c in C], born=now)
            if not C:
                return []
            k0 = self.lift.k
            V = CLift(self.lift.coords + C).episodes(X, As)[..., k0:]        # composites see their LIVE arguments
            keep = [j for j, c in enumerate(C) if j < V.shape[-1]]
            P, Y, A = self.psi_y_a(self.eps); T = As.shape[1]
            Vc = V[:, :T].reshape(-1, V.shape[-1]); ntr = len(tr) * T
            st = OperatorStats(P.shape[1], self.d_o, self.m, prior_prec=self.rho); st.update(P[:ntr], Y[:ntr], A[:ntr])
            Kk = st.K_scaled(self.rho); R = Y - np.einsum("nd,ndq->nq", P, Kk[A]); base = (R[ntr:] ** 2).sum()
            gains = []
            for c in range(Vc.shape[1]):
                v = (Vc[:, c] - Vc[:ntr, c].mean()) / (Vc[:ntr, c].std() + 1e-6); sse = 0.0
                for b in range(self.m):
                    kt = A[:ntr] == b; kv = A[ntr:] == b
                    if kt.sum() < 5 or kv.sum() < 1:
                        continue
                    Pt = P[:ntr][kt]
                    cw = np.linalg.lstsq(Pt.T @ Pt + 1e-6 * np.eye(Pt.shape[1]), Pt.T @ v[:ntr][kt], rcond=None)[0]
                    vt = v[:ntr][kt] - Pt @ cw; vv = v[ntr:][kv] - P[ntr:][kv] @ cw
                    beta = (vt @ R[:ntr][kt]) / (vt @ vt + 1e-3 * len(vt))
                    sse += ((R[ntr:][kv] - np.outer(vv, beta)) ** 2).sum()
                gains.append(1 - sse / base if base > 0 else 0.0)
            self.n_screen += len(C); order = np.argsort(gains)[::-1]; born = []; used = set()
            by = {c.sig: c for c in self.lift.coords + C}
            for c in order:
                if gains[c] < 0.01 or len(born) >= self.top_k:
                    break
                if C[c].kind in used and len(born) >= 1 and gains[c] < 0.05:
                    continue
                used.add(C[c].kind)
                it = Item("grammar", C[c].sig, C[c], now, meta=dict(screen_gain=float(gains[c]), depth=depth(C[c], by)))
                self.ledger.add(it, now); born.append(it)
            self.log.append(dict(ev="GRAMMAR_ROUND", t=now, n_cand=len(C), born=[b.sig for b in born], top_gain=float(gains[order[0]]),
                                 n_composite=sum(c.kind in COMP_KINDS for c in C)))
            return born

        def evaluate_open(self, now=None):
            ch = super().evaluate_open(now)
            before = self.lift.sigs(); self.lift = CLift(self.lift.coords)
            if self.lift.sigs() != before:
                self.log.append(dict(ev="DEPENDENT_REMOVED", t=now, removed=sorted(set(before) - set(self.lift.sigs()))))
                self._rebuild_stats("dependency"); ch = True
            return ch

    return CKnowledgeCore


def nested_candidates(d_o, existing=(), born=-1):
    """Depth-2 compositions of grammar operations whose inner argument is a fresh product (not yet admitted):
    cmem(l, prod(i,j)) memories of products and cprod(prod(i,j), x_k) cubic monomials."""
    ex = set(existing); C = []
    for i in range(d_o):
        for j in range(i, d_o):
            inner = dict(kind="prod", args=[i, j]); isig = f"prod({i},{j})"
            for l in POLES[1:]:
                sig = f"cmem{l}([{isig}])"
                if sig not in ex:
                    C.append(Coord("cmem", (l, inner), sig, born))
            for k in range(d_o):
                sig = f"cprod([{isig}],x{k})"
                if sig not in ex and not (k < j):
                    C.append(Coord("cprod", (inner, f"x{k}"), sig, born))
    return C


_installed = {"on": False}


def install():
    """Inside this process: KnowledgeCore uses CLift and proposes composites of its LIVE coordinates."""
    if _installed["on"]:
        return
    from kcloom import knowledge as K
    Coord.hist = property(_hist); Coord.nstate = property(_nstate)
    K.Lift = CLift; G.Lift = CLift
    base_cand = K.candidates

    def cand(d_o, m, X, rng, existing=(), families=None, born=-1):
        C = base_cand(d_o, m, X, rng, existing=existing, families=families, born=born)
        live = _installed.get("live", [])
        C += composite_candidates(d_o, live, existing=list(existing) + [c.sig for c in C], born=born)
        return C
    K.candidates = cand
    orig_round = K.KnowledgeCore.grammar_round

    def round_(self, now=None):
        _installed["live"] = list(self.lift.coords)
        return orig_round(self, now)
    K.KnowledgeCore.grammar_round = round_
    orig_eval = K.KnowledgeCore.evaluate_open

    def eval_(self, now=None):
        ch = orig_eval(self, now)
        self.lift = CLift(self.lift.coords)              # drop composites whose argument left the lift
        return ch
    K.KnowledgeCore.evaluate_open = eval_
    _installed["on"] = True
