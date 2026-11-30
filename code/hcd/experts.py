"""Step-function experts for KC-LOOM-P.

Every expert is a predictor of the next observation that can be rolled forward from any context. All experts
share one interface so that (a) whole-trajectory mixtures, (b) per-action composites (different experts drive
different actions inside one rollout) and (c) hypothesis disagreement (HCD) are computed by the same code.

  start(ctxO, ctxA)            teacher-forced state after the context (raw observations, (N, c+1, d_o); (N, c))
  incr(state, x, a)            predicted raw increment dx (N, d_o) and an auxiliary object
  advance(state, aux, x, xn, a) state after the step to xn (xn may come from another expert: shared rollout)
  pred_var(state, x, a)        predictive variance of the increment (N,) in raw units^2 (posterior of K_a)
  update(O, A)                 add one Core episode to the expert's sufficient statistics (closed-form part)

Experts implemented
  LinStats   closed form on Psi = [1, x, L(x)] for a grammar Lift L (knowledge-only system; fixed RPI bank;
             context-specific copies). Online OperatorStats (R005), ridge rho*n_a (R004 convention).
  KCExpert   closed form on the KC v2 learned coordinates Psi = [1, x, L, z, h] or a column subset (full / ind)
             of a trained kcloom.model.KCModel. The KCModel's gradient parameters are frozen inside the expert;
             only the per-action readout statistics are updated per episode.
  GRUExpert  kcloom.baselines.GRUWM (no closed-form part; changes only when retrained).
Provenance: EXTERNAL_RESEARCH_AGENT (R006)."""
import numpy as np
import torch
from kcloom.grammar import Lift, Coord, POLES
from kcloom.opstats import OperatorStats

DT = torch.float64


def rpi_bank(d_o, m, poles=POLES):
    """Fixed long-memory bank (OMEGA v4.2 RPI decay states + action integrators), EXTERNAL_DESIGN."""
    C = [Coord("mem", (l, i), f"rpi_mem{l}({i})", provenance="EXTERNAL_DESIGN") for l in poles for i in range(d_o)]
    C += [Coord("amem", (l, b), f"rpi_amem{l}(a{b})", provenance="EXTERNAL_DESIGN") for l in poles for b in range(m)]
    return Lift(C)


class LinStats:
    """Closed-form per-action operator on [1, x_std, L_std] with online sufficient statistics."""
    kind = "closed_form"

    def __init__(self, name, d_o, m, mu, sd, lift=None, rho=1e-3, Lnorm=None):
        self.name, self.d_o, self.m, self.mu, self.sd, self.rho = name, d_o, m, np.asarray(mu), np.asarray(sd), rho
        self.lift = lift.copy() if lift is not None else Lift()
        self.Lmu, self.Lsd = Lnorm if Lnorm is not None else (np.zeros(self.lift.k), np.ones(self.lift.k))
        self.d = 1 + d_o + self.lift.k
        self.st = OperatorStats(self.d, d_o, m, prior_prec=rho)
        self._K = None; self.n_eps = 0

    # ---------- coordinates
    def _psi(self, x, S):
        parts = [torch.ones(x.shape[0], 1, dtype=DT), x]
        if self.lift.k:
            parts.append((self.lift.values(x, S) - torch.as_tensor(self.Lmu)) / torch.as_tensor(self.Lsd))
        return torch.cat(parts, 1)

    def psi_episode(self, O, A):
        with torch.no_grad():
            X = torch.as_tensor((np.asarray(O) - self.mu) / self.sd, dtype=DT); At = torch.as_tensor(np.asarray(A))
            S = self.lift.init_state(1); P = [self._psi(X[:1], S)]
            for t in range(len(A)):
                S = self.lift.advance(S, X[t + 1:t + 2], At[t:t + 1]); P.append(self._psi(X[t + 1:t + 2], S))
            P = torch.cat(P, 0).numpy()
        Xn = X.numpy()
        return P[:-1], Xn[1:] - Xn[:-1], np.asarray(A, int)

    def set_Lnorm_from(self, eps):
        if self.lift.k == 0:
            return
        V = []
        for e in eps:
            X = (e["O"] - self.mu) / self.sd
            V.append(self.lift.episode(X, e["A"]))
        V = np.vstack(V); self.Lmu, self.Lsd = V.mean(0), V.std(0) + 1e-3

    def update(self, O, A):
        P, Y, A_ = self.psi_episode(O, A)
        self.st.update(P, Y, A_); self._K = None; self.n_eps += 1

    def rebuild(self, eps):
        self.st = OperatorStats(self.d, self.d_o, self.m, prior_prec=self.rho); self.n_eps = 0
        for e in eps:
            self.update(e["O"], e["A"])

    def K(self):
        if self._K is None:
            self._K = torch.as_tensor(self.st.K_scaled(self.rho))
        return self._K

    def ready(self):
        return self.st.n.min() >= 3

    # ---------- step interface
    def start(self, ctxO, ctxA):
        with torch.no_grad():
            X = torch.as_tensor((np.asarray(ctxO) - self.mu) / self.sd, dtype=DT); A = torch.as_tensor(np.asarray(ctxA))
            S = self.lift.init_state(X.shape[0])
            for t in range(A.shape[1]):
                S = self.lift.advance(S, X[:, t + 1], A[:, t])
            return dict(S=S)

    def incr(self, state, x, a):
        with torch.no_grad():
            xs = torch.as_tensor((x - self.mu) / self.sd, dtype=DT)
            P = self._psi(xs, state["S"])
            dx = torch.einsum("bd,bdq->bq", P, self.K()[torch.as_tensor(a)]).numpy()
            return dx * self.sd, P.numpy()

    def advance(self, state, aux, x, xn, a):
        with torch.no_grad():
            xs = torch.as_tensor((xn - self.mu) / self.sd, dtype=DT)
            return dict(S=self.lift.advance(state["S"], xs, torch.as_tensor(a)))

    def pred_var(self, state, x, a, aux=None):
        P = aux if aux is not None else self.incr(state, x, a)[1]
        v = np.zeros(len(P))
        for b in np.unique(a):
            k = a == b
            v[k] = (self.st.s2(b) * self.sd ** 2).sum() * (1 + self.st.info(P[k], b))
        return v

    def to_json(self):
        return dict(name=self.name, kind=self.kind, lift=self.lift.to_json(), n_eps=self.n_eps, n_per_action=self.st.n.tolist())


class KCExpert(LinStats):
    """Closed-form readout on the coordinates of a trained KCModel (frozen gradient parameters)."""
    kind = "learned_closed_form"

    def __init__(self, name, mdl, cols, rho=1e-3):
        self.name, self.mdl, self.cols, self.rho = name, mdl, list(cols), rho
        self.d_o, self.m, self.mu, self.sd = mdl.d_o, mdl.m, mdl.mu, mdl.sd
        self.d = len(self.cols)
        self.st = OperatorStats(self.d, self.d_o, self.m, prior_prec=rho)
        self._K = None; self.n_eps = 0; self.lift = mdl.lift

    def psi_episode(self, O, A):
        mdl = self.mdl
        with torch.no_grad():
            X = torch.as_tensor(((np.asarray(O) - self.mu) / self.sd)[None], dtype=DT); At = torch.as_tensor(np.asarray(A)[None])
            Ps, _, _ = mdl.teacher(X, At)
            P = Ps[0, :-1].numpy()[:, self.cols]
        Xn = X[0].numpy()
        return P, (Xn[1:] - Xn[:-1])[:, :self.d_o], np.asarray(A, int)

    def update(self, O, A):
        P, Y, A_ = self.psi_episode(O, A)
        self.st.update(P, Y, A_); self._K = None; self.n_eps += 1

    def start(self, ctxO, ctxA):
        mdl = self.mdl
        with torch.no_grad():
            X = torch.as_tensor((np.asarray(ctxO) - self.mu) / self.sd, dtype=DT); A = torch.as_tensor(np.asarray(ctxA))
            _, Hs, Ss = mdl.teacher(X, A)
            return dict(S=Ss[:, -1], h=Hs[:, -1])

    def incr(self, state, x, a):
        mdl = self.mdl
        with torch.no_grad():
            xs = torch.as_tensor((x - self.mu) / self.sd, dtype=DT)
            P = mdl.psi(xs, state["S"], state["h"])[:, self.cols]
            dx = torch.einsum("bd,bdq->bq", P, self.K()[torch.as_tensor(a)]).numpy()[:, :self.d_o]
            return dx * self.sd, P.numpy()

    def advance(self, state, aux, x, xn, a):
        mdl = self.mdl
        with torch.no_grad():
            xs = torch.as_tensor((xn - self.mu) / self.sd, dtype=DT); at = torch.as_tensor(a)
            h = mdl.step_h(state["h"], xs, at) if mdl.kh else state["h"]
            return dict(S=mdl.lift.advance(state["S"], xs, at), h=h)

    def to_json(self):
        return dict(name=self.name, kind=self.kind, cols=self.cols, lift=self.mdl.lift.sigs(), n_eps=self.n_eps)


class GRUExpert:
    kind = "gru"

    def __init__(self, name, g):
        self.name, self.g = name, g; self.n_eps = 0

    def ready(self):
        return True

    def update(self, O, A):
        self.n_eps += 1

    def rebuild(self, eps):
        pass

    def start(self, ctxO, ctxA):
        g = self.g
        with torch.no_grad():
            X = torch.as_tensor((np.asarray(ctxO) - g.mu) / g.sd); A = torch.as_tensor(np.asarray(ctxA))
            oh = torch.nn.functional.one_hot(A, g.m).to(DT); h = torch.zeros(X.shape[0], g.kh, dtype=DT)
            for t in range(A.shape[1]):
                h = g.cell(torch.cat([X[:, t], oh[:, t]], 1), h)
            return dict(h=h)

    def incr(self, state, x, a):
        g = self.g
        with torch.no_grad():
            xs = torch.as_tensor((x - g.mu) / g.sd); oh = torch.nn.functional.one_hot(torch.as_tensor(a), g.m).to(DT)
            h = g.cell(torch.cat([xs, oh], 1), state["h"])
            return g.out(h).numpy() * g.sd, h

    def advance(self, state, aux, x, xn, a):
        return dict(h=aux)

    def pred_var(self, state, x, a, aux=None):
        return np.full(len(x), np.nan)

    def to_json(self):
        return dict(name=self.name, kind=self.kind)


def rollout(expert, ctxO, ctxA, futA):
    """Autonomous rollout of one expert. Returns (N, H, d_o) raw."""
    st = expert.start(ctxO, ctxA); x = np.asarray(ctxO)[:, -1].astype(float); out = []
    futA = np.asarray(futA)
    for j in range(futA.shape[1]):
        a = futA[:, j]
        dx, aux = expert.incr(st, x, a)
        xn = np.clip(x + dx, -1e3, 1e3)
        st = expert.advance(st, aux, x, xn, a); x = xn; out.append(xn)
    return np.stack(out, 1)


def rollout_composite(experts, choice, ctxO, ctxA, futA):
    """Shared-state rollout where action a is driven by experts[choice[a]] (per-action functional composite).
    Every expert's state is advanced with the shared predicted observation."""
    sts = [e.start(ctxO, ctxA) for e in experts]; x = np.asarray(ctxO)[:, -1].astype(float); out = []
    futA = np.asarray(futA)
    for j in range(futA.shape[1]):
        a = futA[:, j]
        incs = [e.incr(s, x, a) for e, s in zip(experts, sts)]
        dx = np.zeros_like(x)
        for b in np.unique(a):
            k = a == b; dx[k] = incs[choice[int(b)]][0][k]
        xn = np.clip(x + dx, -1e3, 1e3)
        sts = [e.advance(s, inc[1], x, xn, a) for e, s, inc in zip(experts, sts, incs)]
        x = xn; out.append(xn)
    return np.stack(out, 1)


def windows(ep, H=10, warm=10, stride=4):
    """Prequential items from one Core episode: context from the episode start (teacher forced) to s, then H steps.
    Items of different context lengths are returned as a list of equal-length groups."""
    O, A = ep["O"], ep["A"]; T = len(A)
    out = []
    for s in range(warm, T - H + 1, stride):
        out.append(dict(ctxO=O[None, :s + 1], ctxA=A[None, :s], futA=A[None, s:s + H], futO=O[None, s + 1:s + H + 1]))
    return out


class KCoreExpert:
    """Adapter: the KnowledgeCore's own closed-form system (LIVE grammar lift + online OperatorStats).
    Its statistics are updated by KnowledgeCore.observe; update() is a no-op here."""
    kind = "knowledge_closed_form"

    def __init__(self, name, kc):
        self.name, self.kc = name, kc; self.n_eps = 0

    def ready(self):
        return self.kc.stats is not None and self.kc.stats.n.min() >= 3

    def update(self, O, A):
        self.n_eps += 1

    def rebuild(self, eps):
        pass

    def _lin(self):
        kc = self.kc
        e = LinStats(self.name, kc.d_o, kc.m, kc.mu, kc.sd, lift=kc.lift, rho=kc.rho, Lnorm=(kc.Lmu, kc.Lsd))
        e.st = kc.stats
        return e

    def start(self, ctxO, ctxA):
        e = self._lin(); st = e.start(ctxO, ctxA); st["_e"] = e; return st

    def incr(self, state, x, a):
        return state["_e"].incr(state, x, a)

    def advance(self, state, aux, x, xn, a):
        e = state["_e"]; st = e.advance(state, aux, x, xn, a); st["_e"] = e; return st

    def pred_var(self, state, x, a, aux=None):
        return state["_e"].pred_var(state, x, a, aux)

    def to_json(self):
        return dict(name=self.name, kind=self.kind, lift=self.kc.lift.sigs())
