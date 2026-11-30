"""State-conditioned (local) expert credit and a shared + local-residual expert (R007 §E2a).

R006: KC-LOOM-P's one large deficit (pend, 2.7x vs ESN) came from part of the evaluation items: rollouts leaving the
state region where the chosen expert had been credited. Global credit (mpp) gives every state the same weights.
  LocalCredit   bank of (state descriptor z, per-expert loss) from prequential windows (H-step losses at the
                window start state) and transitions (one-step teacher-forced losses at the state). Local credit at a
                query z*: adaptive Gaussian kernel over the k nearest stored units (bandwidth = distance to the k-th
                neighbour), local mean loss shrunk towards the expert's global mean (c pseudo-units),
                w_e ∝ exp(-n_eff (m_e(z*) - min m)).   n_eff = kernel mass. Experts missing at a unit (born later)
                use only the units they were scored on.
  support       radius-conditioned credit for extrapolation: a query whose start state lies at radius r* (distance
                of z from the Core's own data mean) is weighted by hedge credit over the stored windows at radius
                >= min(r*, q80 of stored radii) (at least 15): the experts' behaviour at the edge of their support
                estimates how they extrapolate (Core-side; no evaluator data)
  rollout_local one shared-state rollout in which each step's increment comes from the expert with the lowest local
                ONE-STEP credit at the current (predicted) state (state-conditioned switching).
  LocalResidual closed-form expert: shared per-action operator on the RPI bank (LinStats) + a local correction
                fitted at query time to the residuals of the k nearest stored transitions of the same action
                (kernel-weighted ridge on [1, x_std], prior mean 0 = shared knowledge, prior precision tau).
Descriptor z = standardized current observation (Core-side). Constants HUMAN_SPECIFIED_PRIOR.
Provenance: EXTERNAL_RESEARCH_AGENT (R007)."""
import numpy as np
from hcd.experts import LinStats, rollout, windows

K_NN, SHRINK = 20, 1.0


def _kern(Z, z, k):
    d = np.sqrt(((Z - z) ** 2).sum(1)); k = min(k, len(d))
    h = np.partition(d, k - 1)[k - 1] + 1e-6
    return np.exp(-0.5 * (d / h) ** 2)


class LocalCredit:
    def __init__(self, mu, sd, k=K_NN, c=SHRINK):
        self.mu, self.sd, self.k, self.c = np.asarray(mu), np.asarray(sd), k, c
        self.Z = []; self.L = []          # windows
        self.Z1 = []; self.L1 = []        # transitions (one-step)

    def z(self, x):
        return (np.asarray(x, float) - self.mu) / self.sd

    @staticmethod
    def _weights(Z, Ls, names, z, k, c):
        if not Z:
            return None
        Z = np.asarray(Z); kw = _kern(Z, z, k); n_eff = kw.sum(); m = {}
        for n in names:
            v = np.array([l.get(n, np.nan) for l in Ls]); ok = np.isfinite(v)
            if not ok.any():
                continue
            g = v[ok].mean(); w = kw[ok]
            m[n] = ((w * v[ok]).sum() + c * g) / (w.sum() + c)
        if not m:
            return None
        lo = min(m.values())
        w = {n: np.exp(-n_eff * (v - lo)) for n, v in m.items()}; s = sum(w.values())
        return {n: v / s for n, v in w.items()}

    def win_weights(self, x, names):
        return self._weights(self.Z, self.L, names, self.z(x), self.k, self.c)

    def support_weights(self, x, names, q=0.8, n_min=15):
        if not self.Z:
            return None
        Z = np.asarray(self.Z); r = np.sqrt((Z ** 2).sum(1)); rq = np.sqrt((self.z(x) ** 2).sum())
        thr = min(rq, np.quantile(r, q)); sel = np.where(r >= thr)[0]
        if len(sel) < n_min:
            sel = np.argsort(-r)[:n_min]
        m = {}
        for n in names:
            v = np.array([self.L[j].get(n, np.nan) for j in sel]); ok = np.isfinite(v)
            if ok.any():
                m[n] = v[ok].mean()
        if not m:
            return None
        lo = min(m.values()); w = {n: np.exp(-len(sel) * (v - lo)) for n, v in m.items()}; s = sum(w.values())
        return {n: v / s for n, v in w.items()}

    def step_choice(self, x, names):
        w = self._weights(self.Z1, self.L1, names, self.z(x), self.k, self.c)
        return max(w, key=w.get) if w else None

    def add_windows(self, ep, E, H, sd):
        items = windows(ep, H=H)
        for it in items:
            l = {}
            for n, e in E.items():
                p = rollout(e, it["ctxO"], it["ctxA"], it["futA"])
                l[n] = float(np.log(np.mean(np.minimum(((p - it["futO"]) / sd) ** 2, 1e6)) + 1e-12))
            self.Z.append(self.z(it["ctxO"][0, -1])); self.L.append(l)

    def add_steps(self, ep, E, sd, stride=2):
        O, A = ep["O"], ep["A"]
        errs = {}
        for n, e in E.items():
            st = e.start(O[None, :1], A[None, :0]); x = O[0:1].astype(float); r = []
            for t in range(len(A)):
                a = A[t:t + 1]; dx, aux = e.incr(st, x, a)
                r.append(float(np.log(np.sum(((x + dx - O[t + 1:t + 2]) / sd) ** 2) + 1e-12)))
                st = e.advance(st, aux, x, O[t + 1:t + 2], a); x = O[t + 1:t + 2]
            errs[n] = r
        for t in range(0, len(A), stride):
            self.Z1.append(self.z(O[t])); self.L1.append({n: errs[n][t] for n in errs})

    def predict_win(self, E, ctxO, ctxA, futA, hard=False, support=False):
        """Per-item local mixture (or local argmax) of expert rollouts; weights from the item's start state."""
        names = list(E); P = {n: rollout(E[n], ctxO, ctxA, futA) for n in names}
        out = np.zeros_like(next(iter(P.values())))
        for i in range(out.shape[0]):
            x = np.asarray(ctxO)[i, -1]
            w = self.support_weights(x, names) if support else self.win_weights(x, names)
            if w is None:
                w = {n: 1.0 / len(names) for n in names}
            if hard:
                b = max(w, key=w.get); out[i] = P[b][i]
            else:
                out[i] = sum(w[n] * P[n][i] for n in w)
        return out

    def rollout_step(self, E, ctxO, ctxA, futA):
        names = list(E); exps = [E[n] for n in names]
        sts = [e.start(ctxO, ctxA) for e in exps]; x = np.asarray(ctxO)[:, -1].astype(float); out = []
        futA = np.asarray(futA)
        for j in range(futA.shape[1]):
            a = futA[:, j]; incs = [e.incr(s, x, a) for e, s in zip(exps, sts)]
            dx = np.zeros_like(x)
            for i in range(x.shape[0]):
                c = self.step_choice(x[i], names); ci = names.index(c) if c in names else 0
                dx[i] = incs[ci][0][i]
            xn = np.clip(x + dx, -1e3, 1e3)
            sts = [e.advance(s, inc[1], x, xn, a) for e, s, inc in zip(exps, sts, incs)]
            x = xn; out.append(xn)
        return np.stack(out, 1)

    def to_json(self):
        return dict(n_windows=len(self.Z), n_steps=len(self.Z1), k=self.k, c=self.c)


class LocalResidual(LinStats):
    """Shared operator (LinStats on `lift`) + query-time local residual correction from stored transitions."""
    kind = "local_residual"

    def __init__(self, *a, k=40, tau=1.0, **kw):
        super().__init__(*a, **kw)
        self.k, self.tau = k, tau; self.Pz = []; self.Py = []; self.Pa = []; self._R = None

    def update(self, O, A):
        P, Y, A_ = self.psi_episode(O, A)
        super().update(O, A)
        Xs = (np.asarray(O, float) - self.mu) / self.sd
        self.Pz.append(Xs[:-1]); self.Py.append((P, Y)); self.Pa.append(A_); self._R = None

    def rebuild(self, eps):
        self.Pz = []; self.Py = []; self.Pa = []; self._R = None
        super().rebuild(eps)

    def _bank(self):
        if self._R is None:
            K = self.K().numpy(); Z = np.vstack(self.Pz); A = np.concatenate(self.Pa)
            P = np.vstack([p for p, _ in self.Py]); Y = np.vstack([y for _, y in self.Py])
            R = Y - np.einsum("nd,ndq->nq", P, K[A])
            self._R = (Z, A, R)
        return self._R

    def incr(self, state, x, a):
        dx, P = super().incr(state, x, a)
        if not self.Pz:
            return dx, P
        Z, A, R = self._bank(); xs = (np.asarray(x, float) - self.mu) / self.sd
        corr = np.zeros_like(dx)
        for i in range(xs.shape[0]):
            sel = np.where(A == int(a[i]))[0]
            if len(sel) < 5:
                continue
            w = _kern(Z[sel], xs[i], self.k); top = np.argsort(-w)[: self.k]; w = w[top]; idx = sel[top]
            F = np.hstack([np.ones((len(idx), 1)), Z[idx]]); W = F * w[:, None]
            B = np.linalg.solve(F.T @ W + self.tau * np.eye(F.shape[1]), W.T @ R[idx])
            corr[i] = (np.concatenate([[1.0], xs[i]]) @ B) * self.sd
        return dx + corr, P

    def to_json(self):
        d = super().to_json(); d.update(k=self.k, tau=self.tau, n_bank=int(sum(len(z) for z in self.Pz)))
        return d
