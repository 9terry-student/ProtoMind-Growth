"""Hypothesis-Conditioned Discovery (HCD): questions generated from the Core's competing hypotheses.

    q = Q(S, K, H)     hypothesis groups at the current history (all CORE_GENERATED):
                         STATE   latent-mode hypotheses (hcd.modes, formed only if the Core's own held-out test
                                 preferred K>1 modes), weighted by the current filtered belief
                         MODEL   competing predictors of the prequential pool (knowledge system, learned coordinates,
                                 memory bank, mode model ...) weighted by their pool weights; scope questions are the
                                 part of this disagreement that arises where knowledge leaves its support
                         GRAMMAR open SHADOW/DEFER grammar items: system with vs without the item (0.5 / 0.5)
    a_plan = P(q, S, K)  value of a plan pi (short action sequence) in nats:
                         V(pi) = c_H * sum_groups I_LB(group; future obs | pi) + c_op * I_op(pi)
                         I_LB  pairwise Bhattacharyya lower bound on the mutual information between the hypothesis
                               index and the plan's predicted observations (Kolchinsky & Tracey 2017)
                         I_op  1/2 sum_t log(1 + psi_t' (G_a+R)^-1 psi_t) along the knowledge system's predicted path
                               (information gain about the per-action operators; OMEGA O-13 expressed in nats)
                         choice: softmax over plan values (temperature tau x value range) mixed with eps-uniform;
                         the executed plan's probability and its first action's marginal probability are recorded.
    e_new = Interact(a_plan)
    (K_new, H_new) = U(K, H, e_new, q):
                         * every hypothesis' state is advanced teacher-forced with the observed transition and its
                           one-step log predictive density accumulated -> realised information of the plan =
                           KL(posterior || prior) per group -> value calibration c_H <- EMA(realised / predicted)
                         * conflict alarm: one-sided CUSUM of the best hypothesis' surprise; an alarm asks the Core to
                           form new hypotheses at the end of the episode (extra grammar round + latent-mode refit):
                           learning triggered by the Core's own expectation failures
Policies: uniform | info (R005 one-step Info) | hcd | hcd_op (I_op only on the same plans).
Provenance: EXTERNAL_RESEARCH_AGENT (R006). Hypotheses CORE_GENERATED; plan menu / value formula EXTERNAL_DESIGN."""
import numpy as np
from kcloom.grammar import Lift
from kcloom.ledger import SHADOW, DEFER
from .experts import LinStats


def plan_menu(m, rng, n_random=6):
    P = []
    for a in range(m):
        for k in (1, 3, 5):
            P.append([a] * k)
    for a in range(m):
        for b in range(m):
            if a != b:
                P.append([a, b, a, b])
    for _ in range(n_random):
        P.append([int(x) for x in rng.integers(m, size=3)])
    return P


def _tile(state, n):
    out = {}
    for k, v in state.items():
        if hasattr(v, "shape") and len(getattr(v, "shape", ())) >= 1 and v.shape[0] == 1:
            out[k] = v.repeat(n, 0) if isinstance(v, np.ndarray) else v.repeat(n, *([1] * (v.dim() - 1)))
        else:
            out[k] = v
    return out


def traj(expert, state, x0, plans, L):
    N = len(plans); st = _tile(state, N); x = np.tile(x0, (N, 1)).astype(float)
    A = np.array([p + [p[-1]] * (L - len(p)) for p in plans])
    mus, vs = [], []
    for j in range(L):
        a = A[:, j]
        dx, aux = expert.incr(st, x, a)
        try:
            v = expert.pred_var(st, x, a, aux)
        except Exception:
            v = np.full(N, np.nan)
        xn = np.clip(x + dx, -1e3, 1e3)
        st = expert.advance(st, aux, x, xn, a); x = xn; mus.append(xn); vs.append(v)
    return np.stack(mus, 1), np.stack(vs, 1)


def mi_lower_bound(w, mus, vs, lens):
    """w (H,), mus (H, N, L, d), vs (H, N, L) per-dimension variance; lens (N,) valid steps -> (N,) nats."""
    H, N, L, d = mus.shape
    mask = (np.arange(L)[None, :] < np.asarray(lens)[:, None]).astype(float)
    I = np.zeros(N)
    for i in range(H):
        acc = np.zeros(N)
        for j in range(H):
            if i == j:
                acc += w[j]; continue
            vij = vs[i] + vs[j]
            db = (((mus[i] - mus[j]) ** 2).sum(-1) / (4 * vij) + 0.5 * d * np.log(vij / (2 * np.sqrt(vs[i] * vs[j]))))
            acc += w[j] * np.exp(-(db * mask).sum(1))
        I -= w[i] * np.log(acc)
    return I


def _var(e, st, x, a, aux, d_o):
    try:
        v = np.asarray(e.pred_var(st, x, a, aux), float) / d_o
    except Exception:
        v = np.full(len(x), np.nan)
    return np.where(np.isfinite(v) & (v > 0), v, 1e-2)


class Tracker:
    """Teacher-forced running state of one hypothesis along the current episode + its log predictive density."""

    def __init__(self, e, O0):
        self.e = e; self.st = e.start(np.asarray(O0, float).reshape(1, 1, -1), np.zeros((1, 0), int)); self.ll = 0.0

    def step(self, x, xn, a, d_o):
        e = self.e; av = np.array([a]); x = np.asarray(x, float)[None]; xn = np.asarray(xn, float)[None]
        dx, aux = e.incr(self.st, x, av); v = _var(e, self.st, x, av, aux, d_o)
        z2 = float(((x + dx - xn) ** 2).sum() / v[0] / d_o)               # standardised surprise (chi2 / dof)
        if hasattr(e, "filter_step"):
            self.st, ll = e.filter_step(self.st, x, xn, av); ll = float(ll[0])
        else:
            ll = float(-0.5 * z2 * d_o - 0.5 * d_o * np.log(2 * np.pi * v[0]))
            self.st = e.advance(self.st, aux, x, xn, av)
        self.ll += ll; self.z2 = z2
        return ll


class HCDAgent:
    def __init__(self, kc, pool, policy, rng, eps_mix=0.1, tau=0.25, eta_cal=0.2, L=5, cusum_k=3.0, cusum_h=12.0):
        self.kc, self.pool, self.policy, self.rng = kc, pool, policy, rng
        self.eps_mix, self.tau, self.eta_cal, self.L = eps_mix, tau, eta_cal, L
        self.cusum_k, self.cusum_h = cusum_k, cusum_h
        self.modes = None; self.queue = []; self.cal = dict(H=1.0, op=1.0)
        self.qlog = []; self.prop = []; self.cal_log = []; self.alarms = 0; self.alarm_ep = False
        self.trk = {}; self._pending = None

    # ------------------------------------------------------------ per episode
    def begin_episode(self, O0):
        self.queue = []; self._pending = None; self.alarm_ep = False; self.cusum = 0.0
        kc = self.kc; self.base = None; self.groups_def = []; self.trk = {}
        if kc.stats is None:
            return
        self.base = LinStats("K", kc.d_o, kc.m, kc.mu, kc.sd, lift=kc.lift, rho=kc.rho, Lnorm=(kc.Lmu, kc.Lsd)); self.base.st = kc.stats
        self.trk["__base__"] = Tracker(self.base, O0)
        R = self.pool.ready() if self.pool is not None else {}
        for n, e in R.items():                              # tracked for every policy (conflict alarm uses the best)
            if n != "K":
                self.trk["pool:" + n] = Tracker(e, O0)
        if self.policy != "hcd":
            return
        if self.modes is not None and self.modes.K > 1:
            self.trk["__modes__"] = Tracker(self.modes, O0); self.groups_def.append(("STATE", ["__modes__"]))
        if len(R) >= 2:
            self.groups_def.append(("MODEL", [("__base__" if n == "K" else "pool:" + n) for n in R]))
        for it in kc.ledger.by_state(SHADOW, DEFER, kind="grammar")[:3]:
            lift = Lift(kc.lift.coords + [it.payload]); Ln = kc._Lnorm(lift)
            e = LinStats("K+" + it.sig, kc.d_o, kc.m, kc.mu, kc.sd, lift=lift, rho=kc.rho, Lnorm=Ln); e.rebuild(kc.eps)
            self.trk["gram:" + it.sig] = Tracker(e, O0)
            self.groups_def.append(("GRAMMAR:" + it.sig, ["__base__", "gram:" + it.sig]))

    def _weights(self, name, keys):
        if name == "MODEL":
            mx = self.pool.mix["mpp"]; w = dict(zip(mx.names, mx.w()))
            ww = np.array([w.get("K" if k == "__base__" else k[5:], 0.0) for k in keys]) + 1e-6; return ww / ww.sum()
        return np.array([0.5, 0.5])

    def observe_step(self, x, xn, a):
        """After every real transition (teacher forced): update every hypothesis, the conflict alarm, realised info."""
        if not self.trk:
            return
        lls = {k: t.step(x, xn, a, self.kc.d_o) for k, t in self.trk.items()}
        best = max(lls, key=lls.get)
        s = self.trk[best].z2                     # surprise of the currently best hypothesis
        self.cusum = max(0.0, self.cusum + s - self.cusum_k)
        if self.cusum > self.cusum_h:
            self.alarms += 1; self.alarm_ep = True; self.cusum = 0.0
        if self._pending is not None:
            for k in self._pending["ll0"]:
                self._pending["ll"][k] = self.trk[k].ll - self._pending["ll0"][k]

    # ------------------------------------------------------------ plan values
    def _plan_values(self, O, plans):
        kc = self.kc; L = self.L; lens = np.array([len(p) for p in plans]); x0 = np.asarray(O[-1], float)
        N = len(plans); st = _tile(self.trk["__base__"].st, N); x = np.tile(x0, (N, 1))
        Apad = np.array([p + [p[-1]] * (L - len(p)) for p in plans]); Iop = np.zeros(N)
        for j in range(L):
            a = Apad[:, j]; dx, P = self.base.incr(st, x, a); gain = np.zeros(N)
            for b in np.unique(a):
                k = a == b; gain[k] = 0.5 * np.log1p(kc.stats.info(P[k], b))
            Iop += gain * (j < lens); xn = x + dx; st = self.base.advance(st, P, x, xn, a); x = xn
        parts = dict(op=Iop); groups = []
        if self.policy == "hcd":
            for name, keys in self.groups_def:
                if name == "STATE":
                    sm = self.modes; b = self.trk["__modes__"].st["b"][0]
                    mus = np.stack([sm.mode_traj(x0, b, p + [p[-1]] * (L - len(p))) for p in plans], 1)
                    s2 = (sm.s2 * (sm.sd ** 2)[None, :]).mean(1)
                    vs = np.stack([np.tile(s2[k] * np.arange(1, L + 1), (N, 1)) for k in range(sm.K)])
                    parts[name] = mi_lower_bound(b, mus, vs, lens); groups.append((name, keys, b))
                else:
                    w = self._weights(name, keys); M, V = [], []
                    for k in keys:
                        mu, v = traj(self.trk[k].e, self.trk[k].st, x0, plans, L)
                        good = np.isfinite(v) & (v > 0)
                        v = np.where(good, v, np.median(v[good]) if good.any() else 1e-2)
                        M.append(mu); V.append(np.maximum(v / kc.d_o, 1e-8) * np.arange(1, L + 1)[None, :])
                    parts[name] = mi_lower_bound(w, np.stack(M), np.stack(V), lens); groups.append((name, keys, w))
        # F-R6-9: non-finite values come from diverging hypotheses; I_LB <= H(w) always holds for finite values, so
        # clipping to [0, H(w)] and mapping non-finite values to 0 leaves every finite computation unchanged
        for name, keys, w in groups:
            Hw = float(-(np.asarray(w) * np.log(np.asarray(w) + 1e-300)).sum())
            v = parts[name]; parts[name] = np.clip(np.where(np.isfinite(v), v, 0.0), 0.0, max(Hw, 0.0))
        parts["op"] = np.where(np.isfinite(parts["op"]), parts["op"], 0.0)
        hyp = sum(v for k, v in parts.items() if k != "op") if len(parts) > 1 else np.zeros(N)
        return self.cal["op"] * parts["op"] + self.cal["H"] * hyp, parts, groups

    # ------------------------------------------------------------ action selection
    def act(self, O, A):
        kc, m = self.kc, self.kc.m
        if self.queue:
            a = self.queue.pop(0); self.prop.append(dict(kind="committed", p_first=None)); return a
        self._close_pending()
        if self.policy == "uniform" or kc.stats is None:
            self.qlog.append("RANDOM"); self.prop.append(dict(kind="uniform", p_first=1.0 / m)); return int(self.rng.integers(m))
        if self.policy == "info":
            p = kc.psi_now(O, A); sc = np.array([float(p @ kc.stats.Pinv(b) @ p) for b in range(m)])
            a = int(self.rng.integers(m)) if self.rng.random() < self.eps_mix else int(np.argmax(sc))
            self.qlog.append("Q-ID1"); pr = self.eps_mix / m + (1 - self.eps_mix) * (a == int(np.argmax(sc)))
            self.prop.append(dict(kind="info", p_first=float(pr))); return a
        plans = plan_menu(m, self.rng)
        V, parts, groups = self._plan_values(O, plans)
        V = np.where(np.isfinite(V), V, 0.0)
        z = (V - V.max()) / (self.tau * (V.max() - V.min()) + 1e-12)
        p = np.exp(z); p /= p.sum(); p = (1 - self.eps_mix) * p + self.eps_mix / len(plans)
        i = int(self.rng.choice(len(plans), p=p)); plan = plans[i]
        p_first = float(sum(p[j] for j, q in enumerate(plans) if q[0] == plan[0]))
        contrib = {k: float(v[i]) * (self.cal["op"] if k == "op" else self.cal["H"]) for k, v in parts.items()}
        tag = max(contrib, key=contrib.get)
        self.qlog.append("Q-ID" if tag == "op" else "Q-" + tag.split(":")[0])
        self.prop.append(dict(kind="plan", p_plan=float(p[i]), p_first=p_first, plan=plan, value=float(V[i]),
                              parts={k: round(v, 5) for k, v in contrib.items()}))
        keys = sorted({k for name, ks, _ in groups if name != "STATE" for k in ks})
        self._pending = dict(i=i, pred_H=float(sum(v[i] for k, v in parts.items() if k != "op")), groups=groups,
                             ll0={k: self.trk[k].ll for k in keys}, ll={k: 0.0 for k in keys},
                             b0=self.trk["__modes__"].st["b"][0].copy() if "__modes__" in self.trk else None, steps=len(plan))
        self.queue = list(plan[1:])
        return plan[0]

    def _close_pending(self):
        pd = self._pending; self._pending = None
        if pd is None or self.policy != "hcd" or pd["pred_H"] <= 1e-6:
            return
        real = 0.0
        for name, keys, w in pd["groups"]:
            if name == "STATE":
                b1 = self.trk["__modes__"].st["b"][0]; prior = pd["b0"] @ np.linalg.matrix_power(self.modes.Tm, pd["steps"])
                real += float(np.sum(b1 * (np.log(b1 + 1e-12) - np.log(prior + 1e-12))))
            else:
                ll = np.array([pd["ll"][k] for k in keys]); lp = np.log(w + 1e-12) + ll; lp -= lp.max()
                post = np.exp(lp); post /= post.sum(); real += float(np.sum(post * (np.log(post + 1e-12) - np.log(w + 1e-12))))
        ratio = float(np.clip(real / pd["pred_H"], 0.2, 5.0))
        self.cal["H"] = (1 - self.eta_cal) * self.cal["H"] + self.eta_cal * ratio
        self.cal_log.append(dict(pred=pd["pred_H"], real=real, cal_H=self.cal["H"]))

    def summary(self):
        q = {}
        for s in self.qlog:
            q[s] = q.get(s, 0) + 1
        return dict(questions=q, calibration=self.cal, cal_log=self.cal_log[-300:], n_decisions=len(self.qlog), alarms=self.alarms)
