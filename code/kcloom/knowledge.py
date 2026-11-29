"""KnowledgeCore: the closed-form (LOOM) side of KC-LOOM.

Holds the Core's episodes, its coordinate normalisation (versioned), the LIVE grammar lift, an online
OperatorStats on Psi_L = [1, x, L] (ASTRA online RLS: updated after every episode, used by inquiry), and the
ledger. Grammar rounds create SHADOW coordinates; admission is decided by PREQUENTIAL post-birth credit:
for every episode e after the item's birth, the operator is fitted on all episodes before e (running
OperatorStats) and the H-step relift error on e is compared with and without the item (paired, same outcomes).
Provenance: EXTERNAL_RESEARCH_AGENT."""
import numpy as np
import torch
from .grammar import Lift, candidates, support_of
from .ledger import Ledger, Item, SHADOW, DEFER, LIVE, CERTIFIED, RETIRED
from .opstats import OperatorStats

DT = torch.float64


class KnowledgeCore:
    def __init__(self, d_o, m, seed, H=10, rho=1e-3, families=("prod", "tanh", "gate", "mem", "amem"), top_k=3,
                 max_shadow=6, ledger=None, norm_after=4):
        self.d_o, self.m, self.H, self.rho, self.families, self.top_k, self.max_shadow = d_o, m, H, rho, families, top_k, max_shadow
        self.rng = np.random.default_rng(int(seed) % (2 ** 32))
        self.eps = []; self.lift = Lift(); self.ledger = ledger or Ledger()
        self.mu = None; self.sd = None; self.norm_after = norm_after; self.version = 0
        self.stats = None; self.log = []; self.n_screen = 0; self.n_rounds = 0; self._pq_cache = {}

    # ------------------------------------------------------------ data and normalisation
    def X(self, O):
        return (O - self.mu) / self.sd

    def observe(self, ep):
        self.eps.append(ep)
        if self.mu is None and len(self.eps) >= self.norm_after:
            O = np.vstack([e["O"] for e in self.eps]); self.mu, self.sd = O.mean(0), O.std(0) + 1e-6
            self._rebuild_stats("norm_fixed")
        elif self.mu is not None:
            P, Y, A = self.psi_y_a([ep])
            for t in range(len(A)):                      # online rank-1 path (ASTRA A-2)
                self.stats.update_rank1(P[t], Y[t], A[t])

    def _Lnorm(self, lift, upto=None):
        if lift.k == 0:
            return np.zeros(0), np.ones(0)
        Xs, As = self._stack(self.eps[:upto] if upto else self.eps)
        V = lift.episodes(self.X(Xs), As).reshape(-1, lift.k)
        return V.mean(0), V.std(0) + 1e-3

    def _stack(self, eps):
        T = min(len(e["A"]) for e in eps)
        return np.stack([e["O"][:T + 1] for e in eps]), np.stack([e["A"][:T] for e in eps])

    def psi_episodes(self, eps, lift=None, Ln=None):
        lift = self.lift if lift is None else lift
        Lmu, Lsd = (self.Lmu, self.Lsd) if Ln is None else Ln
        Xs, As = self._stack(eps)
        X = self.X(Xs)
        parts = [np.ones(X.shape[:2] + (1,)), X]
        if lift.k:
            parts.append((lift.episodes(X, As) - Lmu) / Lsd)
        return np.concatenate(parts, -1), X, As

    def psi_y_a(self, eps, lift=None, Ln=None):
        P, X, A = self.psi_episodes(eps, lift, Ln)
        T = A.shape[1]
        return P[:, :T].reshape(-1, P.shape[-1]), (X[:, 1:] - X[:, :T]).reshape(-1, self.d_o), A.reshape(-1)

    def _rebuild_stats(self, why):
        """Coordinates changed (normalisation fixed or lift grown): statistics rebuilt from full replay of the
        Core's own episodes under the new version (never silently reused across versions)."""
        self.version += 1
        self.Lmu, self.Lsd = self._Lnorm(self.lift)
        P, Y, A = self.psi_y_a(self.eps)
        st = OperatorStats(P.shape[1], self.d_o, self.m, prior_prec=self.rho, version=self.version)
        st.update(P, Y, A)
        # online inverse consistent with the batch sums
        st.P = np.stack([np.linalg.inv(st.G[b] + st.R) for b in range(self.m)]); st.Kon = st.K()
        self.stats = st
        self.log.append(dict(ev="STATS_REBUILD", why=why, version=self.version, n_eps=len(self.eps), d=P.shape[1]))

    # ------------------------------------------------------------ closed-form rollouts
    def rollout_np(self, lift, Ln, K, x0, S0, futA):
        with torch.no_grad():
            x = torch.as_tensor(x0, dtype=DT); S = torch.as_tensor(S0, dtype=DT); A = torch.as_tensor(futA)
            Kt = torch.as_tensor(K, dtype=DT); Lmu = torch.as_tensor(Ln[0]); Lsd = torch.as_tensor(Ln[1])
            out = []
            for j in range(A.shape[1]):
                a = A[:, j]
                parts = [torch.ones(x.shape[0], 1, dtype=DT), x]
                if lift.k:
                    parts.append((lift.values(x, S) - Lmu) / Lsd)
                P = torch.cat(parts, 1)
                x = torch.clamp(x + torch.einsum("bd,bdq->bq", P, Kt[a]), -50, 50)
                S = lift.advance(S, x, a); out.append(x)
            return torch.stack(out, 1).numpy()

    def _states(self, lift, X, A):
        """Teacher-forced history states for episodes X (N,T+1,d_o) std, A (N,T)."""
        with torch.no_grad():
            Xt = torch.as_tensor(X, dtype=DT); At = torch.as_tensor(A)
            S = lift.init_state(X.shape[0]); Ss = [S]
            for t in range(A.shape[1]):
                S = lift.advance(S, Xt[:, t + 1], At[:, t]); Ss.append(S)
            return torch.stack(Ss, 1).numpy()

    def episode_errors(self, lift, Ln, K, eps, stride=4, warm=10):
        """Per-episode mean H-step relift squared error (standardised units)."""
        Xs, As = self._stack(eps); X = self.X(Xs)
        S = self._states(lift, X, As)
        T = As.shape[1]; s = np.arange(warm, T - self.H + 1, stride)
        out = []
        for e in range(len(eps)):
            fut = np.stack([As[e, s + j] for j in range(self.H)], 1)
            tgt = np.stack([X[e, s + 1 + j] for j in range(self.H)], 1)
            pr = self.rollout_np(lift, Ln, K, X[e, s], S[e, s], fut)
            out.append(float(np.mean(np.minimum((pr - tgt) ** 2, 1e6))))
        return np.array(out)

    def prequential(self, lift, start, Ln=None):
        """Errors on each episode e >= start with operators fitted on episodes < e (running sums)."""
        key = (tuple(lift.sigs()), start, len(self.eps), self.version)
        if key in self._pq_cache:
            return self._pq_cache[key]
        Ln = self._Lnorm(lift, upto=start) if Ln is None else Ln
        P, Y, A = self.psi_y_a(self.eps[:start], lift, Ln)
        st = OperatorStats(P.shape[1], self.d_o, self.m, prior_prec=self.rho); st.update(P, Y, A)
        errs = []
        for e in range(start, len(self.eps)):
            errs.append(self.episode_errors(lift, Ln, st.K_scaled(self.rho), [self.eps[e]])[0])
            P, Y, A = self.psi_y_a([self.eps[e]], lift, Ln); st.update(P, Y, A)
        self._pq_cache[key] = np.array(errs)
        return self._pq_cache[key]

    # ------------------------------------------------------------ grammar round + admission
    def grammar_round(self, now=None):
        """Create SHADOW candidates by one-step residual screening (FWL) on the Core's own data."""
        now = len(self.eps) if now is None else now
        if self.mu is None or len(self.eps) < 4:
            return []
        self.n_rounds += 1
        n_open = len(self.ledger.by_state(SHADOW, DEFER, kind="grammar"))
        if n_open >= self.max_shadow:
            return []
        tr = self.eps[: max(2, int(0.75 * len(self.eps)))]; va = self.eps[len(tr):]
        Xs, As = self._stack(self.eps); X = self.X(Xs)
        existing = [i.sig for i in self.ledger.items if i.kind == "grammar"] + self.lift.sigs()   # retired items are not re-proposed
        C = candidates(self.d_o, self.m, X.reshape(-1, self.d_o), self.rng, existing=existing, families=self.families, born=now)
        if not C:
            return []
        V = Lift(C).episodes(X, As)                                   # (N, T+1, nC)
        P, Y, A = self.psi_y_a(self.eps)
        T = As.shape[1]
        Vc = V[:, :T].reshape(-1, len(C))
        ntr = len(tr) * T
        st = OperatorStats(P.shape[1], self.d_o, self.m, prior_prec=self.rho); st.update(P[:ntr], Y[:ntr], A[:ntr])
        K = st.K_scaled(self.rho)
        R = Y - np.einsum("nd,ndq->nq", P, K[A])                     # residual of current LIVE system
        base = (R[ntr:] ** 2).sum()
        gains = []
        for c in range(len(C)):
            v = (Vc[:, c] - Vc[:ntr, c].mean()) / (Vc[:ntr, c].std() + 1e-6)
            # FWL: residualise the candidate on the current lift, per action, then regress the residual
            sse = 0.0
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
        self.n_screen += len(C)
        order = np.argsort(gains)[::-1]
        born = []
        used_fam = set()
        for c in order:
            if gains[c] < 0.01 or len(born) >= self.top_k:
                break
            if C[c].kind in used_fam and len(born) >= 1 and gains[c] < 0.05:
                continue
            used_fam.add(C[c].kind)
            it = Item("grammar", C[c].sig, C[c], now, meta=dict(screen_gain=float(gains[c])))
            self.ledger.add(it, now); born.append(it)
        self.log.append(dict(ev="GRAMMAR_ROUND", t=now, n_cand=len(C), born=[b.sig for b in born],
                             top_gain=float(gains[order[0]])))
        return born

    def evaluate_open(self, now=None):
        """Prequential post-birth credit for SHADOW/DEFER grammar items; LIVE items re-checked (counterexamples)."""
        now = len(self.eps) if now is None else now
        changed = False
        for it in self.ledger.by_state(SHADOW, DEFER, LIVE, kind="grammar"):
            start = it.born
            if len(self.eps) - start < self.ledger.n_min:
                continue
            if it.state == LIVE and it.live_since is not None:
                start = max(it.born, it.live_since)
                if len(self.eps) - start < self.ledger.n_min:
                    continue
            if it.state == LIVE:
                without = Lift([c for c in self.lift.coords if c.sig != it.sig]); with_ = self.lift
            else:
                without = self.lift; with_ = Lift(self.lift.coords + [it.payload])
            e_w = self.prequential(with_, start); e_o = self.prequential(without, start)
            d = np.log((e_o + 1e-12) / (e_w + 1e-12))
            old = it.state
            new = self.ledger.judge(it, d, now, batch_tag=f"{start}-{len(self.eps)}")
            if new in (LIVE, CERTIFIED) and old not in (LIVE, CERTIFIED):
                self.lift = Lift(self.lift.coords + [it.payload]); changed = True
            if new in (RETIRED, DEFER) and old in (LIVE, CERTIFIED):
                self.lift = Lift([c for c in self.lift.coords if c.sig != it.sig]); changed = True
        if changed:
            self._rebuild_stats("lift_changed")
            self._record_support()
        return changed

    def _record_support(self):
        Xs, As = self._stack(self.eps)
        if self.lift.k:
            V = self.lift.episodes(self.X(Xs), As).reshape(-1, self.lift.k)
            for j, c in enumerate(self.lift.coords):
                c.support = support_of(V[:, j])

    # ------------------------------------------------------------ predictor (LOOM system of KC-LOOM)
    def predict(self, ev):
        X = self.X(ev["ctxO"]); A = ev["ctxA"]
        S = self._states(self.lift, X, A)
        K = self.stats.K_scaled(self.rho)
        pr = self.rollout_np(self.lift, (self.Lmu, self.Lsd), K, X[:, -1], S[:, -1], ev["futA"])
        return pr * self.sd + self.mu

    def psi_now(self, O_hist, A_hist):
        """Lifted state of the current (partial) episode for online inquiry."""
        X = self.X(np.asarray(O_hist))
        if self.lift.k:
            V = (self.lift.episode(X, np.asarray(A_hist, int))[-1] - self.Lmu) / self.Lsd
        else:
            V = np.zeros(0)
        return np.r_[1.0, X[-1], V]

    def to_json(self):
        return dict(lift=self.lift.to_json(), ledger=self.ledger.to_json(), log=self.log, version=self.version,
                    n_screen=self.n_screen, n_rounds=self.n_rounds,
                    mu=None if self.mu is None else self.mu.tolist(), sd=None if self.sd is None else self.sd.tolist())
