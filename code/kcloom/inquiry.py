"""Autonomous experience acquisition (Phase 2 loop):
   observe -> predict -> deficit detection -> question -> action (experiment) -> new experience -> knowledge update

The Core acts through an evaluator-side interface object (reset/step returning observations only;
kcloom.worlds.Interface). Policies:
  uniform, blocked      passive behaviour (blocked = 0.9 persistence habit)
  info                  OMEGA O-13: a* = argmax_a psi^T (G_a+R)^{-1} psi  (online OperatorStats, ASTRA RLS path)
  inquiry               question-driven experiments chosen from the Core's knowledge state:
     Q-ID     operator identification: cumulative info along the predicted trajectory of a short plan
     Q-DISC   discrimination of competing hypotheses: predicted disagreement (with vs without each open
              SHADOW/DEFER grammar item) normalised by predictive variance
     Q-SCOPE  scope probing of LIVE knowledge: plans that drive knowledge coordinates to the edge of /
              beyond their recorded support (standardised exceedance), capped to avoid divergence-seeking
  A plan (experiment) is a short action sequence: repeat-a for k in {1,3,5} or alternate (a,b); the Core
  commits to the whole plan. eps-mixing 0.15 keeps every action possible (logged).
  Deficit monitor (OMEGA O-12): normalised one-step surprise s_t = ||x_{t+1}-x_hat||^2 / v_hat, one-sided CUSUM;
  an alarm opens a grammar round at the end of the episode (learning on knowledge deficit, not on a clock).
Provenance: EXTERNAL_RESEARCH_AGENT."""
import numpy as np
from .grammar import Lift
from .opstats import OperatorStats
from .ledger import SHADOW, DEFER, LIVE, CERTIFIED


def plans(m, rng):
    P = []
    for a in range(m):
        for k in (1, 3, 5):
            P.append([a] * k)
    for a in range(m):
        for b in range(m):
            if a != b:
                P.append([a, b, a, b])
    return P


class Inquirer:
    def __init__(self, kc, policy, rng, eps_mix=0.15, cusum_h=8.0, cusum_k=2.0):
        self.kc, self.policy, self.rng, self.eps_mix = kc, policy, rng, eps_mix
        self.queue = []; self.qlog = []; self.cusum = 0.0; self.alarms = 0; self.cusum_h, self.cusum_k = cusum_h, cusum_k
        self.disc = []        # (item, OperatorStats with item) refreshed per episode

    # ------------------------------------------------------------ per-episode preparation
    def begin_episode(self):
        self.queue = []; self.cusum = 0.0; self.alarm_ep = False
        kc = self.kc
        self.disc = []
        if self.policy == "inquiry" and kc.stats is not None:
            for it in kc.ledger.by_state(SHADOW, DEFER, kind="grammar")[:3]:
                lift = Lift(kc.lift.coords + [it.payload]); Ln = kc._Lnorm(lift)
                P, Y, A = kc.psi_y_a(kc.eps, lift, Ln)
                st = OperatorStats(P.shape[1], kc.d_o, kc.m, prior_prec=kc.rho); st.update(P, Y, A)
                self.disc.append((it, lift, Ln, st.K_scaled(kc.rho), st))

    # ------------------------------------------------------------ scoring helpers
    def _start(self, lift, O_hist, A_hist):
        kc = self.kc
        X = kc.X(np.asarray(O_hist)); A = np.asarray(A_hist, int)
        S = kc._states(lift, X[None], A[None])[0][-1] if (lift.k and len(A)) else np.zeros(lift.init_state(1).shape[1])
        return X[-1], S

    def _rollout_psi(self, lift, Ln, K, start, plan):
        """Predicted lifted states along a plan (closed-form system): list of (psi, a, raw L values)."""
        import torch
        x0, S0 = start
        with torch.no_grad():
            x = torch.as_tensor(x0[None]); St = torch.as_tensor(np.asarray(S0)[None])
            out = []
            for a in plan:
                parts = [torch.ones(1, 1, dtype=torch.float64), x]
                Lv = lift.values(x, St) if lift.k else None
                if lift.k:
                    parts.append((Lv - torch.as_tensor(Ln[0])) / torch.as_tensor(Ln[1]))
                P = torch.cat(parts, 1)
                out.append((P.numpy()[0], a, (Lv.numpy()[0] if lift.k else None)))
                x = torch.clamp(x + P @ torch.as_tensor(K[a]), -50, 50)
                St = lift.advance(St, x, torch.tensor([a]))
        return out

    def _score_plans(self, O_hist, A_hist):
        kc = self.kc
        K = kc.stats.K_scaled(kc.rho); Ln = (kc.Lmu, kc.Lsd)
        Pinv = [kc.stats.Pinv(b) for b in range(kc.m)]
        res = []
        st0 = self._start(kc.lift, O_hist, A_hist)
        dstarts = [self._start(lift, O_hist, A_hist) for _, lift, _, _, _ in self.disc]
        for plan in plans(kc.m, self.rng):
            traj = self._rollout_psi(kc.lift, Ln, K, st0, plan)
            s_id = sum(float(p @ Pinv[a] @ p) for p, a, _ in traj) / len(plan)
            s_scope = 0.0
            if self.policy == "inquiry" and kc.lift.k:
                for _, _, v in traj:
                    for j, c in enumerate(kc.lift.coords):
                        if c.support:
                            sd = c.support["sd"]
                            ex = max(0.0, (v[j] - c.support["hi"]) / sd, (c.support["lo"] - v[j]) / sd)
                            s_scope += min(ex, 1.0)          # edge probing, capped (no divergence seeking)
                s_scope /= len(plan)
            s_disc = 0.0
            if self.policy == "inquiry" and self.disc:
                s2 = kc.stats.s2(plan[0]).sum()
                p0 = traj[0][0]
                y0 = p0 @ K[plan[0]]
                for (it, lift, Ln2, K2, st2), ds in zip(self.disc, dstarts):
                    tr2 = self._rollout_psi(lift, Ln2, K2, ds, plan[:1])
                    y2 = tr2[0][0] @ K2[plan[0]]
                    s_disc += float(((y2 - y0) ** 2).sum() / (s2 + 1e-9))
            res.append((plan, s_id, s_scope, s_disc))
        return res

    # ------------------------------------------------------------ action selection
    def act(self, O_hist, A_hist):
        kc, m = self.kc, self.kc.m
        if self.queue:
            return self.queue.pop(0)
        if self.policy == "uniform" or kc.stats is None or self.rng.random() < self.eps_mix:
            a = int(self.rng.integers(m)); self.qlog.append("RANDOM"); return a
        if self.policy == "blocked":
            a = int(A_hist[-1]) if (A_hist and self.rng.random() < 0.9) else int(self.rng.integers(m))
            return a
        if self.policy == "info":
            p = kc.psi_now(O_hist, A_hist)
            sc = [float(p @ kc.stats.Pinv(b) @ p) for b in range(m)]
            self.qlog.append("Q-ID1"); return int(np.argmax(sc))
        res = self._score_plans(O_hist, A_hist)
        ids = np.array([r[1] for r in res]); scs = np.array([r[2] for r in res]); dis = np.array([r[3] for r in res])
        z = lambda v: (v - v.mean()) / (v.std() + 1e-9) if v.std() > 0 else np.zeros_like(v)
        n_open = len(self.disc); n_live = kc.lift.k
        w_id, w_sc, w_di = 1.0, (0.7 if n_live else 0.0), (0.7 if n_open else 0.0)
        tot = w_id * z(ids) + w_sc * z(scs) + w_di * z(dis)
        i = int(np.argmax(tot))
        parts = dict(ID=w_id * z(ids)[i], SCOPE=w_sc * z(scs)[i], DISC=w_di * z(dis)[i])
        self.qlog.append("Q-" + max(parts, key=parts.get))
        plan = list(res[i][0])
        self.queue = plan[1:]
        return plan[0]

    # ------------------------------------------------------------ deficit monitor
    def surprise(self, psi, a, x_new_std, x_old_std):
        st = self.kc.stats
        y = x_new_std - x_old_std
        yh = psi @ st.K_scaled(self.kc.rho)[a]
        v = st.pred_var(psi[None], a)[0]
        s = float(((y - yh) ** 2 / v).sum() / len(y))
        self.cusum = max(0.0, self.cusum + s - self.cusum_k)
        if self.cusum > self.cusum_h:
            self.alarms += 1; self.alarm_ep = True; self.cusum = 0.0
        return s


def run_agent(iface, kc, policy, n_eps, rng, rounds=(4, 8, 12, 16, 24, 32), deficit_rounds=True, T=50):
    """Collect n_eps episodes with the Core choosing actions; knowledge updated online. Returns episodes + logs."""
    inq = Inquirer(kc, policy, rng)
    eps = []; ev_log = []
    for e in range(n_eps):
        inq.begin_episode()
        O = [iface.reset()]; A = []; S = []
        for t in range(T):
            a = inq.act(O, A)
            o = iface.step(a)
            if kc.stats is not None:
                psi = kc.psi_now(O, A)
                S.append(inq.surprise(psi, a, kc.X(o), kc.X(O[-1])))
            O.append(o); A.append(a)
        ep = dict(O=np.array(O), A=np.array(A, int), prop=np.full(T, np.nan))
        kc.observe(ep); eps.append(ep)
        n = e + 1
        opened = False
        if n in rounds or (deficit_rounds and inq.alarm_ep and n >= 4):
            born = kc.grammar_round(); opened = True
            ev_log.append(dict(ep=n, ev="ROUND", trigger="schedule" if n in rounds else "deficit", born=[b.sig for b in born]))
        if n > 4:
            kc.evaluate_open()
        ev_log.append(dict(ep=n, mean_surprise=float(np.mean(S)) if S else None, alarm=bool(inq.alarm_ep),
                           lift=kc.lift.sigs()))
    q = {}
    for s in inq.qlog:
        q[s] = q.get(s, 0) + 1
    return eps, dict(events=ev_log, questions=q, alarms=inq.alarms)
