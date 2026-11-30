"""Context preservation and selective reactivation (R006 §7).

Every structure below sees the same Core episodes, uses the same knowledge coordinates (the KnowledgeCore's LIVE
grammar lift, shared), the same closed-form readout and the same update times. They differ only in how the
per-action sufficient statistics are partitioned over contexts and how a prediction chooses among them.

  pool1       one context = all experience                                        (structure 1)
  restart     a deficit opens a new context; the old one is discarded              (structure 2, R005 E6)
  library     a deficit opens a new context; old contexts are PRESERVED as experts of a prequential pool
              (mixing past posteriors). The episode's data go to the context that predicted it best (or to the
              newborn). An old context that wins again is REACTIVATED: its statistics continue to grow.  (3)
  library_fs  as library but fixed-share weights (no memory of past posteriors)
  window10    closed form on the last 10 episodes (standard drift baseline)
Births use the same rule in restart and library: deficit ratio of the best existing context on the new episode
(prequential H-step MSE / median of that context's own recent prequential MSE) > kappa, once the active context
holds >= min_eps episodes. Prediction modes for library: 'mix' (current pool weights), 'inf' (per item:
posterior over contexts from the item's own context window, one-step Gaussian likelihood x pool prior),
'hard' (argmax weight).
Provenance: EXTERNAL_RESEARCH_AGENT (R006)."""
import numpy as np
from .experts import LinStats, rollout, windows
from .pool import Mixer, mse_std

MODES = ("pool1", "restart", "library", "library_fs", "window10")


class ContextSystem:
    def __init__(self, mode, d_o, m, kc, kappa=3.0, min_eps=4, alpha=0.05, H=10):
        self.mode, self.d_o, self.m, self.kc, self.kappa, self.min_eps, self.H = mode, d_o, m, kc, kappa, min_eps, H
        self.ctx = {}; self.order = []; self.active = None; self.version = None
        rule = "fs" if mode == "library_fs" else "mpp"
        self.mix = Mixer(rule, eta=1.0, alpha=alpha, alpha_birth=0.1)
        self.log = []; self.eps = []; self.losses = []; self.n_birth = 0

    # ------------------------------------------------------------ contexts
    def _new_expert(self, cid):
        kc = self.kc
        return LinStats(cid, self.d_o, self.m, kc.mu, kc.sd, lift=kc.lift, rho=kc.rho, Lnorm=(kc.Lmu, kc.Lsd))

    def _birth(self, now, why):
        cid = f"c{self.n_birth}"; self.n_birth += 1
        self.ctx[cid] = dict(expert=self._new_expert(cid), eps=[], own=[], born=now)
        self.order.append(cid)
        if self.mode.startswith("library"):
            self.mix.add(cid)
        if self.mode == "restart" and self.active is not None:
            old = self.active
            self.ctx.pop(old); self.order.remove(old)
            self.log.append(dict(ev="DISCARD", ctx=old, t=now))
        self.log.append(dict(ev="BIRTH", ctx=cid, t=now, why=why))
        self.active = cid
        return cid

    def sync(self):
        """Knowledge coordinates changed (grammar admission/retirement): rebuild every context's statistics from
        its own episodes under the new coordinate version (never silently reused)."""
        if self.kc.mu is None:
            return
        if self.version == self.kc.version:
            return
        self.version = self.kc.version
        for cid, c in self.ctx.items():
            e = self._new_expert(cid); e.rebuild([self.eps[i] for i in self._data_of(cid)]); c["expert"] = e

    def _data_of(self, cid):
        return self.ctx[cid]["eps"]

    def ready(self):
        return {cid: c["expert"] for cid, c in self.ctx.items() if c["expert"].ready()}

    # ------------------------------------------------------------ prequential step
    def score(self, ep):
        """Before the episode enters statistics: per-context and system prequential losses."""
        self.sync()
        R = self.ready()
        if not R:
            return None
        items = windows(ep, H=self.H); fut = [it["futO"] for it in items]
        sd = self.kc.sd
        P = {cid: [rollout(e, it["ctxO"], it["ctxA"], it["futA"]) for it in items] for cid, e in R.items()}
        mse = {cid: float(np.mean([mse_std(p, f, sd) for p, f in zip(P[cid], fut)])) for cid in P}
        if self.mode.startswith("library"):
            w = dict(zip(self.mix.names, self.mix.w())); names = [c for c in P if w.get(c, 0) > 0]
            tot = sum(w[c] for c in names)
            comb = [sum(w[c] / tot * P[c][i] for c in names) for i in range(len(items))] if tot > 0 else P[self.active]
            sys_mse = float(np.mean([mse_std(p, f, sd) for p, f in zip(comb, fut)]))
            inf = [self.predict(it, "inf") for it in items]
            out_inf = float(np.mean([mse_std(p, f, sd) for p, f in zip(inf, fut)]))
            return dict(mse=mse, sys=sys_mse, sys_inf=out_inf)
        else:
            a = self.active if self.active in P else next(iter(P))
            sys_mse = mse[a]
        return dict(mse=mse, sys=sys_mse)

    def observe(self, ep, sc, now, truth=None):
        """Assign the episode (after scoring) and decide births / reactivations."""
        self.eps.append(ep); idx = len(self.eps) - 1
        if not self.ctx:
            self._birth(now, "first")
        target = self.active
        if sc is not None and self.mode in ("restart", "library", "library_fs"):
            mse = sc["mse"]
            cand = mse if self.mode.startswith("library") else {self.active: mse.get(self.active, np.inf)}
            best = min(cand, key=cand.get)
            own = self.ctx[best]["own"][-5:]
            ratio = cand[best] / np.median(own) if len(own) >= 2 else 1.0
            n_act = len(self.ctx[self.active]["eps"])
            if ratio > self.kappa and n_act >= self.min_eps:
                target = self._birth(now, f"deficit ratio {ratio:.2f} (best {best})")
            else:
                if self.mode.startswith("library") and best != self.active:
                    self.log.append(dict(ev="REACTIVATE", ctx=best, frm=self.active, t=now, ratio=float(ratio)))
                    self.active = best
                target = best if self.mode.startswith("library") else self.active
            if target in mse:
                self.ctx[target]["own"].append(mse[target])
        if self.mode.startswith("library") and sc is not None:
            self.mix.update({c: np.log(v + 1e-12) for c, v in sc["mse"].items()})
        if self.mode == "window10":
            c = self.ctx[self.active]; c["eps"] = list(range(max(0, idx - 9), idx + 1))
            e = self._new_expert(self.active); e.rebuild([self.eps[i] for i in c["eps"]]); c["expert"] = e
        else:
            self.ctx[target]["eps"].append(idx)
            self.ctx[target]["expert"].update(ep["O"], ep["A"])
        self.losses.append(dict(t=now, sys=None if sc is None else sc["sys"], target=target, truth=truth,
                                n_ctx=len(self.ctx)))

    # ------------------------------------------------------------ prediction
    def predict(self, ev, how="mix"):
        self.sync(); R = self.ready()
        if not R:
            return None
        if self.mode in ("pool1", "restart", "window10") or how == "active":
            return rollout(R.get(self.active) or next(iter(R.values())), ev["ctxO"], ev["ctxA"], ev["futA"])
        names = list(R)
        w = dict(zip(self.mix.names, self.mix.w()))
        prior = np.array([w.get(c, 0.0) for c in names]) + 1e-12; prior /= prior.sum()
        P = np.stack([rollout(R[c], ev["ctxO"], ev["ctxA"], ev["futA"]) for c in names])      # (C, N, H, d)
        if how == "hard":
            return P[int(np.argmax(prior))]
        if how == "mix":
            return np.tensordot(prior, P, 1)
        # 'inf': per-item posterior from the item's own context transitions
        ll = np.stack([self._ctx_loglik(R[c], ev["ctxO"], ev["ctxA"]) for c in names])           # (C, N)
        lp = np.log(prior)[:, None] + ll
        lp -= lp.max(0, keepdims=True); post = np.exp(lp); post /= post.sum(0, keepdims=True)
        return np.einsum("cn,cnhd->nhd", post, P)

    def _ctx_loglik(self, e, O, A):
        st = e.start(O[:, :1], A[:, :0]); x = O[:, 0].astype(float); ll = np.zeros(len(O))
        for t in range(A.shape[1]):
            a = A[:, t]
            dx, aux = e.incr(st, x, a)
            v = e.pred_var(st, x, a, aux) / self.d_o
            r2 = ((x + dx - O[:, t + 1]) ** 2).sum(1)
            ll += -0.5 * r2 / v - 0.5 * self.d_o * np.log(2 * np.pi * v)
            st = e.advance(st, aux, x, O[:, t + 1], a); x = O[:, t + 1]
        return ll

    def to_json(self):
        return dict(mode=self.mode, log=self.log, losses=self.losses, n_birth=self.n_birth,
                    contexts={c: dict(born=v["born"], n_eps=len(v["eps"]), eps=v["eps"]) for c, v in self.ctx.items()},
                    mix=self.mix.to_json() if self.mode.startswith("library") else None)
