"""KC-LOOM-P: prequential expert learning over the Core's whole life.

For every new Core episode e, BEFORE e is added to any statistics, each available expert predicts the H-step
continuations of e's windows (teacher-forced context from the episode start). After e is observed, every
expert receives the loss l_k(e) = log(mean squared standardised error) and only then updates its closed-form
statistics. Credit is therefore always out-of-sample in time (prequential, Dawid 1984).

Weight rules over experts (all on the same prequential losses):
  ftl      follow the leader: argmin cumulative loss
  hedge    w ∝ prior * exp(-eta * sum_t l_t)                     (exponential weights; Bayes for log-loss, eta=1)
  recent   log w <- gamma log w - eta l_t                         (discounted credit, recent-context credit)
  fs       fixed share: w <- (1-alpha) w~ + alpha/N               (Herbster & Warmuth 1998, tracking switches)
  mpp      mixing past posteriors: w <- (1-alpha) w~ + alpha * mean_{s<=t} w~_s
           (Bousquet & Warmuth 2002): mass returns preferentially to experts that were good BEFORE -> low regret
           when an earlier regime/context comes back. KC-LOOM-P default.
Per-action credit (functional unit below the model level): one-step prequential losses per action give
per-action mpp weights; the composite rollout lets each action be driven by its own best expert ('pa').
Experts may be born during the life (new context, latent-mode hypothesis, retrained learned features); a newborn
receives prior share alpha_birth and the others are scaled by (1 - alpha_birth).
Provenance: EXTERNAL_RESEARCH_AGENT (R006). Algorithms HUMAN_SPECIFIED_PRIOR (online learning literature)."""
import numpy as np
from .experts import rollout, rollout_composite, windows

RULES = ("ftl", "hedge", "recent", "fs", "mpp")


class Mixer:
    def __init__(self, rule, eta=1.0, alpha=0.02, gamma=0.7, alpha_birth=0.1):
        self.rule, self.eta, self.alpha, self.gamma, self.alpha_birth = rule, eta, alpha, gamma, alpha_birth
        self.names = []; self.logw = np.zeros(0); self.cum = np.zeros(0); self.past = []; self.hist = []

    def add(self, name):
        if name in self.names:
            return
        n = len(self.names)
        self.names.append(name)
        if n == 0:
            self.logw = np.zeros(1)
        else:
            w = self.w() * (1 - self.alpha_birth)
            w = np.r_[w, self.alpha_birth]
            self.logw = np.log(np.maximum(w, 1e-300))
        self.cum = np.r_[self.cum, self.cum.min() if n else 0.0]          # newborn starts level with the leader
        self.past = [np.r_[p, 0.0] for p in self.past]

    def remove(self, name):
        if name not in self.names:
            return
        i = self.names.index(name)
        self.names.pop(i); self.logw = np.delete(self.logw, i); self.cum = np.delete(self.cum, i)
        self.past = [np.delete(p, i) for p in self.past]
        if len(self.names):
            self.logw -= np.log(np.exp(self.logw - self.logw.max()).sum()) + self.logw.max()

    def w(self):
        if not len(self.names):
            return np.zeros(0)
        if self.rule == "ftl":
            w = np.zeros(len(self.names)); w[int(np.argmin(self.cum))] = 1.0; return w
        z = self.logw - self.logw.max(); w = np.exp(z); return w / w.sum()

    def update(self, losses):
        """losses: dict name -> loss for experts that predicted this unit (others: treated as the median loss)."""
        L = np.array([losses.get(n, np.nan) for n in self.names], float)
        if np.all(~np.isfinite(L)):
            return
        L = np.where(np.isfinite(L), L, np.nanmedian(L))
        self.cum = self.cum + L
        if self.rule in ("hedge", "fs", "mpp"):
            self.logw = self.logw - self.eta * L
        elif self.rule == "recent":
            self.logw = self.gamma * self.logw - self.eta * L
        z = self.logw - self.logw.max(); wt = np.exp(z); wt /= wt.sum()
        if self.rule == "fs":
            wt = (1 - self.alpha) * wt + self.alpha / len(wt)
        elif self.rule == "mpp":
            self.past.append(wt.copy())
            wt = (1 - self.alpha) * wt + self.alpha * np.mean(self.past, 0)
        if self.rule != "ftl":
            self.logw = np.log(np.maximum(wt, 1e-300))
        self.hist.append(dict(zip(self.names, self.w().round(6).tolist())))

    def to_json(self):
        return dict(rule=self.rule, eta=self.eta, alpha=self.alpha, gamma=self.gamma, names=self.names,
                    w=self.w().tolist(), cum=self.cum.tolist(), hist=self.hist)


def mse_std(pred, fut, sd):
    return float(np.mean(np.minimum(((pred - fut) / sd) ** 2, 1e6)))


class PrequentialPool:
    """Experts + weight rules + per-action credit. The pool holds the Core's own standardisation `sd` for losses."""

    def __init__(self, sd, H=10, rules=RULES, eta=1.0, alpha=0.02, pa_rule="mpp"):
        self.sd = np.asarray(sd); self.H = H
        self.experts = {}; self.mix = {r: Mixer(r, eta=eta, alpha=alpha) for r in rules}
        self.pa = {}                          # per-action mixers
        self.pa_rule = pa_rule; self.m = None
        self.log = []; self.unit = 0
        self.rule_losses = {}                 # prequential losses of the combined predictors

    def add(self, expert, now=None):
        self.experts[expert.name] = expert
        for mx in self.mix.values():
            mx.add(expert.name)
        for mx in self.pa.values():
            mx.add(expert.name)
        self.log.append(dict(ev="EXPERT_BIRTH", name=expert.name, kind=expert.kind, t=now))

    def remove(self, name, now=None, why=""):
        self.experts.pop(name, None)
        for mx in list(self.mix.values()) + list(self.pa.values()):
            mx.remove(name)
        self.log.append(dict(ev="EXPERT_REMOVED", name=name, t=now, why=why))

    def replace(self, expert, now=None):
        """Same name, new feature map (e.g. retrained learned coordinates): credit history is kept."""
        self.experts[expert.name] = expert
        self.log.append(dict(ev="EXPERT_REPLACED", name=expert.name, t=now))

    def ready(self):
        return {n: e for n, e in self.experts.items() if e.ready()}

    # ------------------------------------------------------------ prediction
    def expert_preds(self, items, names=None):
        E = self.ready(); names = names or list(E)
        out = {}
        for n in names:
            out[n] = [rollout(E[n], it["ctxO"], it["ctxA"], it["futA"]) for it in items]
        return out

    def combine(self, preds, rule):
        mx = self.mix[rule]
        w = dict(zip(mx.names, mx.w()))
        names = [n for n in preds if w.get(n, 0) > 0]
        tot = sum(w[n] for n in names)
        if not names or tot <= 0:
            return None
        return [sum(w[n] / tot * preds[n][i] for n in names) for i in range(len(next(iter(preds.values()))))]

    def pa_choice(self):
        E = list(self.ready())
        ch = {}
        for b, mx in self.pa.items():
            w = dict(zip(mx.names, mx.w()))
            cand = [n for n in E if n in w]
            ch[b] = max(cand, key=lambda n: w[n]) if cand else None
        return ch

    def composite(self, items):
        E = self.ready(); ch = self.pa_choice()
        names = list(E); idx = {n: i for i, n in enumerate(names)}
        default = max(names, key=lambda n: dict(zip(self.mix["mpp"].names, self.mix["mpp"].w())).get(n, 0))
        choice = {b: idx[ch.get(b) or default] for b in range(self.m)}
        exps = [E[n] for n in names]
        return [rollout_composite(exps, choice, it["ctxO"], it["ctxA"], it["futA"]) for it in items], {b: names[i] for b, i in choice.items()}

    def predict(self, ctxO, ctxA, futA, how):
        """how: expert name | rule name | 'pa' | rule+'_hard' (argmax expert of that rule)."""
        it = [dict(ctxO=ctxO, ctxA=ctxA, futA=futA)]
        if how in self.experts:
            return rollout(self.experts[how], ctxO, ctxA, futA)
        if how == "pa":
            return self.composite(it)[0][0]
        if how.endswith("_hard"):
            mx = self.mix[how[:-5]]; E = self.ready()
            w = dict(zip(mx.names, mx.w())); best = max([n for n in E], key=lambda n: w.get(n, 0))
            return rollout(self.experts[best], ctxO, ctxA, futA)
        P = self.expert_preds(it)
        return self.combine(P, how)[0]

    # ------------------------------------------------------------ prequential step
    def score_episode(self, ep, extra_preds=None):
        """Called BEFORE the episode enters any statistics. Returns per-expert / per-rule losses."""
        if self.m is None:      # F-R6-1: the number of actions comes from the experts, not from one episode
            ms = [getattr(e, "m", None) or getattr(getattr(e, "kc", None), "m", None) or getattr(getattr(e, "g", None), "m", None)
                  for e in self.experts.values()]
            ms = [x for x in ms if x]
            self.m = int(max(ms)) if ms else int(ep["A"].max()) + 1
        items = windows(ep, H=self.H)
        E = self.ready()
        if not E or not items:
            return None
        P = self.expert_preds(items)
        fut = [it["futO"] for it in items]
        L = {n: np.log(np.mean([mse_std(p, f, self.sd) for p, f in zip(P[n], fut)]) + 1e-12) for n in P}
        rule_L = {}
        for r in self.mix:
            c = self.combine(P, r)
            if c is not None:
                rule_L[r] = np.log(np.mean([mse_std(p, f, self.sd) for p, f in zip(c, fut)]) + 1e-12)
            hard = max(E, key=lambda n: dict(zip(self.mix[r].names, self.mix[r].w())).get(n, 0))
            rule_L[r + "_hard"] = L[hard]
        if self.pa:
            cp, ch = self.composite(items)
            rule_L["pa"] = np.log(np.mean([mse_std(p, f, self.sd) for p, f in zip(cp, fut)]) + 1e-12)
        for k, fn in (extra_preds or {}).items():
            pr = [fn(it) for it in items]
            rule_L[k] = np.log(np.mean([mse_std(p, f, self.sd) for p, f in zip(pr, fut)]) + 1e-12)
        # per-action one-step credit
        one = self._one_step_losses(ep, E)
        for b in range(self.m):
            if b not in self.pa:
                self.pa[b] = Mixer(self.pa_rule)
                for n in self.experts:
                    self.pa[b].add(n)
            self.pa[b].update({n: one[n].get(b, np.nan) for n in one})
        for mx in self.mix.values():
            mx.update(L)
        self.unit += 1
        for k, v in rule_L.items():
            self.rule_losses.setdefault(k, []).append((self.unit, float(v)))
        for k, v in L.items():
            self.rule_losses.setdefault("expert:" + k, []).append((self.unit, float(v)))
        return dict(experts=L, rules=rule_L)

    def _one_step_losses(self, ep, E):
        O, A = ep["O"], ep["A"]; out = {}
        for n, e in E.items():
            st = e.start(O[None, :1], A[None, :0]); x = O[0:1].astype(float); err = {}
            for t in range(len(A)):
                a = A[t:t + 1]
                dx, aux = e.incr(st, x, a)
                xn_true = O[t + 1:t + 2]
                err.setdefault(int(a[0]), []).append(float(np.sum(((x + dx - xn_true) / self.sd) ** 2)))
                st = e.advance(st, aux, x, xn_true, a); x = xn_true          # teacher forced
            out[n] = {b: float(np.log(np.mean(v) + 1e-12)) for b, v in err.items()}
        return out

    def observe(self, ep, eps_so_far=None):
        """After scoring: closed-form statistics of every expert absorb the episode."""
        for e in self.experts.values():
            e.update(ep["O"], ep["A"])

    def to_json(self):
        return dict(experts={n: e.to_json() for n, e in self.experts.items()}, mix={r: m.to_json() for r, m in self.mix.items()},
                    pa={int(b): m.to_json() for b, m in self.pa.items()}, log=self.log,
                    rule_losses={k: v for k, v in self.rule_losses.items()})
