"""R7-E1 — use-horizon matching of knowledge credit. Lifelines 957501-957508.

R006 F-R6-10: the EB strength lambda of the functional reuse prior was chosen by ONE-STEP prequential error while the
knowledge is used in 10-step rollouts; small biases invisible at one step accumulated (permcomm 1.3-1.6x, permpoly
@20 2.2x worse than fresh). Same lifelines as R6-E4 (pendfam, polyfam, permpoly, permcomm; 4 family lives + 1 probe
life of a different structure, 20 episodes per life) on new roots.
One functional core per lifeline (template coordinates + old operator function + action correspondence, exactly
R006 'functional'); the lambda RULE is the only difference between the functional modes (same statistics):
  functional_h1     R006 rule: FTL over the lambda grid on cumulative one-step teacher-forced log error
  functional_h10    FTL on the cumulative 10-step rollout log error (the use horizon)
  functional_mh     multi-horizon credit: mean of the cumulative log errors at horizons 1, 3, 10
  functional_adapt  adaptive horizon: FTL over the three rules above, each judged by the use loss (h=10) of the
                    lambda it had chosen before the episode (meta follow-the-leader)
Horizon-matched admission: fresh (R005 ledger, H=10 prequential credit) vs fresh_adm1 (same ledger, H=1 credit).
Prequential scores at use horizons 1, 3, 10 (one 10-step rollout per window, before the episode is used);
EVALUATOR_ONLY NMSE at 2/3/5/10/20; chosen lambda per rule per episode."""
import copy, time
import numpy as np
from hcd.worlds import make_eval, score
from loom0.envs import collect_episode
from kcloom.knowledge import KnowledgeCore
from kcloom.grammar import Coord
from kcloom.ledger import Item
from hcd.experts import KCoreExpert, rollout, windows
from hcd.reuse import FunctionalPrior, estimate_perm, LAMBDAS
from scripts_r006.exp_e4 import lifeline, snapshot, first_live

N_EP = 20
ROUNDS = (4, 8, 12, 16)
CK = (2, 3, 5, 10, 20)
HS = (1, 3, 10)
RULES = ("h1", "h10", "mh", "adapt")
MODES = ("fresh", "fresh_adm1") + tuple("functional_" + r for r in RULES)


def jobs():
    return [dict(id=f"E1_{f}_{r}", fam=f, root=r, cost=5) for f in ("pendfam", "polyfam", "permcomm", "permpoly") for r in range(957501, 957509)]


def p1_jobs():
    return [dict(id=f"P1E1_{f}_957121", fam=f, root=957121, cost=5) for f in ("permcomm", "pendfam")]


def step_errors(e, ep, sd, H=10):
    """Per-step standardized squared rollout error (n_windows, H) of expert e on episode ep."""
    out = []
    for it in windows(ep, H=H):
        p = rollout(e, it["ctxO"], it["ctxA"], it["futA"])
        out.append(np.minimum((((p - it["futO"]) / sd) ** 2).mean(-1), 1e6)[0])
    return np.array(out)


def hloss(err, h):
    return float(np.log(err[:, :h].mean() + 1e-12))


class HorizonPrior(FunctionalPrior):
    """R006 FunctionalPrior + horizon-resolved prequential lambda credit; several lambda rules on one statistic."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.cumh = {h: {l: 0.0 for l in self.lambdas} for h in HS}; self.meta = {r: 0.0 for r in ("h1", "h10", "mh")}
        self.rule_lam = {r: self.lambdas[-1] for r in RULES}; self.rule_hist = []

    def _choose(self):
        c = dict(h1=min(self.cum, key=self.cum.get), h10=min(self.cumh[10], key=self.cumh[10].get),
                 mh=min(self.lambdas, key=lambda l: np.mean([self.cumh[h][l] for h in HS])))
        c["adapt"] = c[min(self.meta, key=self.meta.get)]
        return c

    def update(self, O, A):
        if self.st.n.sum() > 0:
            ep = dict(O=O, A=A); lam0 = self.lam; L10 = {}
            for l in self.lambdas:
                self.lam = l; self._K = None
                err = step_errors(self, ep, self.sd)
                if len(err):
                    for h in HS:
                        self.cumh[h][l] += hloss(err, h)
                    L10[l] = hloss(err, 10)
            if L10:
                for r in self.meta:
                    self.meta[r] += L10[self.rule_lam[r]]
            self.lam = lam0; self._K = None
        super().update(O, A)
        if self.n_eps > 1:
            self.rule_lam = self._choose()
        self.rule_hist.append(dict(n=self.n_eps, **{r: self.rule_lam[r] for r in RULES}))

    def rebuild(self, eps):
        self.cumh = {h: {l: 0.0 for l in self.lambdas} for h in HS}; self.meta = {r: 0.0 for r in ("h1", "h10", "mh")}
        self.rule_lam = {r: self.lambdas[-1] for r in RULES}; self.rule_hist = []
        super().rebuild(eps)

    def view(self, rule):
        v = copy.copy(self); v.lam = self.rule_lam[rule]; v._K = None
        return v

    def to_json(self):
        d = super().to_json(); d.update(rule_hist=self.rule_hist, meta=self.meta,
                                        cumh={str(h): {str(l): v for l, v in c.items()} for h, c in self.cumh.items()})
        return d


def run(job):
    ss = np.random.SeedSequence(job["root"]).spawn(6)
    R = lambda i: np.random.default_rng(ss[i])
    worlds = lifeline(job["fam"], R(0)); rx, re_ = R(1), R(2)
    cseeds = [int(s.generate_state(1)[0]) for s in ss[3].spawn(16)]
    lives = [dict(eps=[collect_episode(w, rx) for _ in range(N_EP)], ev=make_eval(w, re_)) for w in worlds]
    d_o, m = worlds[0].d_o, worlds[0].m
    prev = None; out = []; t0 = time.time()
    for li, L in enumerate(lives):
        cores = dict(fresh=KnowledgeCore(d_o, m, cseeds[li], norm_after=2),
                     fresh_adm1=KnowledgeCore(d_o, m, cseeds[li], norm_after=2, H=1),
                     functional=KnowledgeCore(d_o, m, cseeds[li], norm_after=2))
        fp = None; perm = list(range(m)); key = None
        rec = dict(world=worlds[li].name, prequential={md: [] for md in MODES}, ck={}, events={})

        def experts():
            ex = {k: KCoreExpert(k, cores[k]) for k in ("fresh", "fresh_adm1") if cores[k].stats is not None}
            for r in RULES:
                if fp is not None:
                    ex["functional_" + r] = fp.view(r)
                elif cores["functional"].stats is not None:
                    ex["functional_" + r] = KCoreExpert("functional", cores["functional"])
            return ex

        for i, ep in enumerate(L["eps"]):
            n = i + 1
            sd = cores["fresh"].sd
            for md, e in experts().items():
                err = step_errors(e, ep, sd)
                if len(err):
                    rec["prequential"][md].append([n] + [hloss(err, h) for h in HS])
            for md, kc in cores.items():
                kc.observe(ep)
                if n == 2 and li > 0 and md == "functional" and prev is not None:
                    for c in prev["coords"]:
                        cc = Coord.from_json(c); cc.born = n
                        kc.ledger.add(Item("grammar", cc.sig, cc, n, provenance="CORE_GENERATED_REUSED", meta=dict(from_life=li - 1)), n)
                if n in ROUNDS:
                    kc.grammar_round()
                if n > 2:
                    kc.evaluate_open()
            kc = cores["functional"]
            if li > 0 and prev is not None and kc.mu is not None:
                if n in (1, 2, 4):
                    perm, _ = estimate_perm(prev["fn"], L["eps"][:n], m); rec["events"].setdefault("perm", []).append(dict(n=n, perm=perm))
                k2 = (kc.version, tuple(perm))
                if key != k2:
                    fp = HorizonPrior("functional", d_o, m, kc.mu, kc.sd, kc.lift, (kc.Lmu, kc.Lsd), prev["fn"], perm, rho=kc.rho)
                    fp.rebuild(L["eps"][:n]); key = k2
                else:
                    fp.update(ep["O"], ep["A"])
            if n in CK:
                r = {md: score(rollout(e, L["ev"]["ctxO"], L["ev"]["ctxA"], L["ev"]["futA"]), L["ev"]) for md, e in experts().items()}
                if fp is not None:
                    r["lambda"] = dict(fp.rule_lam)
                rec["ck"][n] = r
        rec["events"].update({md: dict(first_live=first_live(kc), lift=kc.lift.sigs()) for md, kc in cores.items()})
        if fp is not None:
            rec["events"]["prior"] = dict(rule_hist=fp.rule_hist, meta=fp.meta)
        prev = dict(coords=[c.to_json() for c in cores["functional"].lift.coords], fn=snapshot(cores["functional"]))
        out.append(rec)
    return dict(lives=out, fam=job["fam"], wall=time.time() - t0, lambdas=list(LAMBDAS))
