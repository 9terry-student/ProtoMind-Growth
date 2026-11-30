"""R6-E6 — integrated cycle in one life: experience -> knowledge -> hypotheses -> inquiry -> experience.
Roots 955001-955008. Worlds: modek and hidden, each as A (10 episodes) -> B (10, unannounced redraw) -> A (10).

One Core per variant, closed form only (no gradient: every variant has the same zero gradient budget):
  knowledge   KnowledgeCore grammar + ledger (rounds 4/8/12/16/20/24 + conflict-triggered rounds)
  contexts    hcd.contexts library (preserve / reactivate) over the knowledge coordinates
  states      latent-mode hypotheses refit at 4/8/.../28 and after conflicts (hcd.modes)
  inquiry     HCD agent; MODEL hypotheses = preserved contexts (weighted by their pool weights) + mode model;
              STATE hypotheses from the mode model; GRAMMAR hypotheses from open ledger items
Variants (same world stream, same number of episodes):
  full        everything above
  parent_off  formed knowledge cannot feed later formation: no grammar rounds, no mode hypotheses, no context
              births (one context); the agent keeps operator-information questions only
  wrong       full, but the Core starts with WRONG knowledge formed by a passive Core that lived 12 episodes in a
              world of a DIFFERENT class with the same interface (modek <-> hidden): its LIVE grammar coordinates
              (as LIVE ledger items), its latent-mode model (used until the first refit at episode 8) and its
              experience inside the first context's statistics (provenance INJECTED_WRONG). The ledger, the mode
              refits and the context test must find and overcome it.
  passive     full structure, uniform actions (no inquiry)
Metrics: prequential log MSE per episode (Core-side; prediction of the context system 'inf'), phase means and the
first 3 episodes after each change; EVALUATOR_ONLY NMSE at 10/13/20/23/30 and state identification (modek);
knowledge events (births, reactivations, admissions, retirements of injected items)."""
import time
import numpy as np
from hcd.worlds import WORLDS, make_eval, score, rngs, Interface, make_eval_ctrl
from loom0.envs import collect_episode
from kcloom.knowledge import KnowledgeCore
from kcloom.ledger import Item, LIVE
from hcd.contexts import ContextSystem
from hcd.experts import windows, rollout
from hcd.pool import mse_std
from hcd.modes import select_modes
from hcd.inquiry import HCDAgent

PH = 10; T = 50
ROUNDS = (4, 8, 12, 16, 20, 24)
MODE_FITS = (8, 12, 16, 20, 24, 28)
VARIANTS = ("full", "parent_off", "wrong", "passive")
CK = (10, 13, 20, 23, 30)


def jobs():
    return [dict(id=f"E6_{w}_{r}_{v}", world=w, root=r, variant=v, cost=6) for w in ("modek", "hidden") for r in range(955001, 955009) for v in VARIANTS]


def p1_jobs():
    return [dict(id=f"P1E6_{w}_954161_{v}", world=w, root=954161, variant=v, cost=6) for w in ("hidden",) for v in ("full", "wrong", "parent_off")]


class PoolView:
    """Adapter: the context library as the HCD agent's MODEL hypothesis pool (+ the mode model)."""

    def __init__(self, cs, modes):
        self.cs, self.modes = cs, modes
        from hcd.pool import Mixer
        self.mix = {"mpp": self}

    @property
    def names(self):
        return list(self.ready())

    def w(self):
        w = dict(zip(self.cs.mix.names, self.cs.mix.w())) if self.cs.mode.startswith("library") else {}
        R = self.ready(); v = np.array([w.get(n, 0.3 if n == "MODE" else 1.0) for n in R]); return v / v.sum()

    def ready(self):
        R = dict(self.cs.ready())
        if self.modes is not None and self.modes.K > 1:
            R["MODE"] = self.modes
        return R


DONOR = dict(modek="hidden", hidden="modek")


def donor_knowledge(world_cls, root, d_o, m):
    """Knowledge formed by a passive Core in a world of another class with the same interface (12 episodes)."""
    r = np.random.default_rng([root, 99]); w = world_cls(r)
    kc = KnowledgeCore(d_o, m, int(r.integers(1 << 30))); eps = []
    for i in range(12):
        ep = collect_episode(w, r); eps.append(ep); kc.observe(ep)
        if i + 1 in (4, 8, 12):
            kc.grammar_round()
        if i + 1 > 4:
            kc.evaluate_open()
    sm, _ = select_modes(eps, d_o, m, kc.mu, kc.sd, int(r.integers(1 << 30)))
    return kc, sm, eps


def run(job):
    rw, rx, re_, cseed, rb = rngs(job["root"])
    cls = WORLDS[job["world"]]; wA, wB = cls(rw), cls(rw)
    worlds = [wA] * PH + [wB] * PH + [wA] * PH; lab = ["A"] * PH + ["B"] * PH + ["A"] * PH
    d_o, m = wA.d_o, wA.m
    evA, evB = make_eval(wA, re_), make_eval(wB, re_)
    tA = make_eval_ctrl(wA, np.random.default_rng([job["root"], 21])); tB = make_eval_ctrl(wB, np.random.default_rng([job["root"], 22]))
    v = job["variant"]; t0 = time.time()
    kc = KnowledgeCore(d_o, m, cseed); cs = None; modes = None; events = []
    if v == "wrong":
        dk, dm, deps = donor_knowledge(WORLDS[DONOR[job["world"]]], job["root"], d_o, m)
        for c in dk.lift.coords:
            it = Item("grammar", c.sig, c, 1, provenance="INJECTED_WRONG"); it.state = LIVE; it.live_since = 1
            kc.ledger.add(it, 0)
        kc.lift = dk.lift.copy(); modes = dm if dm.K > 1 else None
        events.append(dict(ev="INJECTED", lift=dk.lift.sigs(), K=dm.K))
    pol = "uniform" if v == "passive" else ("hcd" if v != "parent_off" else "hcd_op")
    agent = HCDAgent(kc, None, pol, np.random.default_rng(cseed + 1))
    ifaces = {id(wA): Interface(wA, rx), id(wB): Interface(wB, rx)}
    eps = []; pq = []; ck = {}
    for e in range(3 * PH):
        n = e + 1; w = worlds[e]; it_ = ifaces[id(w)]
        if cs is not None:
            agent.pool = PoolView(cs, modes)
        agent.modes = modes
        O = [it_.reset()]; A = []; agent.begin_episode(O[0])
        for t in range(T):
            a = agent.act(O, A); O.append(it_.step(a)); A.append(int(a)); agent.observe_step(O[-2], O[-1], int(a))
        ep = dict(O=np.array(O), A=np.array(A, int), prop=np.array([p.get("p_first") if p.get("p_first") is not None else np.nan for p in agent.prop[-T:]], float))
        eps.append(ep)
        # ---- prequential score (before the episode is used)
        if cs is not None:
            sc = cs.score(ep)
            if sc is not None:
                pq.append(dict(n=n, label=lab[e], inf=sc.get("sys_inf", sc["sys"]), mix=sc["sys"]))
            cs.observe(ep, sc, n, truth=lab[e])
        kc.observe(ep)
        alarm = agent.alarm_ep and v != "parent_off"
        if v != "parent_off":
            if n in ROUNDS or (alarm and n > 4):
                kc.grammar_round(); events.append(dict(ev="ROUND", n=n, trigger="schedule" if n in ROUNDS else "conflict"))
            if (n in MODE_FITS or (alarm and n > 4)) and kc.mu is not None:
                sm, rep = select_modes(eps[-12:], d_o, m, kc.mu, kc.sd, cseed + n)
                modes = sm if sm.K > 1 else None; events.append(dict(ev="MODES", n=n, K=rep["K"], ll=rep["heldout_ll"]))
        if n > 4:
            kc.evaluate_open()
        if n == 4 or (cs is None and kc.mu is not None):
            cs = ContextSystem("library" if v != "parent_off" else "pool1", d_o, m, kc)
            for j, ep_j in enumerate(eps):
                cs.observe(ep_j, None, j + 1, truth=lab[j])
            if v == "wrong":                                   # donor experience inside the first context
                c0 = cs.ctx[cs.order[0]]
                for dep in deps:
                    cs.eps.append(dep); c0["eps"].append(len(cs.eps) - 1); c0["expert"].update(dep["O"], dep["A"])
                events.append(dict(ev="INJECTED_CONTEXT_EXPERIENCE", n=n, n_eps=len(deps)))
        if n in CK and cs is not None:
            ev = evA if lab[e] == "A" else evB
            r = dict(label=lab[e], inf=score(cs.predict(ev, "inf" if cs.mode.startswith("library") else "active"), ev))
            if modes is not None and job["world"] == "modek":
                task = tA if lab[e] == "A" else tB
                B = modes.start(task["ctxO"], task["ctxA"])["b"]; zc = B.argmax(1); z = task["z_end"].astype(int)
                import itertools
                r["state_acc"] = max(float(np.mean(np.array(p)[zc] == z)) for p in itertools.permutations(range(max(3, modes.K)), modes.K))
            elif job["world"] == "modek":
                task = tA if lab[e] == "A" else tB; z = task["z_end"].astype(int)
                r["state_acc"] = float(np.bincount(z, minlength=3).max() / len(z)); r["state_acc_chance"] = True
            r["lift"] = kc.lift.sigs(); r["n_ctx"] = len(cs.ctx)
            ck[n] = r
    injected = [dict(sig=i.sig, state=i.state, reason=i.reason) for i in kc.ledger.items if i.provenance == "INJECTED_WRONG"]
    return dict(prequential=pq, checkpoints=ck, events=events, injected=injected, agent=agent.summary(), contexts=cs.to_json(),
                knowledge=kc.to_json(), labels=lab, wall=time.time() - t0, modes=None if modes is None else modes.to_json())
