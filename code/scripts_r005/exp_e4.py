"""E4 — law and theory formation: conditional / exact-vs-approximate laws, active counterexample search,
law use in prediction. Roots 951801-951808. No gradient training.

Worlds (EVALUATOR_ONLY truth): conserve (all 4 actions conserve |s|^2), condconserve (actions 0,1 conserve,
2,3 break it), nonconserve (none), energy (all 3 conserve the NON-polynomial H = w^2/2 - cos th),
energy_nc (each action conserves its own H_a; no common law).
Policies with an 8-episode budget: uniform, blocked (habit), active (2 uniform episodes, then the Core picks
actions to test its current law: most uncertain per-action verdict first).
Dictionaries: poly2 (x, x x) and poly2add (+ additive 1-D tanh basis per coordinate at Core data quantiles).
Metrics: correct condition set (S* == truth; for no-common-law worlds |S*| <= 1), false common-law approval,
|corr(q, true invariant)| on fresh test trajectories, revision events, and the law-projection effect on the
closed-form predictor (Core adoption decision from its own held-out episodes vs evaluator outcome)."""
import numpy as np
from kcloom.worlds import WORLDS, make_eval, score, rngs, true_invariant, conserving_actions
from loom0.envs import collect_episode
from kcloom.laws import LawCore
from kcloom.knowledge import KnowledgeCore

E4_WORLDS = ("conserve", "condconserve", "nonconserve", "energy", "energy_nc")
POL = ("uniform", "blocked", "active")
DICTS = dict(poly2=(0, 0), poly2add=(0, 6))
N = 8


def jobs():
    return [dict(id=f"E4_{w}_{r}_{p}", world=w, root=r, policy=p, cost=1)
            for w in E4_WORLDS for r in range(951801, 951809) for p in POL]


def episode(world, rng, chooser, T=50):
    s = world.init_state(rng); O = [world.obs(s, rng)]; A = []
    for t in range(T):
        a = chooser(A); s = world.f(s, a, rng); O.append(world.obs(s, rng)); A.append(a)
    return dict(O=np.array(O), A=np.array(A, int), prop=np.full(T, np.nan))


def run(job):
    rw, rx, re_, cseed, rb = rngs(job["root"])
    world = WORLDS[job["world"]](rw)
    truth = conserving_actions(world)
    pr = np.random.default_rng(cseed + 5)
    test = [collect_episode(world, re_) for _ in range(6)]           # EVALUATOR_ONLY
    out = dict(truth=truth)
    for dname, nt in DICTS.items():
        lc = LawCore(world.d_o, world.m, cseed, tanh_feats=nt[0], knots=nt[1])
        eps = []
        for e in range(N):
            pol = job["policy"]
            if pol == "uniform" or (pol == "active" and e < 2):
                ch = lambda A: int(pr.integers(world.m))
            elif pol == "blocked":
                ch = lambda A: (A[-1] if (A and pr.random() < 0.9) else int(pr.integers(world.m)))
            else:
                ch = lambda A: lc.next_action(A, pr)
            eps.append(episode(world, rx, ch))
            if e >= 1:
                lc.analyse(eps, now=e + 1)
        h = lc.history[-1]
        S = h["law"]["S"] if h["law"] else []
        common_truth = truth if len(truth) >= 2 else []
        correct = (sorted(S) == sorted(common_truth)) if common_truth else (len(S) <= 1)
        false_common = (len(S) >= 2 and sorted(S) != sorted(common_truth) and not set(S) <= set(common_truth))
        r = dict(S=S, correct=bool(correct), false_common=bool(false_common), law=h["law"], open_hypothesis=h["open_hypothesis"],
                 n_valid=h["n_valid"], n_approx=h["n_approx"], approx_sets=h["approx_sets"],
                 per_action=h["per_action"], revisions=[x["revision"] | dict(t=x["t"]) for x in lc.history if "revision" in x],
                 action_counts=np.bincount(np.concatenate([e["A"] for e in eps]), minlength=world.m))
        inv = true_invariant(world, np.vstack([t["O"] for t in test]))
        if lc.law is not None and inv is not None:
            q = lc.phi(np.vstack([t["O"] for t in test])) @ lc.law["w"]
            r["abs_corr_true_invariant"] = float(abs(np.corrcoef(q, inv)[0, 1]))
        # law use in prediction: closed-form knowledge core with / without projection
        kc = KnowledgeCore(world.d_o, world.m, cseed)
        for i, ep in enumerate(eps[:6]):
            kc.observe(ep)
            if i + 1 == 6:
                kc.grammar_round()
        if lc.law is not None and kc.stats is not None:
            # Core-side adoption: held-out own episodes 7-8 (10-step windows)
            hold = eps[6:]
            ev_core = dict(ctxO=[], ctxA=[], futA=[], futO=[])
            for e in hold:
                for s0 in range(10, 40, 5):
                    ev_core["ctxO"].append(e["O"][:s0 + 1][-11:]); ev_core["ctxA"].append(e["A"][:s0][-10:])
                    ev_core["futA"].append(e["A"][s0:s0 + 10]); ev_core["futO"].append(e["O"][s0 + 1:s0 + 11])
            ev_core = {k: np.array(v) for k, v in ev_core.items()}
            p0 = kc.predict(ev_core); p1 = lc.project(p0, ev_core["ctxO"][:, -1], ev_core["futA"])
            e0 = float(np.mean((p0 - ev_core["futO"]) ** 2)); e1 = float(np.mean((p1 - ev_core["futO"]) ** 2))
            adopt = e1 < e0
            ev = make_eval(world, np.random.default_rng(job["root"] + 99))
            q0 = kc.predict(ev); q1 = lc.project(q0, ev["ctxO"][:, -1], ev["futA"])
            r["projection"] = dict(core_err_without=e0, core_err_with=e1, adopted=bool(adopt),
                                   eval_without=score(q0, ev)["mean"], eval_with=score(q1, ev)["mean"])
        out[dname] = r
    return out
