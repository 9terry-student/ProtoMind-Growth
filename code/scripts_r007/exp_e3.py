"""R7-E3 — knowledge formation value (KFV) inquiry.

E3a (roots 957701-957705; worlds modek, gate, pend; the official-free synthetic worlds allow action choice):
  20 acquisition episodes x 50 steps chosen by the policy; the acting Core updates online (KnowledgeCore grammar
  rounds 4/8/12/16 + ledger, prequential pool K/RPI/LIN (+ MODE when the Core's own held-out test prefers K>1
  modes; refits 4/8/12/16/20). CLOSED FORM ONLY: no gradient-trained coordinates (registered gradient budget kept
  for E2a); otherwise R6-E2's Core.
  Policies: uniform | info (R005 one-step) | hcd_op (R006 I_op: operator information anywhere) | hcd (R006) |
            kfv_op (use-weighted operator KFV) | kfv_hcd (KFV + R006 hypothesis groups) | diverse (coverage only)
  Separation: KCy = passive Yoked Core on the same episodes (experience vs interaction);
  D = later learning on 20 identical uniform episodes (closed-form updates).
  Knowledge formation record: grammar admissions (time, signature), mode-model formation (time, K), conflict alarms.
  EVALUATOR_ONLY: NMSE (u, shift[, charge]), hidden-state identification (modek, gate), decision task.
E3b (roots 957711-957718): conditional-law questions (R6-E5b worlds conserve / condconserve / nonconserve,
  8 episodes, LawCore poly2). Policies: uniform | r005_active | hcd_law (R006) | kfv_joint (hypothesis unit = action
  set, plans = action orders) | diverse_law (least-visited ordered pair). Metric: correct condition set S*, false
  common law, action/pair counts, trajectory of S*."""
import time
import numpy as np
from hcd.worlds import WORLDS, make_eval, score, rngs, Interface, make_eval_ctrl, ctrl_score
from loom0.envs import collect_episode
from kcloom.laws import LawCore
from kcloom.worlds import conserving_actions
from kcloom.inquiry import Inquirer
from scripts_r006.exp_e2 import Core, choose_ctrl, state_accuracy, N_ACQ, N_LATER, T
from scripts_r006.exp_e5 import law_episode, hcd_law_plan
from kcd.kfv import KFVAgent, kfv_joint_plan, diverse_law_action
from hcd.modes import select_modes

POL_A = ("uniform", "info", "hcd_op", "hcd", "kfv_op", "kfv_hcd", "diverse")
POL_B = ("uniform", "r005_active", "hcd_law", "kfv_joint", "diverse_law")


def jobs():
    J = [dict(id=f"E3a_{w}_{r}_{p}", part="a", world=w, root=r, policy=p, cost=6) for w in ("modek", "gate", "pend") for r in range(957701, 957706) for p in POL_A]
    J += [dict(id=f"E3b_{w}_{r}_{p}", part="b", world=w, root=r, policy=p, cost=1)
          for w in ("conserve", "condconserve", "nonconserve") for r in range(957711, 957719) for p in POL_B]
    return J


def p1_jobs():
    return [dict(id=f"P1E3a_pend_957151_{p}", part="a", world="pend", root=957151, policy=p, cost=6) for p in ("kfv_op", "hcd_op")] + \
           [dict(id=f"P1E3b_condconserve_957152_{p}", part="b", world="condconserve", root=957152, policy=p, cost=1) for p in ("kfv_joint", "hcd_law")]


def run_a(job):
    rw, rx, re_, cseed, rb = rngs(job["root"])
    world = WORLDS[job["world"]](rw); d_o, m = world.d_o, world.m
    evs = dict(u=make_eval(world, re_, ctx_policy="uniform", seq="uniform"), shift=make_eval(world, re_, ctx_policy="blocked", seq="alternating"))
    if job["world"] == "gate":
        evs["charge"] = make_eval(world, re_, ctx_policy="charge", seq="charge")
    task = make_eval_ctrl(world, np.random.default_rng([job["root"], 11]))
    later = [collect_episode(world, np.random.default_rng([job["root"], 13, i])) for i in range(N_LATER)]
    t0 = time.time()
    C = Core(d_o, m, cseed); iface = Interface(world, rx, T=T); arng = np.random.default_rng(cseed + 1)
    pol = job["policy"]
    agent = KFVAgent(C.kc, None, pol, arng)
    eps = []
    for e in range(N_ACQ):
        agent.pool = C.pool; agent.modes = C.modes
        O = [iface.reset()]; A = []
        agent.begin_episode(O[0])
        for t in range(T):
            a = agent.act(O, A)
            O.append(iface.step(a)); A.append(int(a))
            agent.observe_step(O[-2], O[-1], int(a))
        prop = np.array([np.nan if (p.get("p_first") is None) else p["p_first"] for p in agent.prop[-T:]])
        ep = dict(O=np.array(O), A=np.array(A, int), prop=prop); eps.append(ep)
        C.observe(ep, e + 1, eps, train=False, alarm=agent.alarm_ep)
    formation = dict(admissions=[dict(sig=it.sig, born=it.born, live_since=it.live_since, state=it.state) for it in C.kc.ledger.items
                                 if it.kind == "grammar" and it.live_since is not None],
                     modes=[dict(n=r.get("n"), K=r.get("K_selected", r.get("K"))) for r in C.mode_reports if "n" in r and r.get("ev") != "ROUND"],
                     alarms=agent.alarms)
    acq = dict(agent=agent.summary(), action_counts=np.bincount(np.concatenate([e["A"] for e in eps]), minlength=m).tolist(),
               propensity_records=agent.prop[:300], mode_reports=C.mode_reports, formation=formation)
    O_all = np.vstack([e["O"] for e in eps]); acq["obs_range"] = dict(lo=O_all.min(0), hi=O_all.max(0))
    Y = Core(d_o, m, cseed)
    for i, ep in enumerate(eps):
        Y.observe(ep, i + 1, eps, train=False)
    K_true = getattr(world, "K", 2); res = {}
    for lab, X in (("KCon", C), ("KCy", Y)):
        r = {}
        for k, ev in evs.items():
            for how in ("mpp", "pa", "K"):
                try:
                    r[f"{how}_{k}"] = score(X.pool.predict(ev["ctxO"], ev["ctxA"], ev["futA"], how), ev)
                except Exception as ex:
                    r[f"{how}_{k}"] = dict(error=repr(ex))
        r["ctrl_mpp"] = ctrl_score(world, task, choose_ctrl(X.pool, task, m, "mpp"))
        if job["world"] in ("modek", "gate"):
            r["state_id"] = state_accuracy(X.modes, task, K_true if job["world"] != "gate" else 2)
        r["weights"] = dict(zip(X.pool.mix["mpp"].names, X.pool.mix["mpp"].w().round(4).tolist())); r["lift"] = X.kc.lift.sigs()
        res[lab] = r
    D = {}
    for lab, X in (("KCon", C), ("KCy", Y)):
        losses = []
        for i, ep in enumerate(later):
            n = N_ACQ + i + 1; out = X.pool.score_episode(ep)
            losses.append(dict(n=n, mpp=out["rules"].get("mpp") if out else None, K=out["experts"].get("K") if out else None))
            X.kc.observe(ep); X.pool.observe(ep)
            if n > 4:
                X.kc.evaluate_open()
            if n in (30, 40) and X.kc.mu is not None:
                sm, rep = select_modes(X.kc.eps, d_o, m, X.kc.mu, X.kc.sd, cseed + n)
                if sm.K > 1:
                    sm.name = "MODE"; X.modes = sm; (X.pool.replace if "MODE" in X.pool.experts else X.pool.add)(sm, now=n)
        D[lab] = losses
        D[lab + "_final_u"] = score(X.pool.predict(evs["u"]["ctxO"], evs["u"]["ctxA"], evs["u"]["futA"], "mpp"), evs["u"])
    return dict(acquisition=acq, models=res, later=D, prequential_acq=C.pq, knowledge=C.kc.to_json(), wall=time.time() - t0)


def run_b(job):
    rw, rx, re_, cseed, rb = rngs(job["root"])
    world = WORLDS[job["world"]](rw); truth = conserving_actions(world); m = world.m
    pr = np.random.default_rng(cseed + 5); lc = LawCore(world.d_o, m, cseed, tanh_feats=0, knots=0)
    eps = []; counts = np.zeros((m, m)); vals = []
    for e in range(8):
        pol = job["policy"]; A_all = [int(a) for x in eps for a in x["A"]]
        if pol == "uniform" or e < 2:
            ch = lambda A: [int(pr.integers(m))]
        elif pol == "r005_active":
            ch = lambda A: [lc.next_action(A, pr)]
        elif pol == "hcd_law":
            ch = lambda A: hcd_law_plan(lc, m, pr)
        elif pol == "kfv_joint":
            def ch(A, A_all=A_all):
                plan, v = kfv_joint_plan(lc, m, A_all + list(A), pr); vals.append(v); return plan
        else:
            def ch(A, A_all=A_all):
                return [diverse_law_action(A_all + list(A), m, counts)]
        ep = law_episode(world, rx, ch); eps.append(ep)
        for i in range(1, len(ep["A"])):
            counts[ep["A"][i - 1], ep["A"][i]] += 1
        if e >= 1:
            lc.analyse(eps, now=e + 1)
    h = lc.history[-1]; S = h["law"]["S"] if h["law"] else []
    common_truth = truth if len(truth) >= 2 else []
    correct = (sorted(S) == sorted(common_truth)) if common_truth else (len(S) <= 1)
    false_common = (len(S) >= 2 and sorted(S) != sorted(common_truth) and not set(S) <= set(common_truth))
    traj = [dict(t=x["t"], S=(x["law"]["S"] if x["law"] else []), open=x["open_hypothesis"]) for x in lc.history]
    return dict(truth=truth, S=S, correct=bool(correct), false_common=bool(false_common), trajectory=traj,
                action_counts=np.bincount(np.concatenate([e["A"] for e in eps]), minlength=m), pair_counts=counts,
                per_action=h["per_action"], cands=h["cands"], n_valid=h["n_valid"], kfv_values=[v for v in vals if v is not None][:200])


def run(job):
    t0 = time.time()
    out = run_a(job) if job["part"] == "a" else run_b(job)
    out["wall"] = time.time() - t0
    return out
