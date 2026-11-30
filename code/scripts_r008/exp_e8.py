"""R8-E8 - the integrated KC-LOOM-G life: experience -> knowledge -> GKC -> new hypotheses -> generative inquiry ->
new knowledge -> later learning. Roots 961301-961310 (E8 block moved after the seed adjudication).
CompWorld8 WITH action choice (actions move the drivers' operating points; 4 actions), 64 episodes x 50 steps,
rounds every 4 episodes, max depth 5, budget 30, then 16 identical later uniform episodes.
Variants:
  passive_g   uniform actions, kfunc_gkc generator
  diverse_g   diversity-only plans, kfunc_gkc
  kfv_r7      R007 integrated cycle (KFV + R007 knowledge generator + learned proposer)
  kfv_g       KFV + kfunc_gkc
  kfvgen_g    KC-LOOM-G: generative inquiry (KFV + open-hypothesis excitation weighted by GKC) + kfunc_gkc
Metrics: EVALUATOR_ONLY NMSE (uniform and alternating evaluation sets) at 16..64 and after later learning,
prequential loss on the identical later episodes, exact and functional formation of gen1..gen4 and side,
multi-generation lineage (children / grandchildren of each admitted item), GKC table, CPU."""
import time
import numpy as np
from kcloom.worlds import make_eval, score, rngs, Interface
from loom0.envs import collect_episode
from kcd.kcore import TKnowledgeCore
from kcg.worlds8 import CompWorld8
from kcg.gcore import GCore
from kcg.inquiry import KFVPlus, KFVG
from kcg.life import preq, step_episode, summarize

N_EP, T_EP, N_LATER = 64, 50, 16
VARIANTS = dict(passive_g=("uniform", "g"), diverse_g=("diverse", "g"), kfv_r7=("kfv_op", "r7"), kfv_g=("kfv_op", "g"), kfvgen_g=("kfv_gen", "g"))


def jobs():
    return [dict(id=f"E8_{r}_{v}", root=r, variant=v, cost=9) for r in range(961301, 961311) for v in VARIANTS]


def p1_jobs():
    return [dict(id=f"P1E8_960151_{v}", root=960151, variant=v, cost=9) for v in ("kfvgen_g", "passive_g")]


def run(job):
    rw, rx, re_, cseed, rb = rngs(job["root"])
    w = CompWorld8(rw); ev = make_eval(w, re_); ev2 = make_eval(w, np.random.default_rng([job["root"], 21]), seq="alternating")
    later = [collect_episode(w, np.random.default_rng([job["root"], 13, i])) for i in range(N_LATER)]
    pol, core = VARIANTS[job["variant"]]
    kc = (TKnowledgeCore(w.d_o, w.m, cseed, strategy="knowledge", budget=30, max_depth=5, proposer="learned") if core == "r7"
          else GCore(w.d_o, w.m, cseed, gen="kfunc_gkc", budget=30, max_depth=5))
    rng = np.random.default_rng(cseed + 1)
    agent = KFVG(kc, None, "kfv_gen", rng) if pol == "kfv_gen" else KFVPlus(kc, None, pol, rng)
    iface = Interface(w, rx, T=T_EP); eps, pq, ck = [], [], {}; t0 = time.process_time(); targets = w.true_structures()
    for e in range(N_EP):
        n = e + 1; O = [iface.reset()]; A = []
        agent.begin_episode(O[0])
        for t in range(T_EP):
            a = agent.act(O, A); O.append(iface.step(a)); A.append(int(a)); agent.observe_step(O[-2], O[-1], int(a))
        ep = dict(O=np.array(O), A=np.array(A, int)); eps.append(ep)
        if kc.stats is not None:
            pq.append((n, preq(kc, ep)))
        step_episode(kc, ep, n)
        if n in (16, 32, 48, 64):
            ck[n] = dict(score(kc.predict(ev), ev), alt=score(kc.predict(ev2), ev2), lift=kc.lift.sigs())
    lat = []
    for ep in later:
        lat.append(preq(kc, ep)); kc.observe(ep); kc.evaluate_open()
    res = summarize(kc, targets, ck, pq, t0, dict(agent=agent.summary(),
                    action_counts=np.bincount(np.concatenate([x["A"] for x in eps]), minlength=w.m).tolist()))
    res["later"] = lat; res["final_after_later"] = dict(score(kc.predict(ev), ev)); res["final_alt"] = dict(score(kc.predict(ev2), ev2))
    lin = res["lineage"]; adm = [x for x in lin if x["live_since"] is not None]
    kids = {x["sig"]: [y["sig"] for y in adm if x["sig"] in (y["parents"] or [])] for x in adm}
    res["lineage_depth"] = dict(n_admitted=len(adm), with_children=sum(1 for v in kids.values() if v),
                                with_grandchildren=sum(1 for s, v in kids.items() if any(kids.get(c) for c in v)))
    res["knowledge"]["log"] = res["knowledge"]["log"][-30:]
    return res
