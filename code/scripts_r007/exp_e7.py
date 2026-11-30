"""R7-E7 — the integrated cycle: experience -> knowledge -> hypotheses -> questions -> experience -> new knowledge.
Roots 958101-958108. ChainWorld v3 WITH action choice (actions set x's operating point; the memory structures are
excited differently by different action orders), 64 episodes x 50 steps, TKnowledgeCore (knowledge generator,
budget 30, max depth 4, rounds every 4 episodes 4..60, capacity and novelty rules).
Variants (2 x 2 + 1):
  passive_human   uniform actions, human-fixed proposer order                     (= R7-E4 knowledge generator)
  passive_learned uniform actions, learned proposer (U_new = M(U, K, e): candidate order learned from the Core's
                  own ledger outcomes per structural key; CORE_GENERATED meta-knowledge)
  kfv_human       KFV inquiry (kcd.kfv: use-weighted operator knowledge value of action plans on the Core's
                  current knowledge system), human order
  kfv_learned     KFV inquiry + learned proposer (the full cycle)
  diverse_learned diversity-only plans (state coverage) + learned proposer
Metrics: prequential H-step loss on the Core's own episodes (note: experience differs between policies -> the
EVALUATOR_ONLY NMSE on a fixed uniform evaluation set and on 16 identical later uniform episodes (closed form)
decide), formation (depth, generation, first admission of the generating structures), and the lineage record:
for every admitted tree its parents, the experience before its birth (episodes, action counts, KFV plan values),
the hypotheses built from it (children born, children admitted) and the follow-up experience."""
import time
import numpy as np
from hcd.worlds import make_eval, score, rngs, Interface
from loom0.envs import collect_episode
from kcd.kcore import TKnowledgeCore
from kcd.kfv import KFVAgent
from kcd import trees as T
from kcd.worlds7 import ChainWorld, true_structures, structure_match
from hcd.experts import KCoreExpert, rollout, windows
from hcd.pool import mse_std

N_EP, T_EP, N_LATER = 64, 50, 16
ROUNDS = tuple(range(4, 61, 4))
CK = (16, 32, 48, 64)
VARIANTS = dict(passive_human=("uniform", "human"), passive_learned=("uniform", "learned"), kfv_human=("kfv_op", "human"),
                kfv_learned=("kfv_op", "learned"), diverse_learned=("diverse", "learned"))


def jobs():
    return [dict(id=f"E7_{r}_{v}", root=r, variant=v, cost=8) for r in range(958101, 958109) for v in VARIANTS]


def p1_jobs():
    return [dict(id=f"P1E7_957181_{v}", root=957181, variant=v, cost=8) for v in ("kfv_learned", "passive_human")]


def run(job):
    rw, rx, re_, cseed, rb = rngs(job["root"])
    world = ChainWorld(rw); ev = make_eval(world, re_)
    later = [collect_episode(world, np.random.default_rng([job["root"], 13, i])) for i in range(N_LATER)]
    pol, prop = VARIANTS[job["variant"]]
    kc = TKnowledgeCore(world.d_o, world.m, cseed, strategy="knowledge", budget=30, max_depth=4, proposer=prop)
    agent = KFVAgent(kc, None, pol, np.random.default_rng(cseed + 1)); iface = Interface(world, rx, T=T_EP)
    eps, pq, ck, epi = [], [], {}, []; t0 = time.time()
    for e in range(N_EP):
        n = e + 1
        O = [iface.reset()]; A = []
        agent.begin_episode(O[0]); n_dec = len(agent.prop)
        for t in range(T_EP):
            a = agent.act(O, A); O.append(iface.step(a)); A.append(int(a)); agent.observe_step(O[-2], O[-1], int(a))
        ep = dict(O=np.array(O), A=np.array(A, int)); eps.append(ep)
        vals = [p.get("value") for p in agent.prop[n_dec:] if p.get("kind") == "plan"]
        epi.append(dict(n=n, actions=np.bincount(ep["A"], minlength=world.m).tolist(), n_plans=len(vals),
                        kfv_mean=float(np.mean(vals)) if vals else None))
        if kc.stats is not None:
            ex = KCoreExpert("K", kc)
            pq.append((n, float(np.log(np.mean([mse_std(rollout(ex, it["ctxO"], it["ctxA"], it["futA"]), it["futO"], kc.sd) for it in windows(ep)]) + 1e-12))))
        kc.observe(ep)
        if n in ROUNDS:
            kc.grammar_round()
        if n > 4:
            kc.evaluate_open()
        if n in CK:
            ck[n] = dict(score(kc.predict(ev), ev), lift=kc.lift.sigs())
    lin = kc.lineage(); admitted = [x for x in lin if x["live_since"] is not None]
    # ---- lineage record (experience -> knowledge -> hypotheses -> experience -> knowledge)
    record = []
    for x in admitted:
        kids = [y for y in lin if x["sig"] in (y["parents"] or [])]
        before = [d for d in epi if d["n"] <= x["born"]]; after = [d for d in epi if d["n"] > (x["live_since"] or N_EP)]
        record.append(dict(knowledge=x["sig"], gen=x["gen"], depth=x["depth"], parents=x["parents"], born=x["born"], live=x["live_since"],
                           experience_before=dict(n_eps=len(before), actions=np.sum([d["actions"] for d in before], 0).tolist() if before else None,
                                                  kfv_mean=float(np.nanmean([d["kfv_mean"] for d in before if d["kfv_mean"] is not None])) if any(d["kfv_mean"] is not None for d in before) else None),
                           hypotheses_from_it=dict(born=[y["sig"] for y in kids], admitted=[y["sig"] for y in kids if y["live_since"] is not None]),
                           experience_after=dict(n_eps=len(after), actions=np.sum([d["actions"] for d in after], 0).tolist() if after else None)))
    targets = true_structures(); formed = {}
    for name, tgt in targets.items():
        hit = [x for x in admitted if structure_match(T.from_list(next(c for c in kc.ledger.items if c.sig == x["sig"]).payload.args[0]), tgt)]
        formed[name] = dict(formed=bool(hit), first_live=min([x["live_since"] for x in hit]) if hit else None, sigs=[x["sig"] for x in hit])
    # ---- later learning on identical uniform episodes (closed form, no new grammar rounds)
    lat = []
    for i, ep in enumerate(later):
        ex = KCoreExpert("K", kc)
        lat.append(float(np.log(np.mean([mse_std(rollout(ex, it["ctxO"], it["ctxA"], it["futA"]), it["futO"], kc.sd) for it in windows(ep)]) + 1e-12)))
        kc.observe(ep)
        kc.evaluate_open()
    final = dict(score(kc.predict(ev), ev), lift=kc.lift.sigs())
    return dict(prequential=pq, checkpoints=ck, later=lat, final_after_later=final, lineage=lin, lineage_record=record,
                formed_EVALUATOR_ONLY=formed, episodes=epi, op_stats={"|".join(map(str, k)): v for k, v in kc.op_stats.items()},
                op_log=kc.op_log, agent=agent.summary(), n_screened=kc.n_screen,
                max_depth_admitted=max([x["depth"] for x in admitted] or [0]), max_gen_admitted=max([x["gen"] for x in admitted] or [0]),
                knowledge_log=kc.log, wall=time.time() - t0)
