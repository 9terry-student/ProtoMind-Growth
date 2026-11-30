"""R8-E1 - experience selection vs knowledge-conditioned generation: generator cross with Yoked Cores.
Roots 960501-960512 (12 lifelines). ChainWorld v3 with action choice (as R7-E7), 64 episodes x 50 steps, rounds every
4 episodes, budget 30 screens per round, max depth 4, then 16 identical later uniform episodes (closed form).

Data sources (who chose the actions):
  P        uniform actions (passive)
  Dkn      KFV inquiry driven by a Core with the R007 knowledge generator + learned proposer (= R7-E7 kfv_learned)
  Dleaf    KFV inquiry driven by a Core with the leaf generator (enum_resid)
  Dg       KFV inquiry driven by a KC-LOOM-G Core (kfunc_gkc generator)
Consumers (generator of the Core that learns from the data):
  leaf (enum_resid), kn (R007 knowledge + learned proposer), g (kfunc_gkc)
Cells: every source x every consumer. A consumer whose generator equals the driver's is the driver itself (self);
every other cell is a YOKED Core: it receives the identical O, A stream (and the driver's recorded action
propensities, stored but unused by the closed-form Core) without choosing it.
Replay control: the Dkn action sequences re-executed in a fresh noise realisation of the same world (new
experience with the same action order), consumer kn.
Driver jobs (exp e1d) run first and store their episodes; consumer jobs (exp e1) read them.
Metrics: EVALUATOR_ONLY NMSE at 16/32/48/64 on a fixed uniform evaluation set and on an alternating-pair action set
(structured action combinations), after 16 identical later episodes; first admission of the generating structures
(gen1/gen2/gen3); children / grandchildren in the lineage; prequential H-step loss on the identical later episodes;
experience counts and CPU."""
import json, os, time
import numpy as np
from kcloom.worlds import make_eval, score, rngs, Interface
from loom0.envs import collect_episode
from kcd.kcore import TKnowledgeCore
from kcd.kfv import KFVAgent
from kcd.worlds7 import ChainWorld, true_structures
from kcg.gcore import GCore
from kcg.common8 import RUNS_ROOT
from kcg.life import preq, step_episode, summarize

N_EP, T_EP, N_LATER = 64, 50, 16
ROOTS = range(960501, 960513)
DRIVERS = dict(Dkn="kn", Dleaf="leaf", Dg="g")
CONSUMERS = ("leaf", "kn", "g")


def make_core(kind, world, seed):
    if kind == "kn":
        return TKnowledgeCore(world.d_o, world.m, seed, strategy="knowledge", budget=30, max_depth=4, proposer="learned")
    return GCore(world.d_o, world.m, seed, gen={"leaf": "enum_resid", "g": "kfunc_gkc"}[kind], budget=30, max_depth=4)


def d_jobs():
    return [dict(id=f"E1D_{r}_{d}", root=r, driver=d, cost=8) for r in ROOTS for d in DRIVERS]


def jobs():
    out = []
    for r in ROOTS:
        for c in CONSUMERS:
            out.append(dict(id=f"E1_{r}_P_{c}", root=r, src="P", cons=c, cost=5))
        for d, own in DRIVERS.items():
            for c in CONSUMERS:
                if c != own:
                    out.append(dict(id=f"E1_{r}_{d}_{c}", root=r, src=d, cons=c, cost=5))
        out.append(dict(id=f"E1_{r}_replayDkn_kn", root=r, src="replayDkn", cons="kn", cost=5))
    return out


def p1_jobs():
    return [dict(id=f"P1E1_960111_{d}", root=960111, driver=d, cost=8) for d in ("Dg",)]


def setting(root):
    rw, rx, re_, cseed, rb = rngs(root)
    world = ChainWorld(rw); ev = make_eval(world, re_); ev2 = make_eval(world, np.random.default_rng([root, 21]), seq="alternating")
    later = [collect_episode(world, np.random.default_rng([root, 13, i])) for i in range(N_LATER)]
    return world, rx, ev, ev2, later, cseed


def finish(kc, ev, ev2, later, ck, pq, t0, extra):
    lat = []
    for ep in later:
        lat.append(preq(kc, ep)); kc.observe(ep); kc.evaluate_open()
    res = summarize(kc, true_structures(), ck, pq, t0, extra)
    res["later"] = lat; res["final_after_later"] = dict(score(kc.predict(ev), ev)); res["final_alt"] = dict(score(kc.predict(ev2), ev2))
    res["knowledge"]["log"] = res["knowledge"]["log"][-40:]
    if hasattr(kc, "op_stats"):
        res["op_stats"] = {"|".join(map(str, k)): v for k, v in kc.op_stats.items()}
    return res


def run_driver(job):
    world, rx, ev, ev2, later, cseed = setting(job["root"])
    kc = make_core(DRIVERS[job["driver"]], world, cseed)
    agent = KFVAgent(kc, None, "kfv_op", np.random.default_rng(cseed + 1)); iface = Interface(world, rx, T=T_EP)
    eps, pq, ck, props = [], [], {}, []; t0 = time.process_time()
    for e in range(N_EP):
        n = e + 1; O = [iface.reset()]; A = []
        agent.begin_episode(O[0]); n_dec = len(agent.prop)
        for t in range(T_EP):
            a = agent.act(O, A); O.append(iface.step(a)); A.append(int(a)); agent.observe_step(O[-2], O[-1], int(a))
        ep = dict(O=np.array(O), A=np.array(A, int)); eps.append(ep)
        props.append([p.get("p_first") for p in agent.prop[n_dec:]])
        if kc.stats is not None:
            pq.append((n, preq(kc, ep)))
        step_episode(kc, ep, n)
        if n in (16, 32, 48, 64):
            ck[n] = dict(score(kc.predict(ev), ev), alt=score(kc.predict(ev2), ev2), lift=kc.lift.sigs())
    res = finish(kc, ev, ev2, later, ck, pq, t0, dict(agent=agent.summary(), propensity_first=props))
    res["episodes"] = [dict(O=ep["O"].round(6).tolist(), A=ep["A"].tolist()) for ep in eps]
    return res


def load_driver_eps(root, d):
    p = os.path.join(RUNS_ROOT, "E1D", f"E1D_{root}_{d}.json")
    r = json.load(open(p, encoding="utf-8"))["result"]
    return [dict(O=np.array(e["O"]), A=np.array(e["A"], int)) for e in r["episodes"]], r.get("propensity_first")


def run(job):
    if "driver" in job:
        return run_driver(job)
    world, rx, ev, ev2, later, cseed = setting(job["root"])
    src = job["src"]
    if src == "P":
        iface = Interface(world, rx, T=T_EP); eps = []
        for e in range(N_EP):
            O = [iface.reset()]; A = [int(a) for a in rx.integers(world.m, size=T_EP)]
            for a in A:
                O.append(iface.step(a))
            eps.append(dict(O=np.array(O), A=np.array(A, int)))
    elif src == "replayDkn":
        deps, _ = load_driver_eps(job["root"], "Dkn"); iface = Interface(world, np.random.default_rng([job["root"], 99]), T=T_EP); eps = []
        for d in deps:
            O = [iface.reset()]
            for a in d["A"]:
                O.append(iface.step(int(a)))
            eps.append(dict(O=np.array(O), A=d["A"].copy()))
    else:
        eps, _ = load_driver_eps(job["root"], src)
    kc = make_core(job["cons"], world, cseed); pq, ck = [], {}; t0 = time.process_time()
    for i, ep in enumerate(eps):
        n = i + 1
        if kc.stats is not None:
            pq.append((n, preq(kc, ep)))
        step_episode(kc, ep, n)
        if n in (16, 32, 48, 64):
            ck[n] = dict(score(kc.predict(ev), ev), alt=score(kc.predict(ev2), ev2), lift=kc.lift.sigs())
    return finish(kc, ev, ev2, later, ck, pq, t0, dict(action_counts=np.bincount(np.concatenate([e["A"] for e in eps]), minlength=world.m).tolist()))
