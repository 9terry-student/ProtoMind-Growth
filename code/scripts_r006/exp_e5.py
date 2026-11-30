"""R6-E5 — knowledge composition and hypothesis-driven law tests.

E5a (roots 954901-954908): new compositions of admitted knowledge. Worlds cubic (needs a product of x^2 with a
function of y), memsq (needs a memory of x^2), poly (control: depth 1 suffices). 40 uniform episodes, grammar rounds
4/8/12/16/24/32. Cores: base (R005 KnowledgeCore families) vs compose (hcd.compose: composites of LIVE coordinates
proposed every round). Metrics: prequential log MSE, NMSE@10/@20/@40 (u), LIVE composites and their depth.
E5b (roots 954911-954918): competing per-action law explanations and the experiments that separate them.
Worlds conserve (all actions conserve), condconserve (actions 0,1), nonconserve (none). 8 episodes, poly2
dictionary. Policies: uniform, r005_active (LawCore.next_action), hcd_law: per-action hypotheses 'q is conserved
under a' from the Core's current slowest-direction law candidate; the Core runs a 3-step plan of the action whose
status has the highest binary entropy (consecutive transitions also feed the lag test). Metrics as R005 E4."""
import time
import numpy as np
from hcd.worlds import WORLDS, make_eval, score, rngs
from loom0.envs import collect_episode
from kcloom.knowledge import KnowledgeCore
from kcloom.laws import LawCore
from kcloom.worlds import conserving_actions
from hcd.experts import KCoreExpert, rollout, windows
from hcd.pool import mse_std
from hcd import compose

ROUNDS_A = (4, 8, 12, 16, 24, 32)


def jobs():
    J = [dict(id=f"E5a_{w}_{r}", part="a", world=w, root=r, cost=3) for w in ("cubic", "memsq", "poly") for r in range(954901, 954909)]
    J += [dict(id=f"E5b_{w}_{r}_{p}", part="b", world=w, root=r, policy=p, cost=1)
          for w in ("conserve", "condconserve", "nonconserve") for r in range(954911, 954919) for p in ("uniform", "r005_active", "hcd_law")]
    return J


def p1_jobs():
    return [dict(id=f"P1E5a_{w}_954151", part="a", world=w, root=954151, cost=3) for w in ("cubic", "memsq")] + \
           [dict(id=f"P1E5b_condconserve_954152_{p}", part="b", world="condconserve", root=954152, policy=p, cost=1) for p in ("uniform", "hcd_law")]


def run_a(job):
    CK = compose.make_core_class()
    rw, rx, re_, cseed, rb = rngs(job["root"])
    world = WORLDS[job["world"]](rw); eps = [collect_episode(world, rx) for _ in range(40)]
    ev = make_eval(world, re_)
    cores = dict(base=KnowledgeCore(world.d_o, world.m, cseed), compose=CK(world.d_o, world.m, cseed))
    pq = {k: [] for k in cores}; ck = {}
    for i, ep in enumerate(eps):
        n = i + 1
        for k, kc in cores.items():
            if kc.stats is not None:
                e = KCoreExpert(k, kc); its = windows(ep)
                pq[k].append((n, float(np.log(np.mean([mse_std(rollout(e, it["ctxO"], it["ctxA"], it["futA"]), it["futO"], kc.sd) for it in its]) + 1e-12))))
            kc.observe(ep)
            if n in ROUNDS_A:
                kc.grammar_round()
            if n > 4:
                kc.evaluate_open()
        if n in (10, 20, 40):
            ck[n] = {k: dict(score(kc.predict(ev), ev), lift=kc.lift.sigs()) for k, kc in cores.items()}
    comp = cores["compose"]
    items = [dict(sig=it.sig, state=it.state, born=it.born, live_since=it.live_since, depth=it.meta.get("depth"), reason=it.reason)
             for it in comp.ledger.items if it.payload is not None and it.payload.kind in compose.COMP_KINDS]
    return dict(prequential=pq, checkpoints=ck, composites=items, final_lift={k: kc.lift.sigs() for k, kc in cores.items()},
                knowledge={k: kc.to_json() for k, kc in cores.items()})


def law_episode(world, rng, chooser, T=50):
    s = world.init_state(rng); O = [world.obs(s, rng)]; A = []; queue = []
    for t in range(T):
        if not queue:
            queue = list(chooser(A))
        a = int(queue.pop(0)); s = world.f(s, a, rng); O.append(world.obs(s, rng)); A.append(a)
    return dict(O=np.array(O), A=np.array(A, int), prop=np.full(T, np.nan))


def hcd_law_plan(lc, m, rng, eps_mix=0.1):
    """Per-action conservation hypotheses from the Core's current law candidate -> plan of the most uncertain one."""
    h = lc.history[-1] if lc.history else None
    if h is None or not h["per_action"] or rng.random() < eps_mix:
        return [int(rng.integers(m))]
    ent = np.zeros(m)
    for a, v in h["per_action"].items():
        a = int(a)
        if v["r"] is None:
            ent[a] = np.log(2); continue
        se = (v["r_sd"] or v["r"]) / np.sqrt(max(v["n_eps"], 1))
        z = np.log((lc.tau + 1e-12) / (v["r"] + 1e-12)) / (se / (v["r"] + 1e-12) + 0.05)
        p = 1 / (1 + np.exp(-z)); ent[a] = -(p * np.log(p + 1e-12) + (1 - p) * np.log(1 - p + 1e-12))
    a = int(np.argmax(ent + 1e-6 * rng.random(m)))
    return [a, a, a]


def run_b(job):
    rw, rx, re_, cseed, rb = rngs(job["root"])
    world = WORLDS[job["world"]](rw); truth = conserving_actions(world)
    pr = np.random.default_rng(cseed + 5); lc = LawCore(world.d_o, world.m, cseed, tanh_feats=0, knots=0)
    eps = []
    for e in range(8):
        pol = job["policy"]
        if pol == "uniform" or e < 2:
            ch = lambda A: [int(pr.integers(world.m))]
        elif pol == "r005_active":
            ch = lambda A: [lc.next_action(A, pr)]
        else:
            ch = lambda A: hcd_law_plan(lc, world.m, pr)
        eps.append(law_episode(world, rx, ch))
        if e >= 1:
            lc.analyse(eps, now=e + 1)
    h = lc.history[-1]; S = h["law"]["S"] if h["law"] else []
    common_truth = truth if len(truth) >= 2 else []
    correct = (sorted(S) == sorted(common_truth)) if common_truth else (len(S) <= 1)
    false_common = (len(S) >= 2 and sorted(S) != sorted(common_truth) and not set(S) <= set(common_truth))
    traj = [dict(t=x["t"], S=(x["law"]["S"] if x["law"] else []), open=x["open_hypothesis"]) for x in lc.history]
    return dict(truth=truth, S=S, correct=bool(correct), false_common=bool(false_common), trajectory=traj,
                action_counts=np.bincount(np.concatenate([e["A"] for e in eps]), minlength=world.m), per_action=h["per_action"],
                n_valid=h["n_valid"], n_approx=h["n_approx"])


def run(job):
    t0 = time.time()
    out = run_a(job) if job["part"] == "a" else run_b(job)
    out["wall"] = time.time() - t0
    return out
