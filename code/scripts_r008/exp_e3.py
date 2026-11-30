"""R8-E3 - Generative Knowledge Credit: measured generative contribution vs predictive credit vs the Core's GKC.
Roots 960701-960708 x worlds comp8 / comp8h (16 jobs, one per root and world). Passive 64-episode life, generator
kfunc_gkc, max depth 5 (as R8-E2).
Intervention (EVALUATOR-side design, Core-side mechanics): the life runs to t0 = 24; the Core is copied; for every
admitted tree k at t0 (at most 6) a continuation to episode 64 runs on the IDENTICAL later episodes with k's
GENERATIVE path removed (k cannot be a parent of new hypotheses; k still predicts and is still judged by the ledger);
one continuation with no removal (base) and one with every t0 tree removed (all).
  C_gen_true(k) = log NMSE64(remove k) - log NMSE64(base)       (EVALUATOR_ONLY; > 0: k was generatively useful)
  C_gen_preq(k) = mean prequential log loss over episodes 41-64 (remove k) - (base)     (Core-side quantity)
  C_pred(k, t0) = ledger credit of k at t0;   GKC(k, t0) and GKC(k, 64 | base) = the Core's own estimates
Questions: does GKC (at t0, and in hindsight at 64) rank items by C_gen_true better than C_pred? Are there items with
small C_pred and large C_gen (intermediates) or the reverse (the side branch)?"""
import copy, time
import numpy as np
from loom0.envs import collect_episode
from kcloom.worlds import make_eval, score, rngs
from kcd import trees as T
from kcd.worlds7 import structure_match
from kcg.worlds8 import WORLDS8
from kcg.gcore import GCore
from kcg.life import preq, step_episode, formation

ROOTS = range(960701, 960709)
T0, N_EP, K_MAX = 24, 64, 6


def jobs():
    return [dict(id=f"E3_{w}_{r}", world=w, root=r, cost=10) for w in ("comp8", "comp8h") for r in ROOTS]


def cont(kc, eps, ev, start, targets):
    pq = []
    for i in range(start, len(eps)):
        n = i + 1
        pq.append((n, preq(kc, eps[i])))
        step_episode(kc, eps[i], n)
    sc = dict(score(kc.predict(ev), ev))
    return dict(nmse64=sc, preq_late=float(np.mean([v for n, v in pq if n > 40])), formed=formation(kc, targets),
                n_admitted=sum(1 for x in kc.lineage() if x["live_since"] is not None), lift=kc.lift.sigs(), gkc64=kc.gkc_snapshot())


def run(job):
    rw, rx, re_, cseed, rb = rngs(job["root"])
    w = WORLDS8[job["world"]](rw); eps = [collect_episode(w, rx) for _ in range(N_EP)]; ev = make_eval(w, re_)
    targets = w.true_structures(); t_start = time.process_time()
    kc = GCore(w.d_o, w.m, cseed, gen="kfunc_gkc", max_depth=5)
    for i in range(T0):
        step_episode(kc, eps[i], i + 1)
    tab, r0 = kc.gkc_table()
    K0 = [c for c in kc.lift.coords if c.kind == "tree"]
    K0 = sorted(K0, key=lambda c: -tab.get(c.sig, {}).get("C_pred", 0.0))[:K_MAX]
    roles = {c.sig: [n for n, tg in targets.items() if structure_match(T.expr_of(c), tg)] for c in K0}
    snap = copy.deepcopy(kc)
    runs = {}
    for name, mask in [("base", set())] + [(c.sig, {c.sig}) for c in K0] + [("all", {c.sig for c in K0})]:
        k2 = copy.deepcopy(snap); k2.mask = set(mask); t0 = time.process_time()
        runs[name] = cont(k2, eps, ev, T0, targets); runs[name]["cpu"] = time.process_time() - t0
    b = runs["base"]; items = []
    for c in K0:
        r = runs[c.sig]
        items.append(dict(sig=c.sig, depth=T.depth(T.expr_of(c)), role_EVALUATOR_ONLY=roles[c.sig],
                          C_pred_t0=tab.get(c.sig, {}).get("C_pred"), GKC_t0=tab.get(c.sig, {}).get("GKC"), rate_t0=tab.get(c.sig, {}).get("rate"),
                          GKC_64_base=b["gkc64"]["table"].get(c.sig, {}).get("GKC"), Cg_64_base=b["gkc64"]["table"].get(c.sig, {}).get("Cg"),
                          C_pred_64_base=b["gkc64"]["table"].get(c.sig, {}).get("C_pred"),
                          C_gen_true=float(np.log(r["nmse64"]["mean"] + 1e-12) - np.log(b["nmse64"]["mean"] + 1e-12)),
                          C_gen_preq=float(r["preq_late"] - b["preq_late"]),
                          formed_removed={k: v["formed"] for k, v in r["formed"].items()}))
    for r in runs.values():
        r.pop("gkc64", None)
    return dict(t0=T0, items=items, runs=runs, gkc_t0=kc.gkc_snapshot(), formed_base=b["formed"], cpu=time.process_time() - t_start)
