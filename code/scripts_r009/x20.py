"""R9-X2-0: CPS-0 formation on the REAL R008 CompWorld8 (read-only import) and factor-by-factor cause diagnosis.
Runner (not Core): imports R008 world + structure_match (EVALUATOR_ONLY), feeds public observations/actions to CPS0.
Usage: python scripts_r009/x20.py [--workers 8] [--only substr]
Seeds: comp8 972101-972110, comp8h 972111-972120 (registry_r009/SEED_ALLOCATION_R009.json)."""
import os, sys, json, time, hashlib, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); sys.path.insert(0, CODE)
import numpy as np
from cps.core0 import CPS0, Config, Evaluator, to_tree, subexprs, key, fit_predict, has_act

RUNS = os.path.join(os.path.dirname(CODE), "runs_r009", "X20")
NE, NTEST = 64, 32
Y = [4, 5, 6, 7]
BASE = dict(grammar="generic", objective="per_target", action_split=False, admission="insample", order="core",
            budget=None, poles=(0.5, 0.75, 0.9, 0.97), refine=True, swap=True, vocab=True)
CONFIGS = {
    "base": {},                                                        # autonomous CPS-0 main path
    "nok": dict(vocab=False),                                          # no vocabulary recursion
    "v10diag": dict(grammar="tailored", order="evaluator", eval_targets=[4, 6, 5, 7]),   # diagnostic only
    "f1_tailored": dict(grammar="tailored"),
    "f2_joint": dict(objective="joint"),
    "f3_split": dict(action_split=True),
    "f4_live": dict(admission="live"),
    "f5_evalorder": dict(order="evaluator", eval_targets=[4, 6, 5, 7]),
    "f6_budget": dict(budget=(240, 30)),
    "f7_menu": dict(poles=(0.78, 0.91, 0.97), refine=False),
    "f8_noswap": dict(swap=False),
    "r008like": dict(objective="joint", action_split=True, admission="live", budget=(240, 30),
                     poles=(0.78, 0.91, 0.97), refine=False, swap=False),
}


def code_hash():
    h = hashlib.sha256()
    for f in ("cps/core0.py", "scripts_r009/x20.py"):
        h.update(open(os.path.join(CODE, f), "rb").read())
    return h.hexdigest()[:16]


def episodes(W, rng, n):
    from loom0.envs import collect_episode
    eps = [collect_episode(W, rng) for _ in range(n)]
    return np.stack([e["O"] for e in eps]), np.stack([e["A"] for e in eps])


def live_filter(core, ev, cfg, n_ep):
    """R008-like LIVE rule: a structure is LIVE if, after its birth episode, its prequential one-step gain on >= 3 later
    episodes has mean relative MSE improvement > 1% (refit every 4 episodes on data seen so far)."""
    T = ev.T; live = {}
    for j, feats in core.S.items():
        tgts = list(range(core.d)) if j == "joint" else [j]
        for f in feats:
            b = core.birth.get(key(f)) or 0
            rel = []
            for e in range(b + 1, n_ep):
                fit_to = (e // 4) * 4
                if fit_to <= b:
                    continue
                tr = np.arange(fit_to * T); te = np.arange(e * T, (e + 1) * T)
                d_with, d_wo = 0.0, 0.0
                for jj in tgts:
                    y = ev.O[:, 1:T + 1, jj].reshape(-1)
                    base = [np.ones(ev.E * T), ev.col(("ch", jj))]
                    if cfg.objective == "joint":
                        base = [np.ones(ev.E * T)] + [ev.col(("ch", i)) for i in range(core.d)]
                    full = base + [ev.col(x) for x in feats]
                    wo = base + [ev.col(x) for x in feats if key(x) != key(f)]
                    g = ev.A.reshape(-1) if cfg.action_split else None
                    for cols, acc in ((full, "w"), (wo, "o")):
                        p = fit_predict([c[tr] for c in cols], y[tr], [c[te] for c in cols],
                                        None if g is None else g[tr], None if g is None else g[te])
                        m = float(((p - y[te]) ** 2).mean())
                        if acc == "w": d_with += m
                        else: d_wo += m
                rel.append((d_wo - d_with) / max(d_wo, 1e-12))
            live[key(f)] = bool(len(rel) >= 3 and np.mean(rel) > 0.01)
    for j in list(core.S):
        core.S[j] = [f for f in core.S[j] if live.get(key(f), False)]
    return live


def run(job):
    t0 = time.process_time()
    from kcg.worlds8 import CompWorld8
    from kcd.worlds7 import structure_match
    rng = np.random.default_rng(job["root"])
    W = CompWorld8(rng, hidden=job["world"] == "comp8h")
    O, A = episodes(W, rng, NE); Ot, At = episodes(W, rng, NTEST)
    ev, evt = Evaluator(O, A, W.m), Evaluator(Ot, At, W.m)
    cfg = Config(**{**BASE, **CONFIGS[job["config"]], "seed": job["root"]})
    core = CPS0(W.d_o, W.m, cfg)
    if cfg.admission == "live":
        for e in range(4, 61, 4):
            core.form(ev, rows=np.arange(e * ev.T), born=e)
        live = live_filter(core, ev, cfg, NE)
    else:
        core.form(ev, born=NE); live = None
    feats = [f for fs in core.S.values() for f in fs]
    pool = {key(s): s for f in feats for s in subexprs(f) if not has_act(s)}   # action-free admitted structures + sub-structures
    targets = W.true_structures()                                  # EVALUATOR_ONLY
    formed = {name: any(structure_match(to_tree(s), tgt) for s in pool.values()) for name, tgt in targets.items()}
    nm = core.predict_nmse(ev, evt, list(range(W.d_o)))
    return dict(id=job["id"], root=job["root"], world=job["world"], config=job["config"], formed=formed,
                nmse_y={str(j): nm[j] for j in Y}, nmse_x={str(j): nm[j] for j in range(4)},
                nmse_y_geo=float(np.exp(np.mean(np.log([nm[j] for j in Y])))),
                structures={str(j): [repr(f) for f in fs] for j, fs in core.S.items()},
                n_items=len(core.items), n_cand_evals=int(core.n_cand_evals), live=None if live is None else len(live),
                log=core.log[-60:], cpu_s=time.process_time() - t0, code_sha=code_hash(),
                provenance=dict(world="R008 kcg.worlds8.CompWorld8 (read-only import, EVALUATOR)", data="loom0.envs.collect_episode uniform",
                                formed="EVALUATOR_ONLY via kcd.worlds7.structure_match"))


def jobs():
    out = []
    for world, base in (("comp8", 972101), ("comp8h", 972111)):
        for cname in CONFIGS:
            for i in range(10):
                out.append(dict(id=f"{world}_{cname}_{base + i}", root=base + i, world=world, config=cname))
    return out


def _work(job):
    p = os.path.join(RUNS, job["id"] + ".json")
    if os.path.exists(p):
        return job["id"], "skip"
    try:
        r = run(job); tmp = p + ".tmp"
        json.dump(r, open(tmp, "w", encoding="utf-8"), indent=1); os.replace(tmp, p)
        return job["id"], f"ok {r['cpu_s']:.0f}s"
    except Exception as ex:
        import traceback
        json.dump(dict(job=job, error=traceback.format_exc()), open(p.replace(".json", ".FAILED.json"), "w"), indent=1)
        return job["id"], "FAILED " + repr(ex)[:200]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    os.makedirs(RUNS, exist_ok=True)
    js = [j for j in jobs() if a.only in j["id"]]
    if a.limit: js = js[:a.limit]
    from multiprocessing import Pool
    if a.workers <= 1:
        for j in js: print(*_work(j), flush=True)
    else:
        with Pool(a.workers) as pool:
            for r in pool.imap_unordered(_work, js): print(*r, flush=True)
