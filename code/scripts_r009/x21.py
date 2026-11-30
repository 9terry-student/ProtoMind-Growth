"""R9-X2-1: knowledge across lives — learned operation units vs items vs human-widened grammars, under
identification-gap conditions (few episodes) on the REAL R008 CompWorld8 (read-only import).
Life 1: CPS-0 base on comp8 (root 972231+i, 64 passive episodes) -> admitted structures -> items + units (compression).
Life 2: a NEW world (new roles, poles, gains): comp8h roots 972201+i, comp8 roots 972211+i; episodes 4/8/16/64.
Arms: base | units (life-1 units) | shuf (random same-size units, seed 972251+i) | items (life-1 concrete items)
      | g3 (human-widened 3-operation grammar) | tailored (V10 diagnostic grammar).
Usage: python scripts_r009/x21.py [--workers 10] [--only substr]"""
import os, sys, json, time, ast, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); sys.path.insert(0, CODE)
import numpy as np
from cps.core0 import CPS0, Config, Evaluator, to_tree, subexprs, key, has_act, candidates
from cps.units import discover, all_templates, number, generalise, tkey

RUNS = os.path.join(os.path.dirname(CODE), "runs_r009", "X21")
NTEST = 32
Y = [4, 5, 6, 7]
BASE = dict(grammar="generic", objective="per_target", action_split=False, admission="insample", order="core",
            budget=None, poles=(0.5, 0.75, 0.9, 0.97), refine=True, swap=True, vocab=True)


def episodes(W, rng, n):
    from loom0.envs import collect_episode
    eps = [collect_episode(W, rng) for _ in range(n)]
    return np.stack([e["O"] for e in eps]), np.stack([e["A"] for e in eps])


def life1(i):
    p = os.path.join(RUNS, f"life1_{972231 + i}.json")
    if os.path.exists(p):
        return json.load(open(p, encoding="utf-8"))
    from kcg.worlds8 import CompWorld8
    t0 = time.process_time()
    rng = np.random.default_rng(972231 + i); W = CompWorld8(rng)
    O, A = episodes(W, rng, 64)
    core = CPS0(W.d_o, W.m, Config(**{**BASE, "seed": 972231 + i})).form(Evaluator(O, A, W.m), born=64)
    feats = [f for fs in core.S.values() for f in fs]
    items = [s for f in feats if not has_act(f) for s in subexprs(f)]
    t1 = time.process_time()
    units = discover(feats, top=2)
    rec = dict(root=972231 + i, structures=[repr(f) for f in feats], items=[repr(s) for s in dict((key(s), s) for s in items).values()],
               units=[[repr(t), P, info] for t, P, info in units], cpu_s=t1 - t0, compress_cpu_s=time.process_time() - t1)
    tmp = p + ".tmp"; json.dump(rec, open(tmp, "w", encoding="utf-8"), indent=1); os.replace(tmp, p)
    return rec


def shuf_units(units, seed):
    rng = np.random.default_rng(seed)
    have = {tkey(ast.literal_eval(u[0])) for u in units}
    pool = all_templates(3); out = []
    for u in units:
        sz = u[2]["size"]
        cands = [t for t in pool if _size(t) == sz]
        cands = [t for t in cands if tkey(number(t)[0]) not in have]
        t = cands[int(rng.integers(len(cands)))]
        tt, npol = number(t); out.append((tt, [0.9] * npol))
    return out


def _size(t):
    if t[0] == "arg": return 0
    if t[0] == "prod": return 1 + _size(t[1]) + _size(t[2])
    return 1 + _size(t[1])


def run(job):
    from kcg.worlds8 import CompWorld8
    from kcd.worlds7 import structure_match
    L1 = life1(job["i"])
    t0 = time.process_time()
    rng = np.random.default_rng(job["root"]); W = CompWorld8(rng, hidden=job["world"] == "comp8h")
    O, A = episodes(W, rng, job["ne"]); Ot, At = episodes(W, rng, NTEST)
    ev, evt = Evaluator(O, A, W.m), Evaluator(Ot, At, W.m)
    kw = dict(BASE, seed=job["root"])
    units = [(ast.literal_eval(u[0]), u[1]) for u in L1["units"]]
    if job["arm"] == "units": kw["units"] = units
    if job["arm"] == "shuf": kw["units"] = shuf_units(L1["units"], 972251 + job["i"])
    if job["arm"] == "items": kw["init_items"] = [ast.literal_eval(s) for s in L1["items"]]
    if job["arm"] == "g3": kw["grammar"] = "generic3"
    if job["arm"] == "tailored": kw["grammar"] = "tailored"
    cfg = Config(**kw)
    n_cand0 = len(candidates(cfg.init_items, W.d_o, W.m, cfg.grammar, cfg.poles, units=cfg.units))
    core = CPS0(W.d_o, W.m, cfg).form(ev, born=job["ne"])
    feats = [f for fs in core.S.values() for f in fs]
    pool = {key(s): s for f in feats for s in subexprs(f) if not has_act(s)}
    targets = W.true_structures()
    formed = {n: any(structure_match(to_tree(s), t) for s in pool.values()) for n, t in targets.items()}
    ukeys = {tkey(u[0]) for u in (cfg.units or [])}
    unit_used = any(tkey(generalise(s)[0]) in ukeys for s in pool.values() if not has_act(s)) if ukeys else False
    nm = core.predict_nmse(ev, evt, Y)
    return dict(id=job["id"], i=job["i"], root=job["root"], world=job["world"], ne=job["ne"], arm=job["arm"], formed=formed,
                nmse_y={str(j): nm[j] for j in Y}, nmse_y_geo=float(np.exp(np.mean(np.log([nm[j] for j in Y])))),
                n_candidates_initial=n_cand0, n_cand_evals=int(core.n_cand_evals), unit_used=bool(unit_used),
                units=[repr(u[0]) for u in (cfg.units or [])], structures={str(j): [repr(f) for f in fs] for j, fs in core.S.items()},
                cpu_s=time.process_time() - t0, life1_cpu_s=L1["cpu_s"] + L1["compress_cpu_s"])


def jobs():
    out = []
    for world, base in (("comp8h", 972201), ("comp8", 972211)):
        for ne in (4, 8, 16, 64):
            for arm in ("base", "units", "shuf", "items", "g3", "tailored"):
                for i in range(10):
                    out.append(dict(id=f"{world}_{ne}_{arm}_{base + i}", i=i, root=base + i, world=world, ne=ne, arm=arm))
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
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=10); ap.add_argument("--only", default="")
    a = ap.parse_args(); os.makedirs(RUNS, exist_ok=True)
    for i in range(10):
        life1(i)
    print("life1 done", flush=True)
    js = [j for j in jobs() if a.only in j["id"]]
    from multiprocessing import Pool
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(_work, js): print(*r, flush=True)
