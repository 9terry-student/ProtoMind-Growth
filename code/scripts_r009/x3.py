"""R9-X3: active inquiry driven by the Core's OWN hypotheses (no evaluator queries) x structure formation (H9-5).
World: R008 CompWorld8 (read-only import), comp8 roots 972601-972610, comp8h roots 972611-972620.
Policies (episodes collected one by one, T = 50):
  passive  uniform actions (R008 data path)
  inquiry  after episode 2, every 2 episodes the Core re-forms its structures (CPS-0 base) and builds its question set
           Q = admitted structures + top-3 runner-up candidates per channel (its competing hypotheses). Every 5 steps it picks
           the action whose predicted next feature vector has the largest leverage phi^T (Phi^T Phi + I)^-1 phi summed over
           channels (expected predictive-variance reduction on its own hypotheses); next drivers are predicted by its own
           driver model (channel structures with action terms). epsilon = 0.1 uniform; propensities logged.
Evaluation (EVALUATOR_ONLY): formation via structure_match and one-step NMSE on 32 passive test episodes, at 8/12/16 episodes."""
import os, sys, json, time, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); sys.path.insert(0, CODE)
import numpy as np
from cps.core0 import CPS0, Config, Evaluator, Target, to_tree, subexprs, key, has_act, candidates

RUNS = os.path.join(os.path.dirname(CODE), "runs_r009", "X3")
BASE = dict(grammar="generic", objective="per_target", action_split=False, admission="insample", order="core",
            budget=None, poles=(0.5, 0.75, 0.9, 0.97), refine=True, swap=True, vocab=True)
CHECK = (8, 12, 16)


def questions(core, ev, k=3):
    """admitted structures + top-k runner-up candidates per channel (the Core's competing hypotheses)."""
    Q = {}
    C = core._cands(); rows = np.arange(ev.E * ev.T)
    for j in range(core.d):
        feats = core.S.get(j, [])
        t = Target(ev.O[:, 1:ev.T + 1, j].reshape(-1), [np.ones(len(rows)), ev.col(("ch", j))] + [ev.col(f) for f in feats])
        have = {key(f) for f in feats}
        cand = [c for c in C if key(c) not in have]
        g = np.concatenate([t.gains(np.stack([ev.col(c) for c in cand[i:i + 1500]], 1)) for i in range(0, len(cand), 1500)])
        top = [cand[i] for i in np.argsort(-g)[:k]]
        Q[j] = feats + top
    return Q


def episode(W, rng, policy, ctx=None):
    s = W.init_state(rng); O = [W.obs(s, rng)]; A, P = [], []
    a_plan = None
    for t in range(W.T):
        if policy == "passive" or ctx is None or rng.random() < 0.1:
            a = int(rng.integers(W.m)); p = 1.0 / W.m if policy == "passive" or ctx is None else None
        else:
            if t % 5 == 0 or a_plan is None:                    # re-plan every 5 steps (action block)
                a_plan = choose(ctx, np.array(O), np.array(A, int))
            a = a_plan; p = None
        A.append(a); P.append(p)
        s = W.f(s, a, rng); O.append(W.obs(s, rng))
    return np.array(O), np.array(A, int), P


def choose(ctx, Opref, Apref):
    core, Q, inv, drv = ctx["core"], ctx["Q"], ctx["inv"], ctx["drv"]
    o = Opref[-1]; scores = []
    for a in range(core.m):
        x_next = o.copy()
        for i in range(4):                                       # Core's driver model (linear in x, action one-hot)
            w = drv[i]; z = np.r_[1.0, o[:4], np.eye(core.m)[a], o[:4] * 0]
            x_next[i] = z[:len(w)] @ w
        Onew = np.vstack([Opref, x_next[None]]); Anew = np.r_[Apref, a, 0][None]
        ev1 = Evaluator(Onew[None], Anew[:, :len(Onew)], core.m)
        sc = 0.0
        for j, feats in Q.items():
            if not feats:
                continue
            phi = np.array([1.0] + [ev1(f)[0, len(Opref)] if f[0] != "ch" else Onew[len(Opref), f[1]] for f in feats])
            sc += float(phi @ inv[j] @ phi)
        scores.append(sc)
    return int(np.argmax(scores))


def build_ctx(core, ev):
    Q = questions(core, ev)
    inv = {}
    for j, feats in Q.items():
        Phi = np.stack([np.ones(ev.E * ev.T)] + [ev.col(f) for f in feats], 1)
        inv[j] = np.linalg.inv(Phi.T @ Phi + np.eye(Phi.shape[1]))
    drv = []
    X = ev.O[:, :ev.T, :4].reshape(-1, 4); Aoh = np.eye(core.m)[ev.A.reshape(-1)]
    Z = np.c_[np.ones(len(X)), X, Aoh]
    for i in range(4):
        y = ev.O[:, 1:ev.T + 1, i].reshape(-1)
        drv.append(np.linalg.solve(Z.T @ Z + 1e-3 * np.eye(Z.shape[1]), Z.T @ y))
    return dict(core=core, Q=Q, inv=inv, drv=drv)


def evaluate(W, O, A, Ot, At, structure_match):
    ev, evt = Evaluator(O, A, W.m), Evaluator(Ot, At, W.m)
    core = CPS0(W.d_o, W.m, Config(**BASE)).form(ev, born=len(O))
    pool = {key(s): s for fs in core.S.values() for f in fs for s in subexprs(f) if not has_act(s)}
    formed = {n: any(structure_match(to_tree(s), t) for s in pool.values()) for n, t in W.true_structures().items()}
    nm = core.predict_nmse(ev, evt, [4, 5, 6, 7])
    return dict(formed=formed, nmse_y_geo=float(np.exp(np.mean(np.log(list(nm.values()))))), nmse_y={str(k): v for k, v in nm.items()},
                structures={str(j): [repr(f) for f in fs] for j, fs in core.S.items()})


def run(job):
    from kcg.worlds8 import CompWorld8
    from kcd.worlds7 import structure_match
    from loom0.envs import collect_episode
    t0 = time.process_time()
    rng = np.random.default_rng(job["root"]); W = CompWorld8(rng, hidden=job["world"] == "comp8h")
    test = [collect_episode(W, np.random.default_rng([job["root"], 99, k])) for k in range(32)]
    Ot, At = np.stack([e["O"] for e in test]), np.stack([e["A"] for e in test])
    prng = np.random.default_rng([job["root"], 7])
    Os, As, Ps, out, ctx = [], [], [], {}, None
    for e in range(max(CHECK)):
        O, A, P = episode(W, prng, job["policy"], ctx)
        Os.append(O); As.append(A); Ps.append(P)
        if job["policy"] == "inquiry" and e + 1 >= 2 and (e + 1) % 2 == 0:
            ev = Evaluator(np.stack(Os), np.stack(As), W.m)
            core = CPS0(W.d_o, W.m, Config(**BASE)).form(ev, born=e + 1)        # Core-side only (no evaluator info)
            ctx = build_ctx(core, ev)
        if e + 1 in CHECK:
            out[str(e + 1)] = evaluate(W, np.stack(Os), np.stack(As), Ot, At, structure_match)
    acts = np.concatenate(As)
    return dict(id=job["id"], root=job["root"], world=job["world"], policy=job["policy"], checks=out,
                action_hist=np.bincount(acts, minlength=W.m).tolist(), cpu_s=time.process_time() - t0)


def jobs():
    return [dict(id=f"{w}_{p}_{b + i}", root=b + i, world=w, policy=p)
            for w, b in (("comp8", 972601), ("comp8h", 972611)) for p in ("passive", "inquiry") for i in range(10)]


def _work(job):
    p = os.path.join(RUNS, job["id"] + ".json")
    if os.path.exists(p):
        return job["id"], "skip"
    try:
        r = run(job); tmp = p + ".tmp"; json.dump(r, open(tmp, "w", encoding="utf-8"), indent=1); os.replace(tmp, p)
        return job["id"], f"ok {r['cpu_s']:.0f}s"
    except Exception as ex:
        import traceback
        json.dump(dict(job=job, error=traceback.format_exc()), open(p.replace(".json", ".FAILED.json"), "w"), indent=1)
        return job["id"], "FAILED " + repr(ex)[:200]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--only", default="")
    a = ap.parse_args(); os.makedirs(RUNS, exist_ok=True)
    js = [j for j in jobs() if a.only in j["id"]]
    if a.workers <= 1:
        for j in js: print(*_work(j), flush=True)
    else:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            for r in pool.imap_unordered(_work, js): print(*r, flush=True)
