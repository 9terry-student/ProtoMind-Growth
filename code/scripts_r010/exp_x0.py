"""R10-X0: separate the R008/R009 'joint objective' failure into (i) target/base definition, (ii) shared feature
capacity, (iii) pooled scoring (one shared feature set whose gain is summed over all targets).
Arms (CPS-0 core, read-only import; only target/base definitions are overridden in a runner-side subclass):
  pt    per-target objective, 3 features per channel (R009 base; 24 total)
  jd3   joint: difference targets, base [1, all x], 3 shared features            (R009 f2)
  jd24  joint: difference targets, base [1, all x], 24 shared features           (capacity matched)
  jl3   joint scoring, LEVEL targets, own base [1, x_j], 3 shared features       (definition matched)
  jl24  joint scoring, LEVEL targets, own base [1, x_j], 24 shared features      (definition + capacity matched)
Contrasts: jd3->jd24 capacity | jd24->jl24 definition | jl24->pt pooled scoring.
Worlds: R008 CompWorld8 comp8 roots 975101-975108, comp8h roots 975111-975116; 64 train / 32 test episodes."""
import os, sys, time
import numpy as np
from cps.core0 import CPS0, Config, Evaluator, to_tree, subexprs, key, fit_predict, has_act
from common10 import episodes, code_hash, geo
import budget10 as B

NE, NTEST, Y = 64, 32, [4, 5, 6, 7]
BASE = dict(grammar="generic", objective="per_target", action_split=False, admission="insample", order="core",
            budget=None, poles=(0.5, 0.75, 0.9, 0.97), refine=True, swap=True, vocab=True)
ARMS = {"pt": dict(), "jd3": dict(objective="joint", max_feat=3), "jd24": dict(objective="joint", max_feat=24),
        "jl3": dict(objective="joint", max_feat=3, level=True), "jl24": dict(objective="joint", max_feat=24, level=True)}


class JointLevel(CPS0):
    """pooled scoring over all targets with LEVEL targets and per-target base [1, x_j] (runner-side variant)."""
    def _targets(self, ev, rows=None):
        E, T = ev.A.shape
        ys = {j: ev.O[:, 1:T + 1, j].reshape(-1) for j in range(self.d)}
        return ys if rows is None else {j: y[rows] for j, y in ys.items()}

    def _base(self, ev, j, rows):
        return [c[rows] for c in (np.ones(ev.E * ev.T), ev.col(("ch", j)))]

    def predict_nmse(self, ev_tr, ev_te, targets):
        out, feats = {}, self.S.get("joint", [])
        for j in targets:
            cols = lambda ev: [np.ones(ev.E * ev.T), ev.col(("ch", j))] + [ev.col(e) for e in feats]
            ytr = ev_tr.O[:, 1:ev_tr.T + 1, j].reshape(-1); yte = ev_te.O[:, 1:ev_te.T + 1, j].reshape(-1)
            p = fit_predict(cols(ev_tr), ytr, cols(ev_te))
            out[j] = float(((p - yte) ** 2).mean() / yte.var())
        return out


def run(job):
    from kcg.worlds8 import CompWorld8            # EVALUATOR side
    from kcd.worlds7 import structure_match
    t0 = time.process_time()
    rng = np.random.default_rng(job["root"]); W = CompWorld8(rng, hidden=job["world"] == "comp8h")
    O, A = episodes(W, rng, NE); Ot, At = episodes(W, rng, NTEST)
    ev, evt = Evaluator(O, A, W.m), Evaluator(Ot, At, W.m)
    arm = dict(ARMS[job["arm"]]); level = arm.pop("level", False)
    cfg = Config(**{**BASE, **arm, "seed": job["root"]})
    core = (JointLevel if level else CPS0)(W.d_o, W.m, cfg)
    core.form(ev, born=NE)
    feats = [f for fs in core.S.values() for f in fs]
    pool = {key(s): s for f in feats for s in subexprs(f) if not has_act(s)}
    formed = {n: any(structure_match(to_tree(s), t) for s in pool.values()) for n, t in W.true_structures().items()}
    nm = core.predict_nmse(ev, evt, list(range(W.d_o)))
    return dict(id=job["id"], root=job["root"], world=job["world"], arm=job["arm"], formed=formed,
                nmse_y={str(j): nm[j] for j in Y}, nmse_y_geo=geo(nm[j] for j in Y), nmse_x_geo=geo(nm[j] for j in range(4)),
                n_feats=len(feats), structures={str(j): [repr(f) for f in fs] for j, fs in core.S.items()},
                n_cand_evals=int(core.n_cand_evals), core_cpu_s=time.process_time() - t0,
                code_sha=code_hash(["cps/core0.py", "scripts_r010/exp_x0.py"]),
                provenance=dict(world="R008 CompWorld8 (EVALUATOR, read-only)", formed="EVALUATOR_ONLY structure_match"))


def jobs():
    out = []
    for world, base, nr in (("comp8", 975101, 8), ("comp8h", 975111, 6)):     # 8 + 6 roots (cost probe 150 s/job)
        for arm in ("jd24", "jl24", "jd3", "jl3", "pt"):          # costliest arms first
            for i in range(nr):
                out.append(dict(id=f"{world}_{arm}_{base + i}", root=base + i, world=world, arm=arm))
    return out
