"""R10-F: autonomous inquiry when the current explanation is insufficient. RareWorld10 roots 976201-976208.
24 training episodes in 6 blocks of 4; after each block the Core re-forms CPS-0 knowledge on its own data and re-plans.
The final learner is the same for every arm (RKL-0 on the 24 episodes), so arms differ ONLY in the experience chosen.
Arms (every action's selection probability is recorded; the re-plan rule is fixed and logged):
  uniform       a ~ U(3)
  persist       blocked policy, persistence 0.9 (generic statistics control: sustained actions without adaptivity)
  diversity     novelty of the action-trigram context: p ~ 0.2/3 + 0.8 softmax(-log(1 + n_c) / tau)
  insuff        explanation-insufficiency inquiry: context c = (a_{t-2}, a_{t-1}, a_t); score(c) = mean normalised
                residual of the Core's CURRENT knowledge in c (own data) / global mean + 1/sqrt(1 + n_c);
                p ~ 0.2/3 + 0.8 softmax(score / tau)     (Core-side only: own residuals, no evaluator signal)
  xyoked        cross-yoked: replays (open loop) the action sequences that `insuff` chose in ANOTHER world (root i+1):
                same action statistics, no adaptation to THIS world  -> separates adaptive selection from statistics
Evaluation (EVALUATOR_ONLY): NMSE on uniform-policy and persistent-policy test sets (24 episodes each), in-sample NMSE
on the arm's own data (selected experience), functional formation of the hidden charge, charge coverage of own data."""
import os, json, time
import numpy as np
import budget10 as B
from common10 import code_hash, geo
from worlds10f import RareWorld10, rollout, test_sets
from worlds10 import functional_formation
from rkl.core import RKL, Config
from rkl.expr import Evaluator, Registry
from loom0.envs import behavior_action

NB, PER, NTEST, TAU, EPS = 6, 4, 24, 0.25, 0.2
Y = (3, 4, 5)


def ctx(A, a):
    a2 = A[-2] if len(A) >= 2 else -1; a1 = A[-1] if len(A) >= 1 else -1
    return (a2 + 1) * 12 + (a1 + 1) * 3 + a


def residual_stats(O, A, m):
    """Core-side: CPS-0 knowledge on own data -> per-position normalised squared residual -> per-context mean / count."""
    reg = Registry(); ev = Evaluator(O, A, m, reg)
    core = RKL(O.shape[2], m, Config(latent=False, seed=0, check=B.check), reg).form(ev, born=len(O))
    from cps.core0 import Target
    e = np.zeros(ev.E * ev.T)
    for j in range(O.shape[2]):
        t = Target(core._y(ev, j), core._base(ev, j) + [ev.col(f) for f in core.S.get(j, [])])
        e += t.resid() ** 2 / max(t.y.var(), 1e-12)
    cs = np.array([ctx(list(A[i, :t]), A[i, t]) for i in range(ev.E) for t in range(ev.T)])
    mean = np.full(48, np.nan); cnt = np.zeros(48)
    for c in range(48):
        k = cs == c; cnt[c] = k.sum()
        if cnt[c]:
            mean[c] = e[k].mean()
    return mean / e.mean(), cnt, core


def softmax_policy(scores_fn, m):
    def fn(t, A, O, rng):
        s = np.array([scores_fn(A, a) for a in range(m)])
        z = np.exp((s - s.max()) / TAU); p = EPS / m + (1 - EPS) * z / z.sum()
        a = int(rng.choice(m, p=p)); return a, float(p[a])
    return fn


def collect(job, W, rng, replay=None):
    m = W.m; Os, As, Ps, Ss, plan_log = [], [], [], [], []
    cnt_all = np.zeros(48)
    for blk in range(NB):
        if job["arm"] == "insuff" and blk > 0:
            mean, cnt, core = residual_stats(np.array(Os), np.array(As), m)
            score = np.where(np.isnan(mean), 1.0, mean) + 1.0 / np.sqrt(1.0 + cnt)
            plan_log.append(dict(block=blk, top_contexts=[int(c) for c in np.argsort(-score)[:5]], top_scores=sorted(score)[-5:][::-1],
                                 structures={str(j): [repr(f) for f in fs] for j, fs in core.S.items()}))
        for ep in range(PER):
            if job["arm"] == "uniform" or (job["arm"] == "insuff" and blk == 0):
                fn = lambda t, A, O, r: (int(r.integers(m)), 1.0 / m)
            elif job["arm"] == "persist":
                st = {"a": None}
                def fn(t, A, O, r, st=st):
                    a, p = behavior_action(r, m, st["a"], "blocked"); st["a"] = a; return a, p
            elif job["arm"] == "diversity":
                fn = softmax_policy(lambda A, a: -np.log1p(cnt_all[ctx(A, a)]), m)
            elif job["arm"] == "insuff":
                fn = softmax_policy(lambda A, a, score=score: score[ctx(A, a)], m)
            elif job["arm"] == "xyoked":
                seq = replay[len(As)]
                fn = lambda t, A, O, r, seq=seq: (int(seq[t]), 1.0)
            O, A, P, S = rollout(W, rng, fn)
            for t in range(len(A)):
                cnt_all[ctx(list(A[:t]), A[t])] += 1
            Os.append(O); As.append(A); Ps.append(P); Ss.append(S)
            B.check()
    return np.array(Os), np.array(As), np.array(Ps), np.array(Ss), plan_log


def run(job):
    i, arm = job["i"], job["arm"]; root = 976201 + i
    rng = np.random.default_rng(root); W = RareWorld10(rng)
    tests = test_sets(W, np.random.default_rng([root, 7]), NTEST)              # fixed per root, independent of the arm
    replay = None
    if arm == "xyoked":
        src = json.load(open(os.path.join(B.RUNS, "f", f"f_insuff_{(i + 1) % 8}.json"), encoding="utf-8"))
        replay = [np.array(a) for a in src["actions"]]
    t0 = time.process_time()
    O, A, P, S, plan_log = collect(job, W, np.random.default_rng([root, 11]), replay)
    t_collect = time.process_time() - t0
    reg = Registry(); ev = Evaluator(O, A, W.m, reg)
    core = RKL(W.d_o, W.m, Config(seed=root, check=B.check), reg).form(ev, born=len(O))
    res = {}
    for pol, (Ot, At, St) in tests.items():
        evt = Evaluator(Ot, At, W.m, reg)
        nm = core.predict_nmse(Evaluator(O, A, W.m, reg), evt, range(W.d_o))
        res[pol] = dict(nmse={str(j): nm[j] for j in range(W.d_o)}, nmse_y_geo=geo(nm[j] for j in Y), nmse_y1=nm[4],
                        formation=functional_formation(evt, core.all_structures(), W.hidden(St, Ot)))
    own = core.predict_nmse(Evaluator(O, A, W.m, reg), Evaluator(O, A, W.m, reg), range(W.d_o))
    charge = S[:, 1:, 7]
    return dict(id=job["id"], i=i, arm=arm, root=root, test=res, own_nmse_y1=own[4], own_nmse_y_geo=geo(own[j] for j in Y),
                own_charge_frac=float((charge > 0.1).mean()), action_hist=np.bincount(A.reshape(-1), minlength=3).tolist(),
                actions=A.tolist(), propensities=P.tolist(), plan_log=plan_log, knowledge=core.export(),
                collect_cpu_s=t_collect, core_cpu_s=time.process_time() - t0,
                code_sha=code_hash(["rkl/core.py", "scripts_r010/exp_f.py", "scripts_r010/worlds10f.py"]))


def jobs():
    js = [dict(id=f"f_{arm}_{i}", i=i, arm=arm) for i in range(8) for arm in ("insuff", "uniform", "persist", "diversity")]
    return js + [dict(id=f"f_xyoked_{i}", i=i, arm="xyoked") for i in range(8)]
