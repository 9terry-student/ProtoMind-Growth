"""Study B: interventional identity with Core-chosen experiences (pre-registration HYPOTHESES_PREREGISTERED_F015O_B.json).
B1 roots 990401-990520: scenarios same / coinc / common / partial (full action menu) and unident (menu obs, do_u only;
   truth alternates same / common) x policies passive / random / eig / value / oracle (budget 20 cost units).
B2 roots 990521-990580: a 6-pair cell-connection graph with HUMAN_SPECIFIED_PRIOR edges (user declarations, half wrong
   by design) revised by experience: accept_user / uniform EIG (budget 40 split) / value-global (budget 40 shared)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from worlds_b import BWorld  # noqa: E402  (EVALUATOR_ONLY)
from lcn1 import inquiry as Q  # noqa: E402
import budget15 as B  # noqa: E402

B1 = list(range(990401, 990521)); B2 = list(range(990521, 990581))
SCEN = ("same", "coinc", "common", "partial", "unident"); POL = ("passive", "random", "eig", "value", "oracle")
RIGHT = dict(same="tie", coinc="untie", common="untie", partial="partial")
FULL = ("obs", "do_u", "do_a", "do_b"); RESTR = ("obs", "do_u")


def episode(W, policy, menu, budget, rng, prior=None):
    acts, y, v, spent, trace = [], np.zeros(0), np.zeros(0), 0.0, []
    if policy == "oracle":
        return dict(decision=RIGHT[W.truth] if menu == FULL else "abstain", spent=0.0, acts=[], post=None)
    while True:
        a = Q.choose(policy, acts, y, v, prior, menu, spent, budget, rng, v_new=np.array([0.0006, 0.0006])) if acts or policy != "passive" else "obs"
        if a is None:
            break
        est, var, _ = W.experience(a); acts.append(a); y = np.r_[y, est]; v = np.r_[v, var]; spent += Q.COST[a]
        trace.append(a); B.check()
    post = Q.posterior(acts, y, v, prior) if acts else (np.asarray(prior) if prior is not None else np.ones(4) / 4)
    d, el = Q.decide(post)
    return dict(decision=d, exp_loss=el, spent=spent, acts=trace, post=post.tolist())


def run_b1(root):
    out = {}
    for si, scen in enumerate(SCEN):
        truth = scen if scen != "unident" else ("same" if root % 2 else "common"); menu = FULL if scen != "unident" else RESTR
        rec = dict(truth=truth, menu=list(menu))
        for pol in POL:
            W = BWorld(root, truth, salt=si, stream=POL.index(pol)); rng = np.random.default_rng([root, 403, si, POL.index(pol)])  # same world, own stream
            r = episode(W, pol, menu, 20.0, rng); right = RIGHT[truth] if scen != "unident" else "abstain"
            r["correct"] = r["decision"] == right; r["wrong_tie"] = r["decision"] == "tie" and truth != "same"
            r["future_mse"] = W.future_error(r["decision"]); rec[pol] = r
        out[scen] = rec
    return out


def run_b2(root):
    rng0 = np.random.default_rng([root, 404]); pairs = []
    for i in range(6):
        decl = "same" if i < 3 else "distinct"
        if decl == "same":
            truth = rng0.choice(["same", "same", "common", "coinc"])
        else:
            truth = rng0.choice(["coinc", "common", "same", "partial"])
        prior = [0.55, 0.15, 0.15, 0.15] if decl == "same" else [0.1, 0.35, 0.35, 0.2]
        pairs.append(dict(decl=decl, truth=str(truth), prior=prior))
    out = dict(pairs=[dict(decl=p["decl"], truth=p["truth"]) for p in pairs])
    for pol in ("accept_user", "uniform", "value_global"):
        Ws = [BWorld(root, p["truth"], salt=100 + i) for i, p in enumerate(pairs)]; rng = np.random.default_rng([root, 405, pol == "value_global"])
        st = [dict(acts=[], y=np.zeros(0), v=np.zeros(0)) for _ in pairs]; spent = 0.0
        if pol == "uniform":
            for i, p in enumerate(pairs):
                r = episode(Ws[i], "eig", FULL, 40.0 / 6, rng, prior=p["prior"]); st[i]["res"] = r; spent += r["spent"]
        elif pol == "value_global":
            while True:
                best = None
                for i, p in enumerate(pairs):
                    post = Q.posterior(st[i]["acts"], st[i]["y"], st[i]["v"], p["prior"]) if st[i]["acts"] else np.asarray(p["prior"])
                    cur = Q.decide(post)[1]
                    for a in FULL:
                        if spent + Q.COST[a] > 40:
                            continue
                        smp = Q.predictive_samples(st[i]["acts"], st[i]["y"], st[i]["v"], post, a, np.array([0.0006, 0.0006]), rng, n=32)
                        val = cur - np.mean([Q.decide(Q.posterior(st[i]["acts"] + [a], np.r_[st[i]["y"], s], np.r_[st[i]["v"], 0.0006, 0.0006], p["prior"]))[1] for s in smp])
                        net = val - 0.1 * Q.COST[a]
                        if best is None or net > best[0]:
                            best = (net, i, a)
                if best is None or best[0] <= 0:
                    break
                _, i, a = best; est, var, _ = Ws[i].experience(a)
                st[i]["acts"].append(a); st[i]["y"] = np.r_[st[i]["y"], est]; st[i]["v"] = np.r_[st[i]["v"], var]; spent += Q.COST[a]; B.check()
        res = []
        for i, p in enumerate(pairs):
            if pol == "uniform":
                d = st[i]["res"]["decision"]; n_a = len(st[i]["res"]["acts"])
            else:
                post = Q.posterior(st[i]["acts"], st[i]["y"], st[i]["v"], p["prior"]) if st[i]["acts"] else np.asarray(p["prior"])
                d = Q.decide(post)[0]; n_a = len(st[i]["acts"])
            user_right = (p["decl"] == "same") == (p["truth"] == "same")
            res.append(dict(decision=d, correct=d == RIGHT[p["truth"]], wrong_tie=d == "tie" and p["truth"] != "same", n_actions=n_a,
                            user_right=bool(user_right), future_mse=Ws[i].future_error(d)))
        out[pol] = dict(spent=spent, pairs=res)
    return out


def run(job):
    root = job["root"]
    return dict(id=job["id"], root=root, part=job["part"], result=run_b1(root) if job["part"] == "b1" else run_b2(root))


def jobs():
    return [dict(id=f"b1_{r}", root=r, part="b1", cap_s=600) for r in B1] + [dict(id=f"b2_{r}", root=r, part="b2", cap_s=900) for r in B2]
