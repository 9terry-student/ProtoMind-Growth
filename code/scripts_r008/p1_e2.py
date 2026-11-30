"""P1 (never used for verdicts): CompWorld8 identifiability (EVALUATOR-side oracle diagnostic) and generator cost.
usage: p1_e2.py ident ROOT WORLD | p1_e2.py life ROOT WORLD GEN [N_EP]"""
import sys, json, time
import numpy as np
from loom0.envs import collect_episode
from kcloom.worlds import make_eval, rngs
from kcd import trees as T
from kcg.worlds8 import WORLDS8
from kcg.gcore import GCore
from kcg.life import life


def ident(root, wname, n_ep=64):
    rw, rx, re_, cseed, rb = rngs(root); w = WORLDS8[wname](rw)
    eps = [collect_episode(w, rx) for _ in range(n_ep)]
    O = np.stack([e["O"] for e in eps]); A = np.stack([e["A"] for e in eps])
    mu, sd = O.reshape(-1, 8).mean(0), O.reshape(-1, 8).std(0) + 1e-9; X = (O - mu) / sd
    tg = w.true_structures(); Tn = A.shape[1]
    V = T.TreeLift([T.tree_coord(e) for e in tg.values()]).episodes(X, A)[:, :Tn]   # value at t (history up to t)
    Xt, Xn, At = X[:, :Tn].reshape(-1, 8), X[:, 1:].reshape(-1, 8), A.reshape(-1); V = V.reshape(-1, len(tg))
    out = {}
    for j in range(8):
        y = Xn[:, j]
        def r2(F):
            res = 0.0
            for b in range(4):
                k = At == b; Fb = np.c_[np.ones(k.sum()), F[k]]
                c = np.linalg.lstsq(Fb, y[k], rcond=None)[0]; res += ((y[k] - Fb @ c) ** 2).sum()
            return 1 - res / ((y - y.mean()) ** 2).sum()
        base = r2(Xt); gains = {n: round(r2(np.c_[Xt, V[:, i]]) - base, 4) for i, n in enumerate(tg)}
        out[f"obs{j}"] = dict(base_r2=round(base, 4), gain=gains)
    return dict(structure={k: T.sig(T.canon(v)) for k, v in tg.items()}, r2=out)


if __name__ == "__main__":
    mode, root, wname = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    if mode == "ident":
        print(json.dumps(ident(root, wname), indent=0))
    else:
        gen = sys.argv[4]; n_ep = int(sys.argv[5]) if len(sys.argv) > 5 else 64; ctrl = sys.argv[6] if len(sys.argv) > 6 else "normal"
        rw, rx, re_, cseed, rb = rngs(root); w = WORLDS8[wname](rw)
        eps = [collect_episode(w, rx) for _ in range(n_ep)]; ev = make_eval(w, re_)
        kc = GCore(w.d_o, w.m, cseed, gen=gen, parent_ctrl=ctrl)
        t0 = time.time(); r = life(kc, eps, ev, w.true_structures(), ck=(16, 32, 48, 64)[: max(1, n_ep // 16)])
        print(gen, ctrl, "wall", round(time.time() - t0), "cpu", round(r["cpu"]), "adm", r["n_admitted"], "depth", r["max_depth_admitted"],
              "gen", r["max_gen_admitted"], "screened", r["n_screened"])
        print({k: (v["formed"], v["first_live"], v["first_born"]) for k, v in r["formed_EVALUATOR_ONLY"].items()})
        print({k: round(v["nmse"], 4) if "nmse" in v else {kk: vv for kk, vv in v.items() if kk != "lift"} for k, v in r["checkpoints"].items()})
        print("lift", r["knowledge"]["lift"])
        print("rounds", [(x["t"], x.get("info"), x["born"]) for x in r["knowledge"]["log"] if x.get("ev") == "GRAMMAR_ROUND"][-4:])
