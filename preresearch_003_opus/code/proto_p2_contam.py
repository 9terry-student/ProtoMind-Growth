"""P2 — transferred (borrowed) knowledge: use-count / BF-pooling (RKL-3) vs evidence-lineage learner cells with an
anytime-valid tension e-process.  python proto_p2_contam.py OUT.json
Chains 987201-987340 (140). A parent life (8 episodes, task K(D(x))) forms the leak-pole cell (Laplace belief, lineage
'parent'). The CHILD library receives this cell by transfer: 3/7 of the chains receive it CORRECT, the others CORRUPTED by
+-0.01 / 0.02 / 0.05 / 0.10 (local sd at n = 2 is about 0.004), same precision: confident wrong knowledge. Six child lives (2 episodes each, task K(D(x)) on new
drivers / gains, delay given) each give a local likelihood message (estimate, sd) for the pole, computed by refining the
pole on that life's data with the rest of the word fixed. Policies for the cell's reference value:
  lenient  : RKL-3 default — a used concept is confirmed; the value never changes
  strict   : RKL-3 D13-11 — Bayes-factor agreement with the stored (mu, sd): pool (precision weighted, stored precision
             counted as evidence), else counterexample; a never-confirmed transferred value retires on its first one
  fuse     : naive federated fusion — the borrowed precision is counted as evidence (information sum)
  lcn      : borrowed belief is a PRIOR without evidential weight; own messages update an own-evidence estimate; a
             tension e-process (Gaussian BF, tau = 0.05) tests H0: theta = mu_ref; when it crosses 1/alpha (alpha 0.05) the
             reference is replaced by the own-evidence estimate (HOLD -> active after one more agreeing life)
Metrics: per life |reference - truth|; detection of corrupted cells; false replacement of correct cells (FA)."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "code")); sys.path.insert(0, os.path.join(REPO, "code", "scripts_r013")); sys.path.insert(0, HERE)
from rkl3.algebra import refine, factor_sd, log_bf_same, profile_sse
from worlds13 import Universe13, Life
from lcn.cells import Belief, Tension

ROOTS = list(range(987201, 987341)); MAGS = (0.0, 0.0, 0.0, 0.01, 0.02, 0.05, 0.10); LIVES = 6; TAU = 0.05; ALPHA = 0.05


def local_msg(uni, seed, n, c):
    L = Life(uni, [("K", ("D", ("x", c)))] * 4, seed); O, A, Z = L.collect(n, 0)
    x = O[:, :-1, c]; D = np.c_[np.ones(x.size), O[:, :-1, 3].reshape(-1)]; y = O[:, 1:, 3].reshape(-1)
    grid = np.arange(-0.95, 0.96, 0.01)                     # the profile in p is sharply multimodal (dev check): global grid first
    p0 = grid[int(np.argmin([profile_sse(x, D, y, [("delay", uni.delta), ("pole", g)]) for g in grid]))]
    fs = [("delay", uni.delta), ("pole", float(p0))]; fs, _ = refine(x, D, y, fs, [1], maxfev=80)
    sd = factor_sd(x, D, y, fs, [1]).get(1); return float(fs[1][1]), float(sd[0])


def run_chain(root):
    uni = Universe13(root); r = np.random.default_rng([root, 9]); c = int(r.integers(3))
    mu_p, sd_p = local_msg(uni, root * 100, 8, c)
    mag = MAGS[root % len(MAGS)]; corrupt = mag > 0; delta = float(r.choice([-1.0, 1.0]) * mag)
    mu0 = float(np.clip(mu_p + delta, -0.97, 0.97)); truth = uni.p
    ref = {"lenient": mu0, "strict": mu0, "fuse": mu0, "lcn": mu0}
    st_prec = 1 / sd_p ** 2; fuse_J, fuse_h = st_prec, st_prec * mu0
    strict = dict(mu=mu0, sd=sd_p, conf=0.0, retired=False, prec=st_prec)
    cell = Belief([mu0], [[st_prec]], lineage=(), borrowed=True); T = Tension(TAU ** 2, ALPHA); hold = None; replaced_at = None
    ref_var = sd_p ** 2            # the reference value is itself an estimate: its sd enters the null (approximation, see doc)
    traj = []
    for g in range(LIVES):
        est, sd = local_msg(uni, root * 100 + 10 + g, 2, c)
        # strict (RKL-3 D13-11)
        if not strict["retired"]:
            if log_bf_same("pole", np.array([est]), np.array([sd]), np.array([strict["mu"]]), np.array([strict["sd"]])) > 0:
                p_ = 1 / sd ** 2; strict["mu"] = (strict["prec"] * strict["mu"] + p_ * est) / (strict["prec"] + p_); strict["prec"] += p_
                strict["sd"] = 1 / np.sqrt(strict["prec"]); strict["conf"] += 1
            elif strict["conf"] < 1:
                strict["retired"] = True; strict["mu"] = est; strict["prec"] = 1 / sd ** 2; strict["sd"] = sd      # replaced by a new concept
        ref["strict"] = strict["mu"]
        # naive fusion
        fuse_J += 1 / sd ** 2; fuse_h += est / sd ** 2; ref["fuse"] = fuse_h / fuse_J
        # lcn
        cell.absorb([est], [[1 / sd ** 2]], lineage=f"life{g}")
        own, Jown = cell.own_estimate()
        if hold is not None:
            if abs(est - hold) < 2.5 * sd:
                ref["lcn"] = float(own[0]); ref_var = float(1 / Jown[0, 0]); hold = None; T.reset()   # promote after an agreeing life
        elif T.update([est], [[sd ** 2 + ref_var]], [ref["lcn"]]):
            hold = float(own[0]); replaced_at = g                          # falsified: own evidence goes to HOLD
        traj.append(dict(life=g, est=est, sd=sd, err={k: abs(v - truth) for k, v in ref.items()}, logE=T.logE))
    return dict(root=root, corrupt=corrupt, delta=delta, truth=truth, parent_mu=mu_p, parent_sd=sd_p, lcn_replaced_at=replaced_at,
                strict_retired=strict["retired"], traj=traj)


if __name__ == "__main__":
    out = [run_chain(rt) for rt in ROOTS]
    json.dump(dict(experiment="P2", results=out, provenance=dict(world="EVALUATOR (worlds13)", truth="EVALUATOR_ONLY",
                                                                  corruption="CORRUPTED_CONTROL (experimenter)")), open(sys.argv[1], "w"), indent=1, default=float)
    print("done", len(out))
