"""P1 EVALUATOR-side diagnostic (never used for verdicts): screen gain (the Core's FWL one-step screen) of the true
structures and of their sub-parts after n episodes of a passive life. usage: p1_screen_diag.py ROOT WORLD N"""
import sys
import numpy as np
from loom0.envs import collect_episode
from kcloom.worlds import rngs
from kcloom.opstats import OperatorStats
from kcd import trees as T
from kcg.worlds8 import WORLDS8
from kcg.gcore import GCore

root, wname, n = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
rw, rx, re_, cseed, rb = rngs(root); w = WORLDS8[wname](rw)
eps = [collect_episode(w, rx) for _ in range(n)]
kc = GCore(w.d_o, w.m, cseed, gen="kfunc")
for i, ep in enumerate(eps):
    kc.observe(ep)
tg = w.true_structures(); xa, xb = tg["gen1"][2][1], tg["gen1"][2][2]; xc = tg["gen2"][2]; xd = tg["gen4"][2]
extra = dict(p_ab=("prod", xa, xb), p_cd=("prod", xc, xd), p_abc=("prod", ("prod", xa, xb), xc), mem_p_abc=("mem", 0.78, ("prod", ("prod", xa, xb), xc)))
exprs = dict(tg, **extra)
C = [T.tree_coord(e) for e in exprs.values()]
tr = kc.eps[: max(2, int(0.75 * len(kc.eps)))]
Xs, As = kc._stack(kc.eps); X = kc.X(Xs); V = T.TreeLift(C).episodes(X, As)
P, Y, A = kc.psi_y_a(kc.eps); Tn = As.shape[1]; Vc = V[:, :Tn].reshape(-1, len(C)); ntr = len(tr) * Tn
st = OperatorStats(P.shape[1], kc.d_o, kc.m, prior_prec=kc.rho); st.update(P[:ntr], Y[:ntr], A[:ntr])
K = st.K_scaled(kc.rho); R = Y - np.einsum("nd,ndq->nq", P, K[A]); base = (R[ntr:] ** 2).sum()
per = (R[ntr:] ** 2).sum(0) / base
print("residual share per output", np.round(per, 3))
for name, c in zip(exprs, range(len(C))):
    v = (Vc[:, c] - Vc[:ntr, c].mean()) / (Vc[:ntr, c].std() + 1e-6); sse = 0.0; sse_j = np.zeros(R.shape[1])
    for b in range(kc.m):
        kt = A[:ntr] == b; kv = A[ntr:] == b
        Pt = P[:ntr][kt]
        cw = np.linalg.lstsq(Pt.T @ Pt + 1e-6 * np.eye(Pt.shape[1]), Pt.T @ v[:ntr][kt], rcond=None)[0]
        vt = v[:ntr][kt] - Pt @ cw; vv = v[ntr:][kv] - P[ntr:][kv] @ cw
        beta = (vt @ R[:ntr][kt]) / (vt @ vt + 1e-3 * len(vt))
        e2 = (R[ntr:][kv] - np.outer(vv, beta)) ** 2; sse += e2.sum(); sse_j += e2.sum(0)
    gj = 1 - sse_j / ((R[ntr:] ** 2).sum(0) + 1e-12)
    print(f"{name:10s} {T.sig(T.canon(exprs[name])):55s} gain {1 - sse / base:+.4f}  best-output {int(np.argmax(gj))} {gj.max():+.3f}")
