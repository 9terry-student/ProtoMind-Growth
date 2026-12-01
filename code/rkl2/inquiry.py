"""RKL-2 active inquiry (R012-F). CORE module: never imports world / evaluator code.

Before each new episode the Core chooses a behaviour policy from a menu by the expected information gain (EIG) about the
structures it is currently comparing, computed under its OWN world model:
  * world model: per-action AR(1) for every observed channel, c_{t+1} = a_{c,act} c_t + b_{c,act} + e (least squares on the
    Core's data so far) — CORE_GENERATED, crude on purpose;
  * competing structures: for every target, the top candidates of the Core's last formation round (LTI latents on a source,
    selective latents on (source, gate)), each with its KSE posterior covariance on the current design (knowledge prior
    included, so knowledge changes what is uncertain);
  * EIG of a policy = sum over targets and candidates of w_c * 1/2 log det(I + Phi_new Sigma_post Phi_new') (noise units),
    Phi_new = the candidate's lift on episodes simulated from the world model under the policy, w_c = softmax of the
    candidates' storage-aware scores (posterior plausibility of each competing structure).
Candidates outside the candidate set are reached only through the generic part of the prior (tau0 P_gen), which keeps
weight on every direction of the span; this is the honest limit of EIG inquiry (directive sec. 11)."""
import ast
import numpy as np
from . import kse as KS
from .core2 import Ev

POLICIES = {"habit0": (0.8, 0.1, 0.1), "uniform": (1 / 3, 1 / 3, 1 / 3), "bias1": (0.1, 0.8, 0.1), "bias2": (0.1, 0.1, 0.8)}


def sample_actions(probs, E, T, rng, stick=0.5):
    p = np.asarray(probs, float); A = np.zeros((E, T), int); A[:, 0] = rng.choice(len(p), size=E, p=p)
    for t in range(1, T):
        keep = rng.random(E) < stick; A[:, t] = np.where(keep, A[:, t - 1], rng.choice(len(p), size=E, p=p))
    return A


class WorldModel:
    def __init__(self, O, A, m):
        X, Xn = O[:, :-1], O[:, 1:]; self.m = m; d = O.shape[2]
        self.a = np.zeros((d, m)); self.b = np.zeros((d, m)); self.s = np.zeros(d); self.x0 = O[:, 0]
        for c in range(d):
            res = []
            for k in range(m):
                msk = A == k
                if msk.sum() < 3:
                    self.a[c, k], self.b[c, k] = 0.0, float(Xn[..., c].mean()); continue
                x, y = X[..., c][msk], Xn[..., c][msk]
                M = np.c_[x, np.ones_like(x)]; coef = np.linalg.lstsq(M, y, rcond=None)[0]
                self.a[c, k], self.b[c, k] = coef; res.append(y - M @ coef)
            self.s[c] = float(np.concatenate(res).std()) if res else 0.1

    def simulate(self, probs, E, T, rng):
        A = sample_actions(probs, E, T, rng); d = self.a.shape[0]
        O = np.zeros((E, T + 1, d)); O[:, 0] = self.x0[rng.integers(len(self.x0), size=E)]
        for t in range(T):
            k = A[:, t]
            O[:, t + 1] = self.a[:, k].T * O[:, t] + self.b[:, k].T + rng.normal(0, 1, (E, d)) * self.s
        return O, A


def _post_cov(core, blk, H, gens):
    """KSE posterior covariance of w (noise units) on all blocks of blk: (Sigma^-1 + S)^-1 via the factor Sigma = V V'."""
    st = blk.upto(len(blk.bidx)); f = KS.fit(st, H, gens)
    S, q, r2, m, DDi = KS.residualise(st); L = S.shape[0]
    R = np.eye(L) if f["gen"] is None else KS.tc_factor(L, f["gen"])[0]
    V = [np.sqrt(f["tau0"]) * R]
    if H is not None and (f["tau"] > 0).any():
        A = np.flatnonzero(f["tau"] > 0); V.append(H[:, A] * np.sqrt(f["tau"][A]))
    V = np.concatenate(V, 1)
    Mm = np.eye(V.shape[1]) + V.T @ S @ V
    if not np.all(np.isfinite(Mm)):
        return None
    return V @ np.linalg.lstsq(Mm, V.T, rcond=None)[0]


def choose_policy(core, O, A, rng, menu=POLICIES, n_sim=2, top=3):
    """returns (best policy name, {policy: EIG}). Uses the candidates of the Core's latest formation round per target."""
    m = core.m; wm = WorldModel(O, A, m); ev = Ev(O, A, m, core.lib, use_fwd=False)
    bidx = np.array_split(np.arange(ev.n()), core.cfg.B)
    Hall, _ = core.directions(); H = Hall if core.cfg.knowledge_prior else None
    last = {}
    for rec in core.events:
        last[rec["target"]] = rec
    comps = []
    for j, rec in last.items():
        tops = rec.get("top", [])[:top]
        if not tops:
            continue
        sc = np.array([t.get("score", t.get("net", 0.0)) for t in tops], float); w = np.exp(sc - sc.max()); w /= w.sum()
        y = ev.Y[:, :, j].reshape(-1); D = np.stack([np.ones(ev.n()), ev.col(("ch", j))] + [ev.col(e) for e in core.S.get(j, [])], 1)
        for t, wc in zip(tops, w):
            src = ast.literal_eval(t["src"]); gate = ast.literal_eval(t["gate"]) if t.get("gate") else None
            if t["kind"] == "lti_latent":
                Phi = ev.fir(src, core.cfg.L); sd = Phi[:, 0].std()
                if sd < 1e-6:
                    continue
                P = _post_cov(core, KS.Blocks(Phi / sd, D, y, bidx), H, core.cfg.gens)
            else:
                X = ev.sel_lift(src, gate); sd = X.std(0); sd = np.where(sd > 1e-6, sd, np.inf)
                P = _post_cov(core, KS.Blocks(X / sd, D, y, bidx), None, (None,))
            if P is not None:
                comps.append((wc, t["kind"], src, gate, sd, P))
    scores = {}
    for name, probs in menu.items():
        tot = 0.0
        for k in range(n_sim):
            Os, As = wm.simulate(probs, 1, ev.T, np.random.default_rng([int(rng.integers(1 << 30)), k]))
            es = Ev(Os, As, m, core.lib, use_fwd=False)
            for wc, kind, src, gate, sd, P in comps:
                Phi = es.fir(src, core.cfg.L) / sd if kind == "lti_latent" else es.sel_lift(src, gate) / sd
                G = Phi @ P @ Phi.T; sgn, ld = np.linalg.slogdet(np.eye(len(G)) + G)
                tot += wc * 0.5 * ld / n_sim
        scores[name] = float(tot)
    return max(scores, key=scores.get), scores
