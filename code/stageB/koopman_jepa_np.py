"""Stage B preparation: Koopman-JEPA encoder coupled to LOOM (numpy, manual backprop).

STATUS: PREPARED, NOT TRAINED. G-B (new gradient path) is not approved. This module contains no optimizer loop.
Executed here: forward pass, analytic gradients, finite-difference gradient check, and LOOM consuming a *frozen,
randomly initialised* encoder block (no parameter update anywhere).

Model
  z_t = E_theta(o_t) = W2 tanh(W1 x_t + b1) + b2,  x_t = standardised observation
  per-action linear latent operators:  z_hat_{t+1} = A_{a_t} z_t + c_{a_t}   (Koopman-JEPA predictor)
  L = sum_{h=1..H} mean || z_hat_{t+h} - sg(z_{t+h}) ||^2                     (JEPA, stop-gradient target)
    + lam_reg * sum_r [ mean(p_r)^2 + (var(p_r) - 1)^2 ],  p = z U_r          (moment form of SIGReg, anti-collapse)
    + gamma * mean || [1, z_t] C - o_t ||^2                                     (observation grounding, Pi1)
    + eta_law * mean || [1, z_t] D - q_t ||^2                                   (LOOM law coordinates q_t as targets)
    with per-sample weights omega_t from LOOM closure defects (capacity where LOOM fails).

LOOM <-> JEPA loop (designed for G-B):
  1. JEPA forms latent features -> offered to LOOM as an 'enc' candidate block (same screening/admission as any lift)
  2. LOOM learns operators on [lifts, enc]; computes closure defects and extracts laws
  3. defects -> omega_t ; supported laws -> q_t targets ; LOOM operators restricted to enc coords -> A_b initialisation
  4. JEPA retrains with the modified objective -> new enc block -> LOOM re-admits prospectively
Provenance: EXTERNAL_RESEARCH_AGENT; HUMAN_SPECIFIED_PRIOR.
"""
import numpy as np


class KJEPA:
    def __init__(self, d_o, m, k=8, hidden=32, H=2, n_proj=16, lam_reg=1.0, gamma=0.5, eta_law=0.0, seed=0):
        r = np.random.default_rng(seed)
        self.d_o, self.m, self.k, self.H = d_o, m, k, H
        self.p = dict(W1=r.normal(0, 1 / np.sqrt(d_o), (hidden, d_o)), b1=np.zeros(hidden),
                      W2=r.normal(0, 1 / np.sqrt(hidden), (k, hidden)), b2=np.zeros(k),
                      A=np.stack([np.eye(k) * 0.9 + r.normal(0, 0.01, (k, k)) for _ in range(m)]), c=np.zeros((m, k)),
                      C=r.normal(0, 0.1, (k + 1, d_o)), D=np.zeros((k + 1, 1)))
        self.U = r.normal(0, 1 / np.sqrt(k), (k, n_proj))
        self.lam_reg, self.gamma, self.eta_law = lam_reg, gamma, eta_law
        self.mu = np.zeros(d_o); self.sd = np.ones(d_o)

    def set_norm(self, O):
        self.mu, self.sd = O.mean(0), O.std(0) + 1e-6

    def encode(self, O, p=None):
        p = self.p if p is None else p
        X = (O - self.mu) / self.sd
        Hh = np.tanh(X @ p["W1"].T + p["b1"])
        return Hh @ p["W2"].T + p["b2"], (X, Hh)

    def loss_and_grad(self, batch, p=None, need_grad=True):
        """batch: O (B, H+1, d_o), A (B, H) ints, w (B,) weights, q (B, 1) law targets or None."""
        p = self.p if p is None else p
        O, Acts, w = batch["O"], batch["A"], batch.get("w")
        B = O.shape[0]
        w = np.ones(B) if w is None else w
        Z, cache = self.encode(O.reshape(-1, self.d_o), p)
        Z = Z.reshape(B, self.H + 1, self.k)
        if batch.get("Ztgt") is not None:      # stop-gradient targets held fixed (as in training)
            Z = np.concatenate([Z[:, :1], batch["Ztgt"][:, 1:]], 1)
        z0 = Z[:, 0]
        preds = [z0]
        for h in range(self.H):
            Ah = p["A"][Acts[:, h]]; ch = p["c"][Acts[:, h]]
            preds.append(np.einsum("bij,bj->bi", Ah, preds[-1]) + ch)
        L = 0.0
        g_pred = [np.zeros((B, self.k)) for _ in range(self.H + 1)]
        for h in range(1, self.H + 1):
            diff = preds[h] - Z[:, h]          # target stop-gradient
            L += float(np.mean(w * (diff ** 2).sum(1)))
            g_pred[h] += 2 * w[:, None] * diff / B
        # anti-collapse regulariser on the online branch z0
        P = z0 @ self.U
        mu_r = P.mean(0); v_r = ((P - mu_r) ** 2).mean(0)
        L += self.lam_reg * float((mu_r ** 2 + (v_r - 1) ** 2).sum())
        gP = self.lam_reg * (2 * mu_r / B + 2 * (v_r - 1) * 2 * (P - mu_r) / B)
        g_z0 = gP @ self.U.T
        # observation grounding readout
        Z1 = np.hstack([np.ones((B, 1)), z0])
        X0 = (O[:, 0] - self.mu) / self.sd
        r_o = Z1 @ p["C"] - X0
        L += self.gamma * float(np.mean((r_o ** 2).sum(1)))
        gC = self.gamma * 2 * Z1.T @ r_o / B
        g_z0 += self.gamma * 2 * (r_o @ p["C"][1:].T) / B
        gD = np.zeros_like(p["D"])
        if self.eta_law > 0 and batch.get("q") is not None:
            r_q = Z1 @ p["D"] - batch["q"]
            L += self.eta_law * float(np.mean(r_q ** 2))
            gD = self.eta_law * 2 * Z1.T @ r_q / B
            g_z0 += self.eta_law * 2 * (r_q @ p["D"][1:].T) / B
        if not need_grad:
            return L, None
        # backprop through the operator chain
        gA = np.zeros_like(p["A"]); gc = np.zeros_like(p["c"])
        for h in range(self.H, 0, -1):
            a = Acts[:, h - 1]
            for b in range(self.m):
                idx = a == b
                if idx.any():
                    gA[b] += g_pred[h][idx].T @ preds[h - 1][idx]
                    gc[b] += g_pred[h][idx].sum(0)
            g_pred[h - 1] += np.einsum("bji,bj->bi", p["A"][a], g_pred[h])
        g_z0 = g_z0 + g_pred[0]
        # encoder backprop (online branch only: index 0 of each sequence)
        X, Hh = cache
        Hh0 = Hh.reshape(B, self.H + 1, -1)[:, 0]; X0r = X.reshape(B, self.H + 1, -1)[:, 0]
        gW2 = g_z0.T @ Hh0; gb2 = g_z0.sum(0)
        gH = (g_z0 @ p["W2"]) * (1 - Hh0 ** 2)
        gW1 = gH.T @ X0r; gb1 = gH.sum(0)
        return L, dict(W1=gW1, b1=gb1, W2=gW2, b2=gb2, A=gA, c=gc, C=gC, D=gD)

    def grad_check(self, batch, n_probe=40, eps=1e-6, seed=1):
        r = np.random.default_rng(seed)
        Zt, _ = self.encode(batch["O"].reshape(-1, self.d_o))
        batch = dict(batch, Ztgt=Zt.reshape(batch["O"].shape[0], self.H + 1, self.k))
        _, g = self.loss_and_grad(batch)
        errs = []
        for _ in range(n_probe):
            name = r.choice(list(self.p.keys()))
            if name == "D" and self.eta_law == 0:
                continue
            idx = tuple(r.integers(s) for s in self.p[name].shape)
            pp = {k: v.copy() for k, v in self.p.items()}; pm = {k: v.copy() for k, v in self.p.items()}
            pp[name][idx] += eps; pm[name][idx] -= eps
            fd = (self.loss_and_grad(batch, pp, False)[0] - self.loss_and_grad(batch, pm, False)[0]) / (2 * eps)
            an = g[name][idx]
            errs.append(abs(fd - an) / max(1e-8, abs(fd) + abs(an)))
        return float(np.max(errs)), float(np.median(errs))


def make_batch(eps, H, rng, B=128, weights=None, law=None):
    O, A, W, Q = [], [], [], []
    for _ in range(B):
        e = eps[rng.integers(len(eps))]
        t = rng.integers(len(e["A"]) - H + 1)
        O.append(e["O"][t:t + H + 1]); A.append(e["A"][t:t + H])
        W.append(1.0 if weights is None else weights(e, t))
        if law is not None:
            Q.append([law(e["O"][t])])
    return dict(O=np.array(O), A=np.array(A, int), w=np.array(W), q=(np.array(Q) if law is not None else None))


def enc_coords(model, block_id="E0"):
    """Expose a (frozen) encoder as a LOOM candidate block of measurement coordinates."""
    from loom0.core import Coord
    return [Coord("tanh_enc", (model, j), f"enc{block_id}[{j}]", origin="stageB") for j in range(model.k)]


GRADIENT_REGISTRY_ENTRY_DRAFT = dict(
    path_id="NOUS-JEPA-F003-STAGEB-KJEPA-LOOM",
    status="DRAFT / WAIT_AUTHORITY (not executed)",
    owner="NOUS-JEPA FOUNDATION_003 independent research (EXTERNAL_RESEARCH_AGENT design)",
    parameters=["encoder W1,b1,W2,b2", "per-action latent operators A_b, c_b", "grounding readout C", "law head D"],
    loss="JEPA multi-step latent prediction (stop-grad target) + moment-SIGReg + observation grounding + optional LOOM law targets, LOOM-defect sample weights",
    optimizer="Adam lr 1e-3, batch 128, <= 2,000 steps per LOOM cycle, <= 3 cycles; CPU only",
    data_scope="synthetic LOOM-0 worlds only (dev seeds 942501+/943501+ follow-up ranges); no official env, no protected seed",
    checks_before_run=["grad_check max rel err < 1e-5", "LOOM consumes frozen enc block (interface)", "no evaluator objects reachable from training code"],
    stop_rules=["latent collapse: min projected var < 0.05", "LOOM prospective admission of enc block fails 2 cycles in a row"],
    comparisons=["LOOM_full", "LOOM_R", "ESN_L", "GRU (gradient baseline, same G-B scope)"],
)
