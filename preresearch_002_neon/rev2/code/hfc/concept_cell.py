"""NOUS-HFC Rev 2 Core Module 2: Heterogeneous Learnable Concept Cells.

Pure CORE module (zero imports of world, evaluator, run scripts, or torch).
Unlike passive stored vectors or frozen operators, a ConceptCell is an autonomous micro-learner:
  C_k = (cell_id, rev_id, cell_kind, latent_dim, E_k, P_k, state, D_k, anchor, plasticity, e_proc, status)
Heterogeneous cell kinds (all obeying ONE functional-epistemic contract, WITHOUT forcing identical
dimensions or coordinates!):
  - "repr_linear"          : Local action-causal JEPA latent predictor (heterogeneous dim d_k)
  - "state_dyn"            : Persistent temporal memory / leaky-integrator state cell
  - "bilinear_rel"         : Cross-cell / cross-factor multiplicative relational cell (u_a * u_b)
  - "event_latch"          : Event-gated stateful latch cell (addresses R013-X unsolved y4!)
  - "composite_specialist" : Autonomously compiled & promoted higher-order specialist learner!
"""
from __future__ import annotations
from dataclasses import dataclass, field
import math
import numpy as np
from .exact_kernel import BoundedAffineEProcess, unit_chordal_metric, hilbert_seminorm


@dataclass
class ConceptCell:
    """Autonomous learnable Concept Cell with its own latent space, state, support, and e-process."""
    cell_id: str
    cell_kind: str                       # repr_linear | state_dyn | bilinear_rel | event_latch | composite_specialist
    latent_dim: int
    revision_id: int = 1
    status: str = "HOLD"                 # CANDIDATE | HOLD | LIVE | HISTORICAL | SUSPECT | PRUNED
    # Local coordinate encoder & heterogeneous predictor parameters
    encoder_W: np.ndarray = field(default_factory=lambda: np.zeros((1, 1)))   # (in_dim, latent_dim)
    encoder_mean: np.ndarray = field(default_factory=lambda: np.zeros(1))
    readout_w: np.ndarray = field(default_factory=lambda: np.zeros(1))
    readout_b: float = 0.0
    # Optional stateful / nonlinear internal dynamics parameters (for state_dyn / event_latch / bilinear / composite)
    dyn_params: dict = field(default_factory=dict)
    parent_ids: tuple[str, ...] = ()
    # Empirical support certificate + fixed behavioral witness anchor (for local LMC self-routing & anti-drift!)
    support_center: np.ndarray = field(default_factory=lambda: np.zeros(1))
    support_radius: float = 1e6
    anchor_probes: np.ndarray | None = None      # (N_p, in_dim) or structured probe cache
    anchor_outputs: np.ndarray | None = None     # (N_p,) canonical behavioral signature
    # Epistemic & plasticity metadata
    plasticity: float = 1.0                      # 1.0 = fully plastic, smaller = Riemannian protected
    e_process: BoundedAffineEProcess = field(default_factory=lambda: BoundedAffineEProcess(bound_B=6.0, alpha=0.05))
    cf_credit_sum: float = 0.0
    cf_checks: int = 0
    consecutive_nonpos_cf: int = 0
    # Honest compute & memory accounting
    active_flops_per_step: int = 0
    param_count: int = 0

    def local_encode(self, x: np.ndarray) -> np.ndarray:
        """Map input stream into this cell's OWN local coordinate frame Z_k in R^{d_k}."""
        X = np.atleast_2d(np.asarray(x, float))
        if self.encoder_W.shape[0] != X.shape[1]:
            # Safe slice/pad strictly for mismatched views when inspecting foreign inputs
            d_in = self.encoder_W.shape[0]
            if X.shape[1] >= d_in:
                X = X[:, :d_in]
            else:
                X = np.hstack([X, np.zeros((X.shape[0], d_in - X.shape[1]))])
        return (X - self.encoder_mean[None, :]) @ self.encoder_W

    def support_relevance(self, x: np.ndarray) -> np.ndarray:
        """Local self-routing affinity in (0, 1] (Ostapenko LMC principle: no fragile global router!)."""
        X = np.atleast_2d(np.asarray(x, float))
        if len(self.support_center) != X.shape[1]:
            return np.ones(X.shape[0])
        dist = np.linalg.norm(X - self.support_center[None, :], axis=1)
        scale = max(self.support_radius, 1e-3)
        return np.exp(-0.5 * np.maximum(dist / scale - 1.0, 0.0) ** 2)

    def predict_sequence(self, x_seq: np.ndarray, aux_inputs: dict[str, np.ndarray] | None = None) -> np.ndarray:
        """Execute this cell's heterogeneous causal computation on a time-ordered sequence (T, D)."""
        X = np.atleast_2d(np.asarray(x_seq, float))
        T = X.shape[0]
        if self.cell_kind == "repr_linear":
            Z = self.local_encode(X)
            return Z @ self.readout_w + self.readout_b

        if self.cell_kind == "state_dyn":
            # Persistent leaky state s_t = rho * s_{t-1} + Z_t
            Z = self.local_encode(X)
            rho = float(self.dyn_params.get("rho", 0.7))
            S = np.zeros_like(Z)
            s = np.zeros(Z.shape[1])
            for t in range(T):
                s = rho * s + Z[t]
                S[t] = s
            return S @ self.readout_w + self.readout_b

        if self.cell_kind == "bilinear_rel":
            # Non-additive multiplicative interaction u_a * u_b (either from aux parent cells or local Z coords)
            if aux_inputs is not None and len(self.parent_ids) >= 2:
                pa, pb = self.parent_ids[0], self.parent_ids[1]
                ua = aux_inputs[pa]
                ub = aux_inputs[pb]
                feat = np.column_stack([ua, ub, ua * ub])
            else:
                Z = self.local_encode(X)
                if Z.shape[1] >= 2:
                    feat = np.column_stack([Z[:, 0], Z[:, 1], Z[:, 0] * Z[:, 1]])
                else:
                    feat = np.column_stack([Z[:, 0], Z[:, 0] ** 2, np.ones(T)])
            return feat @ self.readout_w + self.readout_b

        if self.cell_kind == "event_latch":
            # Event-gated persistent state latch:
            # trigger_t = 1[u_gate(t) > tau],  s_t = (1 - g_t) * decay * s_{t-1} + g_t * u_val(t)
            # Directly resolves R013-X's unsolved continuous-to-discrete event latch (y4)!
            if aux_inputs is not None and len(self.parent_ids) >= 2:
                u_gate = aux_inputs[self.parent_ids[0]]
                u_val = aux_inputs[self.parent_ids[1]]
            else:
                Z = self.local_encode(X)
                u_gate = Z[:, 0]
                u_val = Z[:, 1] if Z.shape[1] > 1 else Z[:, 0]
            tau = float(self.dyn_params.get("tau", 0.5))
            decay = float(self.dyn_params.get("decay", 0.92))
            polarity = float(self.dyn_params.get("polarity", 1.0))
            s_seq = np.zeros(T)
            s = 0.0
            for t in range(T):
                trig = 1.0 if (polarity * u_gate[t] > tau) else 0.0
                if trig > 0.5:
                    s = float(u_val[t])
                else:
                    s = decay * s
                s_seq[t] = s
            return self.readout_w[0] * s_seq + self.readout_b

        if self.cell_kind == "composite_specialist":
            # Compiled higher-order specialist unit combining base repr + bilinear +/or latch feature bank
            Z = self.local_encode(X)
            feats = [Z]
            mode = self.dyn_params.get("composite_mode", "bilinear")
            if mode == "bilinear" and Z.shape[1] >= 2:
                feats.append((Z[:, 0] * Z[:, 1])[:, None])
            elif mode == "event_latch" and Z.shape[1] >= 2:
                tau = float(self.dyn_params.get("tau", 0.5))
                decay = float(self.dyn_params.get("decay", 0.92))
                pol = float(self.dyn_params.get("polarity", 1.0))
                s_seq = np.zeros(T)
                s = 0.0
                for t in range(T):
                    if pol * Z[t, 0] > tau:
                        s = float(Z[t, 1])
                    else:
                        s = decay * s
                    s_seq[t] = s
                feats.append(s_seq[:, None])
            elif mode == "both" and Z.shape[1] >= 2:
                feats.append((Z[:, 0] * Z[:, 1])[:, None])
                tau = float(self.dyn_params.get("tau", 0.5))
                decay = float(self.dyn_params.get("decay", 0.92))
                pol = float(self.dyn_params.get("polarity", 1.0))
                s_seq = np.zeros(T)
                s = 0.0
                for t in range(T):
                    if pol * Z[t, 0] > tau:
                        s = float(Z[t, 1])
                    else:
                        s = decay * s
                    s_seq[t] = s
                feats.append(s_seq[:, None])
            F = np.hstack(feats)
            return F @ self.readout_w + self.readout_b

        raise ValueError(f"Unknown cell_kind: {self.cell_kind}")

    def reanchor_after_encoder_drift(self, drifted_probes: np.ndarray) -> float:
        """Behavioral quotient re-anchoring after shared upstream JEPA encoder drifts/rotates!

        Preserves exact functional output on fixed probe window P_k without needing old coordinates.
        Returns post-reanchoring Hilbert residual error on probe set.
        """
        if self.anchor_outputs is None or self.cell_kind != "repr_linear":
            return 0.0
        P = np.atleast_2d(np.asarray(drifted_probes, float))
        # Solve least-squares map from drifted upstream space back to frozen behavioral signature
        # while maintaining this cell's local latent dimension!
        d_in = P.shape[1]
        mu = P.mean(axis=0)
        Pc = P - mu[None, :]
        # Re-align encoder_W * readout_w directly to preserve behavioral map P -> anchor_outputs
        y_sig = self.anchor_outputs - float(np.mean(self.anchor_outputs))
        # Ridge solve for effective linear operator in drifted coordinates
        G = Pc.T @ Pc + 1e-10 * np.eye(d_in)
        w_eff = np.linalg.solve(G, Pc.T @ y_sig)
        # Factor w_eff into local encoder_W (d_in x d_k) and readout_w (d_k,)
        W_new = np.zeros((d_in, self.latent_dim))
        nrm = max(float(np.linalg.norm(w_eff)), 1e-12)
        W_new[:, 0] = w_eff / nrm
        # Complete orthonormal columns if latent_dim > 1, preserving EXACT sign of column 0!
        if self.latent_dim > 1:
            col0 = W_new[:, 0].copy()
            q_full, _ = np.linalg.qr(np.column_stack([col0, np.eye(d_in)[:, : max(self.latent_dim - 1, 0)]]))
            if float(np.dot(q_full[:, 0], col0)) < 0.0:
                q_full[:, 0] = -q_full[:, 0]
            W_new = q_full[:, : self.latent_dim]
        self.encoder_mean = mu
        self.encoder_W = W_new
        self.readout_w = np.zeros(self.latent_dim)
        self.readout_w[0] = nrm
        self.readout_b = float(np.mean(self.anchor_outputs))
        self.revision_id += 1
        pred_after = self.predict_sequence(P)
        return hilbert_seminorm(pred_after, self.anchor_outputs)

    def behavioral_distance_to(self, other: "ConceptCell", probes: np.ndarray) -> tuple[float, float]:
        """Return (unit_chordal_pullback, hilbert_seminorm) on shared probe window."""
        y1 = self.predict_sequence(probes)
        y2 = other.predict_sequence(probes)
        return unit_chordal_metric(y1, y2), hilbert_seminorm(y1, y2)


def fit_repr_linear_cell(
    cell_id: str,
    X: np.ndarray,
    y: np.ndarray,
    latent_dim: int = 3,
    ridge: float = 1e-2,
    rotation_rng: np.random.Generator | None = None,
) -> ConceptCell:
    """Fit a local linear-JEPA ConceptCell with optional arbitrary local orthogonal coordinate rotation."""
    X = np.atleast_2d(np.asarray(X, float))
    y = np.asarray(y, float).ravel()
    T, D = X.shape
    mu = X.mean(axis=0)
    Xc = X - mu[None, :]
    d_k = min(latent_dim, D)
    # Predictive local JEPA subspace: span(predictive ridge direction, top principal axes)
    # then rotated by arbitrary local orthogonal frame R_k in O(d_k) (heterogeneous coordinates!)
    yc = y - float(np.mean(y))
    w_pred = np.linalg.solve(Xc.T @ Xc + ridge * max(T, 1) * np.eye(D), Xc.T @ yc)
    wn = float(np.linalg.norm(w_pred))
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    if wn > 1e-10 and d_k >= 1:
        v0 = w_pred / wn
        basis_raw = np.column_stack([v0, vt[:d_k].T]) if d_k > 1 else v0[:, None]
        q_b, _ = np.linalg.qr(basis_raw)
        W = q_b[:, :d_k].copy()
    else:
        W = vt[:d_k].T.copy()
    if rotation_rng is not None and d_k >= 2:
        Q_rot, _ = np.linalg.qr(rotation_rng.normal(0.0, 1.0, (d_k, d_k)))
        W = W @ Q_rot
    Z = Xc @ W
    Z_aug = np.hstack([Z, np.ones((T, 1))])
    reg = np.eye(d_k + 1) * ridge
    reg[-1, -1] = 1e-8
    coef = np.linalg.solve(Z_aug.T @ Z_aug + reg, Z_aug.T @ y)
    w, b = coef[:-1], float(coef[-1])

    rad = float(np.quantile(np.linalg.norm(Xc, axis=1), 0.90)) if T > 2 else 1.0
    probes = X[: min(T, 80)].copy()
    cell = ConceptCell(
        cell_id=cell_id,
        cell_kind="repr_linear",
        latent_dim=d_k,
        encoder_W=W,
        encoder_mean=mu,
        readout_w=w,
        readout_b=b,
        support_center=mu.copy(),
        support_radius=max(rad, 0.5),
        anchor_probes=probes,
        active_flops_per_step=int(2 * D * d_k + 2 * d_k),
        param_count=int(D * d_k + d_k + 1),
    )
    cell.anchor_outputs = cell.predict_sequence(probes)
    return cell


def fit_state_dyn_cell(
    cell_id: str,
    X: np.ndarray,
    y: np.ndarray,
    latent_dim: int = 2,
    rho_grid: tuple[float, ...] = (0.4, 0.65, 0.85, 0.93),
    ridge: float = 1e-2,
) -> ConceptCell:
    """Fit a persistent temporal state ConceptCell choosing leaky pole rho by strictly forward split."""
    X = np.atleast_2d(np.asarray(X, float))
    y = np.asarray(y, float).ravel()
    T, D = X.shape
    split = max(int(0.7 * T), 10)
    mu = X[:split].mean(axis=0)
    Xc = X - mu[None, :]
    d_k = min(latent_dim, D)
    _, _, vt = np.linalg.svd(Xc[:split], full_matrices=False)
    W = vt[:d_k].T.copy()
    Z = Xc @ W

    best = None
    for rho in rho_grid:
        S = np.zeros_like(Z)
        s = np.zeros(d_k)
        for t in range(T):
            s = rho * s + Z[t]
            S[t] = s
        Sa = np.hstack([S[:split], np.ones((split, 1))])
        reg = np.eye(d_k + 1) * ridge
        reg[-1, -1] = 1e-8
        coef = np.linalg.solve(Sa.T @ Sa + reg, Sa.T @ y[:split])
        pred_v = S[split:] @ coef[:-1] + coef[-1]
        mse_v = float(np.mean((y[split:] - pred_v) ** 2))
        if best is None or mse_v < best[0]:
            best = (mse_v, rho, coef[:-1], float(coef[-1]))

    _, best_rho, w, b = best
    # Refit readout on full training slice with chosen rho
    S = np.zeros_like(Z)
    s = np.zeros(d_k)
    for t in range(T):
        s = best_rho * s + Z[t]
        S[t] = s
    Sa = np.hstack([S, np.ones((T, 1))])
    reg = np.eye(d_k + 1) * ridge
    reg[-1, -1] = 1e-8
    coef = np.linalg.solve(Sa.T @ Sa + reg, Sa.T @ y)

    cell = ConceptCell(
        cell_id=cell_id,
        cell_kind="state_dyn",
        latent_dim=d_k,
        encoder_W=W,
        encoder_mean=mu,
        readout_w=coef[:-1],
        readout_b=float(coef[-1]),
        dyn_params={"rho": best_rho},
        support_center=mu.copy(),
        support_radius=max(float(np.quantile(np.linalg.norm(Xc, axis=1), 0.90)), 0.5),
        anchor_probes=X[: min(T, 80)].copy(),
        active_flops_per_step=int(2 * D * d_k + 4 * d_k),
        param_count=int(D * d_k + d_k + 2),
    )
    cell.anchor_outputs = cell.predict_sequence(cell.anchor_probes)
    return cell


def fit_event_latch_cell(
    cell_id: str,
    u_gate: np.ndarray,
    u_val: np.ndarray,
    y: np.ndarray,
    parent_ids: tuple[str, str] = (),
    tau_quantiles: tuple[float, ...] = (0.55, 0.70, 0.85),
    decay_grid: tuple[float, ...] = (0.85, 0.94, 0.99),
) -> ConceptCell:
    """Autonomously fit a continuous-to-discrete Event-Gated State Latch ConceptCell.

    Directly attacks R013-X's unsolved y4 failure by searching polarity, threshold quantile, and latch decay
    on a strictly forward split!
    """
    ug = np.asarray(u_gate, float).ravel()
    uv = np.asarray(u_val, float).ravel()
    y = np.asarray(y, float).ravel()
    T = len(y)
    split = max(int(0.7 * T), 12)

    best = None
    for pol in (1.0, -1.0):
        sg = pol * ug[:split]
        for q in tau_quantiles:
            tau = float(np.quantile(sg, q))
            for dec in decay_grid:
                s_seq = np.zeros(T)
                s = 0.0
                for t in range(T):
                    if pol * ug[t] > tau:
                        s = float(uv[t])
                    else:
                        s = dec * s
                    s_seq[t] = s
                A = np.column_stack([s_seq[:split], np.ones(split)])
                coef = np.linalg.solve(A.T @ A + 1e-4 * np.eye(2), A.T @ y[:split])
                pred_v = coef[0] * s_seq[split:] + coef[1]
                mse_v = float(np.mean((y[split:] - pred_v) ** 2))
                if best is None or mse_v < best[0]:
                    best = (mse_v, pol, tau, dec, coef)

    _, pol, tau, dec, _ = best
    # Refit final scalar readout on full slice
    s_seq = np.zeros(T)
    s = 0.0
    for t in range(T):
        if pol * ug[t] > tau:
            s = float(uv[t])
        else:
            s = dec * s
        s_seq[t] = s
    A = np.column_stack([s_seq, np.ones(T)])
    coef = np.linalg.solve(A.T @ A + 1e-4 * np.eye(2), A.T @ y)

    X_pair = np.column_stack([ug, uv])
    cell = ConceptCell(
        cell_id=cell_id,
        cell_kind="event_latch",
        latent_dim=2,
        encoder_W=np.eye(2),
        encoder_mean=np.zeros(2),
        readout_w=np.array([float(coef[0])]),
        readout_b=float(coef[1]),
        dyn_params={"tau": tau, "decay": dec, "polarity": pol},
        parent_ids=parent_ids,
        support_center=X_pair.mean(axis=0),
        support_radius=max(float(np.std(X_pair)) * 2.5, 0.5),
        active_flops_per_step=12,
        param_count=5,
    )
    return cell


def fit_bilinear_rel_cell(
    cell_id: str,
    u_a: np.ndarray,
    u_b: np.ndarray,
    y: np.ndarray,
    parent_ids: tuple[str, str] = (),
    ridge: float = 1e-2,
) -> ConceptCell:
    """Fit a relational multiplicative interaction cell combining two parent concepts/latents (u_a * u_b)."""
    ua = np.asarray(u_a, float).ravel()
    ub = np.asarray(u_b, float).ravel()
    y = np.asarray(y, float).ravel()
    T = len(y)
    F = np.column_stack([ua, ub, ua * ub, np.ones(T)])
    reg = np.eye(4) * ridge
    reg[-1, -1] = 1e-8
    coef = np.linalg.solve(F.T @ F + reg, F.T @ y)
    X_pair = np.column_stack([ua, ub])
    return ConceptCell(
        cell_id=cell_id,
        cell_kind="bilinear_rel",
        latent_dim=2,
        encoder_W=np.eye(2),
        encoder_mean=np.zeros(2),
        readout_w=coef[:3],
        readout_b=float(coef[3]),
        parent_ids=parent_ids,
        support_center=X_pair.mean(axis=0),
        support_radius=max(float(np.std(X_pair)) * 2.5, 0.5),
        active_flops_per_step=10,
        param_count=4,
    )
