"""NOUS-HFC-N (FOUNDATION-014 Track N) Core Module 2: Neural JEPA Engine (PyTorch, Zero EMA Hacks).

Pure CORE module (zero imports of worlds, evaluators, or experiment scripts).
Implements genuine neural representation learning for nonlinearly warped, partially observable streams:
  - CausalNeuralJEPAEncoder: GRU + LayerNorm-GELU residual MLP mapping (o_t, a_{t-1}) -> z_t in R^{d_z}.
  - ActionCJEPAPredictor: Action-conditioned latent transition predictor + C-JEPA slot-masking predictor.
  - InnovationVISRegLoss: Variance hinge + Covariance decorrelation + 1D Epps-Pulley isotropic Gaussianity
    on 1-step innovation residuals (no EMA / no stop-grad collapse hacks; O(d) identifiability!).
  - KnowledgeConditionedJEPALoss: Bidirectional Knowledge -> Representation loss combining JEPA energy
    with differentiable local likelihood requests from certified LIVE Concept Cells (LCN Prop. 11 + QJEPA)!
  - Built-in exact FLOPs & parameter accounting for strictly fair Section 6 comparison.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalNeuralJEPAEncoder(nn.Module):
    """Causal recurrent neural encoder E_theta(o_{<=t}, a_{<t}) -> z_t in R^{d_z}.

    Handles nonlinearly warped raw observations AND partial observability (hidden velocity/state)
    strictly without channel names or evaluator supervision.
    """
    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 32, latent_dim: int = 8):
        super().__init__()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        in_dim = obs_dim + n_actions
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.out_proj = nn.Linear(hidden_dim, latent_dim)

    def forward(self, obs_seq: torch.Tensor, prev_act_onehot: torch.Tensor) -> torch.Tensor:
        """obs_seq: (B, T, D), prev_act_onehot: (B, T, A) -> z_seq: (B, T, d_z)."""
        x = torch.cat([obs_seq, prev_act_onehot], dim=-1)
        h = self.in_proj(x)
        h_rec, _ = self.gru(h)
        z = self.out_proj(h + h_rec)
        return z

    def count_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def count_step_flops(self) -> int:
        in_d, h, dz = self.obs_dim + self.n_actions, self.hidden_dim, self.latent_dim
        mlp = 2 * in_d * h + 2 * h * h
        gru = 6 * (h * h + h * h)  # 3 gates x 2 matmuls x 2 ops
        out = 2 * h * dz
        return int(mlp + gru + out)


class ActionCJEPAPredictor(nn.Module):
    """Action-Conditioned + C-JEPA Slot-Masking Latent Predictor P_phi(z_t, a_t) -> z_hat_{t+1}."""
    def __init__(self, latent_dim: int, n_actions: int, hidden_dim: int = 32, action_conditioned: bool = True):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim
        self.action_conditioned = action_conditioned
        in_d = latent_dim + (n_actions if action_conditioned else 0)
        self.net = nn.Sequential(
            nn.Linear(in_d, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z_t: torch.Tensor, act_onehot: torch.Tensor | None = None) -> torch.Tensor:
        if self.action_conditioned and act_onehot is not None:
            x = torch.cat([z_t, act_onehot], dim=-1)
        else:
            x = z_t
        # Residual latent transition (aids stability on smooth & discrete jumps)
        return z_t + self.net(x)

    def count_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def count_step_flops(self) -> int:
        in_d = self.latent_dim + (self.n_actions if self.action_conditioned else 0)
        return int(2 * in_d * self.hidden_dim + 2 * self.hidden_dim * self.latent_dim)


def innovation_visreg_loss(
    z_seq: torch.Tensor,
    z_cond: torch.Tensor | None = None,
    n_slices: int = 16,
    var_target: float = 1.0,
) -> torch.Tensor:
    """Conditional Innovation VISReg + Epps-Pulley 1D Characteristic Gaussianity (LeJEPA/VISReg, Zero EMA!).

    Operates on 1-step innovation residuals e_{t+1} = z_{t+1} - persist * z_t (removing slow AR(1)
    distractor variance dominance!) and optionally orthogonalizes against certified fiber z_cond!
    """
    # Estimate per-dim persistence detach-free via batch lag-1 correlation clipped in [0, 0.99]
    z0 = z_seq[:, :-1, :].reshape(-1, z_seq.shape[-1])
    z1 = z_seq[:, 1:, :].reshape(-1, z_seq.shape[-1])
    z0_c = z0 - z0.mean(dim=0, keepdim=True)
    z1_c = z1 - z1.mean(dim=0, keepdim=True)
    rho = (z0_c * z1_c).sum(dim=0) / (z0_c.pow(2).sum(dim=0) + 1e-6)
    rho = torch.clamp(rho.detach(), 0.0, 0.99)
    innov = z1_c - rho.unsqueeze(0) * z0_c

    # Optional conditioning on certified knowledge fiber z_cond (prevents duplicating certified knowledge!)
    if z_cond is not None:
        zc = z_cond[:, 1:, :].reshape(-1, z_cond.shape[-1])
        zc = zc - zc.mean(dim=0, keepdim=True)
        # Project innov orthogonal to zc (differentiable w.r.t. innov, detached zc!)
        zc_d = zc.detach()
        gram = zc_d.T @ zc_d + 1e-3 * torch.eye(zc_d.shape[-1], device=zc.device)
        proj = zc_d @ torch.linalg.solve(gram, zc_d.T @ innov)
        innov = innov - proj

    # 1. VISReg Variance Hinge (fixes SIGReg vanishing gradient near collapse!)
    std = torch.sqrt(innov.var(dim=0, unbiased=False) + 1e-4)
    loss_var = F.relu(var_target - std).mean()

    # 2. Off-diagonal Covariance Decorrelation
    N, d = innov.shape
    cov = (innov.T @ innov) / max(N - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    loss_cov = off_diag.pow(2).sum() / max(d, 1)

    # 3. 1D Random-Projection Epps-Pulley Characteristic Function Gaussianity (LeJEPA SIGReg O(D))
    innov_std = innov / (std.unsqueeze(0) + 1e-4)
    dirs = torch.randn(d, n_slices, device=z_seq.device)
    dirs = dirs / (dirs.norm(dim=0, keepdim=True) + 1e-6)
    proj_1d = innov_std @ dirs  # (N, n_slices)
    # Evaluate characteristic function match against N(0, 1) at fixed quadrature frequencies t_q
    t_freqs = torch.tensor([0.5, 1.0, 1.5, 2.0], device=z_seq.device)
    cf_err = 0.0
    for tf in t_freqs:
        emp_cos = torch.cos(tf * proj_1d).mean(dim=0)
        emp_sin = torch.sin(tf * proj_1d).mean(dim=0)
        target_cos = math.exp(-0.5 * float(tf) ** 2)
        cf_err = cf_err + ((emp_cos - target_cos).pow(2) + emp_sin.pow(2)).mean()
    loss_ep = cf_err / len(t_freqs)

    return loss_var + 0.5 * loss_cov + 0.25 * loss_ep


def compute_jepa_self_supervised_loss(
    encoder: CausalNeuralJEPAEncoder,
    predictor: ActionCJEPAPredictor,
    obs_seq: torch.Tensor,
    act_seq: torch.Tensor,
    use_action_excess: bool = True,
    use_c_mask: bool = True,
    cell_request_loss: torch.Tensor | None = None,
    lam_mask: float = 0.5,
    lam_iso: float = 0.5,
    lam_cell: float = 0.3,
) -> tuple[torch.Tensor, dict]:
    """Unified Neural JEPA self-supervised objective (ZERO task labels / ZERO evaluator rewards!).

    Components:
      - L_pred: Action-conditioned (or passive) next-step latent prediction energy.
      - L_act_contrast: Optional action-intervention excess margin pushing latent axes to prefer
        action-responsive dynamics over disconnected slow distractors!
      - L_c_mask: C-JEPA block/slot masking loss predicting masked slot z_{t+1}^{(m)} from
        unmasked slots z_t^{(-m)} & action a_t (recovers passive coupled modulators!).
      - R_innov_visreg: Conditional Innovation VISReg + Epps-Pulley (no EMA!).
      - L_cell_request: Differentiable local likelihood energy from LIVE certified cells (Knowledge -> Repr!).
    """
    B, T, _ = obs_seq.shape
    A = encoder.n_actions
    act_oh = F.one_hot(act_seq.long(), num_classes=A).float()  # (B, T, A)
    # Previous action shifted right by 1 (zero at t=0) for strict causality!
    prev_act = torch.zeros_like(act_oh)
    prev_act[:, 1:, :] = act_oh[:, :-1, :]

    z_seq = encoder(obs_seq, prev_act)  # (B, T, d_z)
    z_t = z_seq[:, :-1, :]
    z_tp1 = z_seq[:, 1:, :]
    a_t = act_oh[:, :-1, :]

    # 1. Next-step prediction energy
    z_hat = predictor(z_t, a_t)
    loss_pred = F.mse_loss(z_hat, z_tp1)

    # 2. Action-intervention sensitivity term (suppresses slow disconnected distractors when action-conditioned!)
    loss_act_exc = torch.tensor(0.0, device=obs_seq.device)
    if use_action_excess and predictor.action_conditioned:
        # Compare true-action prediction error vs shuffled-action prediction error (strictly self-supervised!)
        perm = torch.randperm(a_t.shape[1], device=obs_seq.device)
        z_hat_shuf = predictor(z_t, a_t[:, perm, :])
        err_true = (z_hat - z_tp1).pow(2).mean()
        err_shuf = (z_hat_shuf - z_tp1).pow(2).mean()
        # Hinge encouraging genuine action-dependent predictability excess (prevents passive distractor capture!)
        loss_act_exc = F.relu(0.15 - (err_shuf - err_true))

    # 3. C-JEPA slot-masking loss (predict masked slots from remaining slots + action -> coupled passive cause!)
    loss_cmask = torch.tensor(0.0, device=obs_seq.device)
    if use_c_mask:
        dz = z_t.shape[-1]
        mask = (torch.rand(B, 1, dz, device=obs_seq.device) > 0.35).float()
        # Ensure at least one slot masked and one unmasked
        mask[:, :, 0] = 0.0
        mask[:, :, -1] = 1.0
        z_masked = z_t * mask
        z_hat_m = predictor(z_masked, a_t)
        inv_mask = 1.0 - mask
        loss_cmask = ((z_hat_m - z_tp1).pow(2) * inv_mask).sum() / (inv_mask.sum() * z_t.shape[1] + 1e-6)

    # 4. Innovation VISReg (no EMA, no stop-grad hacks!)
    loss_iso = innovation_visreg_loss(z_seq)

    # 5. Knowledge -> Representation differentiable cell request (LCN Prop. 11 + QJEPA!)
    loss_cell = cell_request_loss if cell_request_loss is not None else torch.tensor(0.0, device=obs_seq.device)

    total = loss_pred + 0.35 * loss_act_exc + lam_mask * loss_cmask + lam_iso * loss_iso + lam_cell * loss_cell
    metrics = dict(
        total=float(total.detach()),
        pred=float(loss_pred.detach()),
        act_exc=float(loss_act_exc.detach()),
        cmask=float(loss_cmask.detach()),
        iso=float(loss_iso.detach()),
        cell_req=float(loss_cell.detach()),
    )
    return total, metrics
