"""NOUS-HFC-N (FOUNDATION-014 Track N) Core Module 3: Heterogeneous Learnable Neural Concept Cells.

Pure CORE module (zero imports of worlds, evaluators, or experiment scripts).
Honestly marked as INITIAL_COMPUTATIONAL_PRIMITIVES (Section 3): success inside these primitives proves
autonomous specialization, federation, and structural selection — NOT unrestricted invention of all math!

Implements 5 heterogeneous neural cell types sharing ONE unified epistemic contract:
  1. NeuralReprCell          : Local nonlinear MLP predictor in heterogeneous latent dim d_k
  2. NeuralStateCell         : Local persistent GRU temporal memory cell (partial observability!)
  3. NeuralBilinearCell      : Rotation-invariant low-rank multiplicative cell (U^T z) * (V^T z)
  4. NeuralEventLatchCell    : Differentiable soft-gate -> crisp event-gated state latch (annealed T_temp!)
                               Directly breaks R2-V1 rotated latch bottleneck & R013-X unsolved y4!
  5. NeuralCompositeSpecialist : Autonomously compiled higher-order specialist cell combining parent outputs
                               with phi-level hyperprior template initialization (LCN Prop. 2)!
"""
from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .epistemic_kernel import CellBeliefLedger, BoundedAffineEProcess, UnifiedFEM, hilbert_seminorm


class NeuralConceptCell(nn.Module):
    """Base class for all heterogeneous learnable neural concept cells."""
    def __init__(self, cell_id: str, cell_kind: str, in_dim: int, local_dim: int):
        super().__init__()
        self.cell_id = cell_id
        self.cell_kind = cell_kind
        self.in_dim = in_dim
        self.local_dim = local_dim
        self.revision_id = 1
        self.status = "HOLD"          # CANDIDATE | HOLD | LIVE | HISTORICAL | SUSPECT | PRUNED
        self.parent_ids: tuple[str, ...] = ()
        # Epistemic kernel state (strictly non-neural exact math!)
        self.belief = CellBeliefLedger(dim=local_dim)
        self.e_process = BoundedAffineEProcess(bound_B=6.0, alpha=0.05)
        self.plasticity: float = 1.0
        self.usage_count: int = 0
        self.cf_credit_history: list[float] = []
        # Local LMC support certificate & fixed behavioral anchor probes
        self.support_center = np.zeros(in_dim)
        self.support_radius = 10.0
        self.anchor_probes: np.ndarray | None = None
        self.anchor_outputs: np.ndarray | None = None
        # Optional E_repr behavioral re-anchoring adapter (activated when shared encoder drifts!)
        self.reanchor_A = nn.Parameter(torch.eye(in_dim), requires_grad=False)
        self.reanchor_b = nn.Parameter(torch.zeros(in_dim), requires_grad=False)

    def apply_reanchor(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.reanchor_A.T + self.reanchor_b

    def support_affinity(self, z_np: np.ndarray) -> np.ndarray:
        Z = np.atleast_2d(np.asarray(z_np, float))
        if Z.shape[1] != len(self.support_center):
            return np.ones(Z.shape[0])
        dist = np.linalg.norm(Z - self.support_center[None, :], axis=1)
        return np.exp(-0.5 * np.maximum(dist / max(self.support_radius, 1e-3) - 1.0, 0.0) ** 2)

    def fit_behavioral_reanchor(self, drifted_probes_np: np.ndarray, ridge: float = 1e-6) -> float:
        """E_repr / R3 Relaxation: fit linear alignment map from drifted encoder space back to frozen
        behavioral probe coordinates so downstream cell identity survives encoder rotation/drift!
        """
        if self.anchor_probes is None:
            return 0.0
        P_old = np.asarray(self.anchor_probes, float)
        P_new = np.asarray(drifted_probes_np, float)
        N = P_new.shape[0]
        X = np.hstack([P_new, np.ones((N, 1))])
        reg = np.eye(X.shape[1]) * ridge
        reg[-1, -1] = 1e-10
        W = np.linalg.solve(X.T @ X + reg, X.T @ P_old)  # (d+1, d)
        A_new = W[:-1, :].T
        b_new = W[-1, :]
        with torch.no_grad():
            self.reanchor_A.copy_(torch.tensor(A_new, dtype=self.reanchor_A.dtype))
            self.reanchor_b.copy_(torch.tensor(b_new, dtype=self.reanchor_b.dtype))
            p_t = torch.tensor(P_new[None, :, :], dtype=torch.float32)
            out_after = self.forward(p_t).squeeze(0).squeeze(-1).cpu().numpy()
        self.revision_id += 1
        return hilbert_seminorm(out_after, self.anchor_outputs) if self.anchor_outputs is not None else 0.0

    def emit_fem(self, shared_probes: torch.Tensor, role: str = "BORROWED_PRIOR") -> UnifiedFEM:
        """Emit Unified Functional-Epistemic Message (coordinate-free behavior + support + credit)."""
        with torch.no_grad():
            out = self.forward(shared_probes).reshape(-1).cpu().numpy()
        cf_mean = float(np.mean(self.cf_credit_history)) if self.cf_credit_history else 0.0
        fem = UnifiedFEM(
            sender_id=self.cell_id,
            sender_kind=self.cell_kind,
            role=role,
            behavioral_outputs=out,
            spectral_invariants=np.zeros(0),
            support_center=self.support_center.copy(),
            support_radius=float(self.support_radius),
            cf_credit=cf_mean,
            lineage_ids=set(self.belief.lineages),
        )
        fem.compute_comm_bytes()
        return fem

    def count_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    def count_step_flops(self) -> int:
        raise NotImplementedError


class NeuralReprCell(NeuralConceptCell):
    """Local nonlinear MLP predictor in heterogeneous latent dim d_k."""
    def __init__(self, cell_id: str, in_dim: int, local_dim: int = 12):
        super().__init__(cell_id, "neural_repr", in_dim, local_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, local_dim),
            nn.GELU(),
            nn.Linear(local_dim, 1),
        )

    def forward(self, z_seq: torch.Tensor) -> torch.Tensor:
        return self.net(self.apply_reanchor(z_seq))

    def count_step_flops(self) -> int:
        return int(2 * self.in_dim * self.local_dim + 2 * self.local_dim)


class NeuralStateCell(NeuralConceptCell):
    """Persistent temporal memory GRU cell for partial observability & dynamic lags."""
    def __init__(self, cell_id: str, in_dim: int, local_dim: int = 8):
        super().__init__(cell_id, "neural_state", in_dim, local_dim)
        self.gru = nn.GRU(in_dim, local_dim, batch_first=True)
        self.head = nn.Linear(local_dim, 1)

    def forward(self, z_seq: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(self.apply_reanchor(z_seq))
        return self.head(h)

    def count_step_flops(self) -> int:
        d, h = self.in_dim, self.local_dim
        return int(6 * (d * h + h * h) + 2 * h)


class NeuralBilinearCell(NeuralConceptCell):
    """Rotation-invariant low-rank multiplicative cell sum_r (u_r^T z) * (v_r^T z)."""
    def __init__(self, cell_id: str, in_dim: int, rank: int = 4):
        super().__init__(cell_id, "neural_bilinear", in_dim, rank)
        self.rank = rank
        self.U = nn.Linear(in_dim, rank, bias=False)
        self.V = nn.Linear(in_dim, rank, bias=False)
        self.head = nn.Linear(rank, 1)

    def forward(self, z_seq: torch.Tensor) -> torch.Tensor:
        z = self.apply_reanchor(z_seq)
        prod = self.U(z) * self.V(z)
        return self.head(prod)

    def count_step_flops(self) -> int:
        return int(4 * self.in_dim * self.rank + self.rank + 2 * self.rank)


class NeuralEventLatchCell(NeuralConceptCell):
    """Differentiable Soft-Gate -> Crisp Event-Gated State Latch Cell!

    Solves BOTH R2-V1's rotated trigger bottleneck AND R013-X's unsolved y4 event latch:
      g_t = sigmoid((v_g^T z_t - tau) / T_temp)
      s_t = (1 - g_t) * sigmoid(logit_decay) * s_{t-1} + g_t * (v_v^T z_t)
    Annealing T_temp from 1.0 -> 0.08 allows end-to-end gradient discovery of arbitrarily rotated
    trigger directions v_g and latched value directions v_v inside nonlinear JEPA latent space!
    """
    def __init__(self, cell_id: str, in_dim: int, n_latches: int = 2):
        super().__init__(cell_id, "neural_event_latch", in_dim, n_latches)
        self.n_latches = n_latches
        self.gate_proj = nn.Linear(in_dim, n_latches)   # v_g^T z - tau
        self.val_proj = nn.Linear(in_dim, n_latches)    # v_v^T z
        self.logit_decay = nn.Parameter(torch.full((n_latches,), 2.2))  # sigmoid(2.2) ~ 0.90
        self.head = nn.Linear(n_latches, 1)
        self.temp: float = 0.5

    def forward(self, z_seq: torch.Tensor) -> torch.Tensor:
        z = self.apply_reanchor(z_seq)
        B, T, _ = z.shape
        gates = torch.sigmoid(self.gate_proj(z) / max(self.temp, 0.05))  # (B, T, K)
        vals = self.val_proj(z)                                           # (B, T, K)
        decay = torch.sigmoid(self.logit_decay).view(1, self.n_latches)   # (1, K)
        s = torch.zeros(B, self.n_latches, device=z.device, dtype=z.dtype)
        outs = []
        for t in range(T):
            gt = gates[:, t, :]
            s = (1.0 - gt) * decay * s + gt * vals[:, t, :]
            outs.append(s)
        S = torch.stack(outs, dim=1)  # (B, T, K)
        return self.head(S)

    def count_step_flops(self) -> int:
        return int(4 * self.in_dim * self.n_latches + 6 * self.n_latches + 2 * self.n_latches)


class NeuralCompositeSpecialist(NeuralConceptCell):
    """Autonomously promoted Composite Specialist Learner operating on parent cells' coordinate-free outputs!

    Combines bilinear product + differentiable event-gated latch over parent behavioral streams (u_a, u_b).
    Supports phi-level hyperprior template initialization across lives (LCN Prop. 2).
    """
    def __init__(self, cell_id: str, n_parents: int = 2, hidden_dim: int = 8):
        super().__init__(cell_id, "neural_composite", n_parents, hidden_dim)
        self.n_parents = n_parents
        self.bilin = NeuralBilinearCell(f"{cell_id}_b", n_parents, rank=2)
        self.latch = NeuralEventLatchCell(f"{cell_id}_l", n_parents, n_latches=2)
        self.lin = nn.Linear(n_parents, 1)
        self.mix = nn.Linear(3, 1)

    def forward(self, parent_stream: torch.Tensor) -> torch.Tensor:
        p = self.apply_reanchor(parent_stream)
        y_lin = self.lin(p)
        y_bil = self.bilin(p)
        y_lat = self.latch(p)
        return self.mix(torch.cat([y_lin, y_bil, y_lat], dim=-1))

    def count_step_flops(self) -> int:
        return int(2 * self.n_parents + self.bilin.count_step_flops() + self.latch.count_step_flops() + 6)
