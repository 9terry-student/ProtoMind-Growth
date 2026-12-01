"""NOUS-HFC-N (FOUNDATION-014 Track N) Core Module 5: Fair 7-Arm Neural Systems & Governance Lock.

Pure CORE module (zero imports of worlds, evaluators, or experiment scripts).
Implements ALL 7 fair nonlinear + persistent-state PyTorch architectures with exact FLOPs, parameter,
memory, and communication accounting (Section 3 & Section 6):
  - Arm-0 (Fresh-GRU-MLP)            : Nonlinear MLP + GRU persistent-state baseline on raw (o_t, a_{t-1})
  - Arm-1 (Passive-JEPA-VISReg)      : Neural JEPA (passive, no action excess/C-mask) + GRU-MLP readout
  - Arm-2 (Action-C-JEPA)            : Neural Action-C-JEPA + Innovation VISReg + GRU-MLP readout
  - Arm-3 (Compute-Matched-NeuralMoE): Tier-1 Action-C-JEPA + K=4 nonlinear GRU-MLP experts + top-2 router
                                       (explicitly matched in active inference FLOPs to Arm-6!)
  - Arm-4 (QJEPA-2Fiber-Neural)      : Rev 1 monolithic 2-fiber (z^K + z^free) gated neural predictor
  - Arm-5 (Naive-Neural-FL)          : Heterogeneous neural cells with naive FedProto/FedDF (no 3-stage barrier)
  - Arm-6 (NOUS-HFC-N-Full)          : Two-Tier Multi-Space JEPA + Heterogeneous Neural Concept Cells
                                       (Repr, State, Bilinear, Annealed Event-Latch, Composite Specialist)
                                       + Unified FEM (HFC+LCN) + Phi-Level Templates + 6-Edge/R1..R6 DAG!

CRITICAL GOVERNANCE GUARD (Section 8):
  `execute_gradient_step()` HARD-RAISES `PermissionError` unless `allow_gradient_execution=True` is
  explicitly passed AFTER explicit user approval! Zero `optimizer.step()` calls occur in pre-approval mode.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from .neural_jepa import (
    CausalNeuralJEPAEncoder,
    ActionCJEPAPredictor,
    compute_jepa_self_supervised_loss,
)
from .neural_cells import (
    NeuralConceptCell,
    NeuralReprCell,
    NeuralStateCell,
    NeuralBilinearCell,
    NeuralEventLatchCell,
    NeuralCompositeSpecialist,
)
from .federation_and_falsification import PhiTemplateBank, DistributedRelaxationDAG


def guard_gradient_approval(allow_gradient_execution: bool) -> None:
    """Hard governance firewall enforcing Section 8 (zero optimizer.step before explicit user approval!)."""
    if not allow_gradient_execution:
        raise PermissionError(
            "FOUNDATION-014 Track N Section 8 Governance Lock: optimizer.step() is FORBIDDEN "
            "prior to explicit user approval of GRADIENT_PROPOSAL_F014_TRACK_N.json!"
        )


def execute_gradient_step(
    loss: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    allow_gradient_execution: bool = False,
    clip_norm: float = 2.0,
    params=None,
) -> float:
    """Audited single gradient step wrapper guarded by Section 8 permission firewall."""
    guard_gradient_approval(allow_gradient_execution)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if params is not None:
        torch.nn.utils.clip_grad_norm_(params, clip_norm)
    optimizer.step()
    return float(loss.detach())


class _NonlinearGRUHead(nn.Module):
    """Fair nonlinear + persistent-state readout head given to Fresh, JEPA, and MoE baselines (Section 6)."""
    def __init__(self, in_dim: int, hidden_dim: int = 16):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.pre = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.GELU())
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pre(x)
        hr, _ = self.gru(h)
        return self.out(h + hr)

    def count_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def count_step_flops(self) -> int:
        d, h = self.in_dim, self.hidden_dim
        return int(2 * d * h + 6 * (h * h + h * h) + 2 * h)


class Arm0_FreshGRUMLP(nn.Module):
    """Arm-0: Fair nonlinear + persistent-state baseline operating directly on raw (o_t, a_{t-1})."""
    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 36):
        super().__init__()
        self.obs_dim, self.n_actions, self.hidden_dim = obs_dim, n_actions, hidden_dim
        self.in_proj = nn.Sequential(
            nn.Linear(obs_dim + n_actions, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, 1))

    def forward(self, obs_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        act_oh = F.one_hot(act_seq.long(), num_classes=self.n_actions).float()
        prev_a = torch.zeros_like(act_oh)
        prev_a[:, 1:, :] = act_oh[:, :-1, :]
        h = self.in_proj(torch.cat([obs_seq, prev_a], dim=-1))
        hr, _ = self.gru(h)
        return self.head(h + hr)

    def count_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def count_step_flops(self) -> int:
        d, h = self.obs_dim + self.n_actions, self.hidden_dim
        return int(2 * d * h + 6 * (h * h + h * h) + 2 * h * (h // 2) + 2 * (h // 2))


class Arm1_PassiveJEPAVISReg(nn.Module):
    """Arm-1: Action-free Passive Neural JEPA + VISReg + nonlinear GRU-MLP readout."""
    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 32, latent_dim: int = 8):
        super().__init__()
        self.n_actions = n_actions
        self.encoder = CausalNeuralJEPAEncoder(obs_dim, n_actions, hidden_dim, latent_dim)
        self.predictor = ActionCJEPAPredictor(latent_dim, n_actions, hidden_dim, action_conditioned=False)
        self.readout = _NonlinearGRUHead(latent_dim, hidden_dim=16)

    def encode(self, obs_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        act_oh = F.one_hot(act_seq.long(), num_classes=self.n_actions).float()
        prev_a = torch.zeros_like(act_oh)
        prev_a[:, 1:, :] = act_oh[:, :-1, :]
        return self.encoder(obs_seq, prev_a)

    def forward(self, obs_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        return self.readout(self.encode(obs_seq, act_seq))

    def jepa_loss(self, obs_seq: torch.Tensor, act_seq: torch.Tensor):
        return compute_jepa_self_supervised_loss(
            self.encoder, self.predictor, obs_seq, act_seq, use_action_excess=False, use_c_mask=False
        )

    def count_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def count_step_flops(self) -> int:
        return int(self.encoder.count_step_flops() + self.readout.count_step_flops())


class Arm2_ActionCJEPA(nn.Module):
    """Arm-2: Monolithic Reconstructed Action-C-JEPA + Innovation VISReg + fair nonlinear GRU-MLP readout."""
    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 32, latent_dim: int = 8):
        super().__init__()
        self.n_actions = n_actions
        self.encoder = CausalNeuralJEPAEncoder(obs_dim, n_actions, hidden_dim, latent_dim)
        self.predictor = ActionCJEPAPredictor(latent_dim, n_actions, hidden_dim, action_conditioned=True)
        self.readout = _NonlinearGRUHead(latent_dim, hidden_dim=16)

    def encode(self, obs_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        act_oh = F.one_hot(act_seq.long(), num_classes=self.n_actions).float()
        prev_a = torch.zeros_like(act_oh)
        prev_a[:, 1:, :] = act_oh[:, :-1, :]
        return self.encoder(obs_seq, prev_a)

    def forward(self, obs_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        return self.readout(self.encode(obs_seq, act_seq))

    def jepa_loss(self, obs_seq: torch.Tensor, act_seq: torch.Tensor):
        return compute_jepa_self_supervised_loss(
            self.encoder, self.predictor, obs_seq, act_seq, use_action_excess=True, use_c_mask=True
        )

    def count_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def count_step_flops(self) -> int:
        return int(self.encoder.count_step_flops() + self.readout.count_step_flops())


class Arm3_ComputeMatchedNeuralMoE(nn.Module):
    """Arm-3: Fair Compute-Matched Fixed Neural MoE (K=4 nonlinear GRU-MLP experts + global top-2 router).

    Explicitly sized so active inference FLOPs/step matches Arm-6 (NOUS-HFC-N) on identical Tier-1 JEPA!
    """
    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 32, latent_dim: int = 8, n_experts: int = 4, top_k: int = 2, expert_hidden: int = 8):
        super().__init__()
        self.n_actions = n_actions
        self.n_experts = n_experts
        self.top_k = top_k
        self.latent_dim = latent_dim
        self.encoder = CausalNeuralJEPAEncoder(obs_dim, n_actions, hidden_dim, latent_dim)
        self.predictor = ActionCJEPAPredictor(latent_dim, n_actions, hidden_dim, action_conditioned=True)
        self.router = nn.Linear(latent_dim, n_experts)
        self.experts = nn.ModuleList([_NonlinearGRUHead(latent_dim, hidden_dim=expert_hidden) for _ in range(n_experts)])

    def encode(self, obs_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        act_oh = F.one_hot(act_seq.long(), num_classes=self.n_actions).float()
        prev_a = torch.zeros_like(act_oh)
        prev_a[:, 1:, :] = act_oh[:, :-1, :]
        return self.encoder(obs_seq, prev_a)

    def forward(self, obs_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        z = self.encode(obs_seq, act_seq)  # (B, T, d_z)
        logits = self.router(z)            # (B, T, K)
        topk_vals, topk_idx = torch.topk(logits, k=self.top_k, dim=-1)
        weights = F.softmax(topk_vals, dim=-1)  # (B, T, top_k)
        # Evaluate expert outputs and combine via sparse top-k gates
        all_outs = torch.stack([exp(z) for exp in self.experts], dim=-2)  # (B, T, K, 1)
        gather_idx = topk_idx.unsqueeze(-1)                               # (B, T, top_k, 1)
        sel_outs = torch.gather(all_outs, dim=-2, index=gather_idx).squeeze(-1)  # (B, T, top_k)
        return (sel_outs * weights).sum(dim=-1, keepdim=True)

    def jepa_loss(self, obs_seq: torch.Tensor, act_seq: torch.Tensor):
        return compute_jepa_self_supervised_loss(
            self.encoder, self.predictor, obs_seq, act_seq, use_action_excess=True, use_c_mask=True
        )

    def count_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def count_step_flops(self) -> int:
        """Theoretical sparse active FLOPs/step (top_k experts only)."""
        router_f = 2 * self.latent_dim * self.n_experts
        active_exp_f = self.top_k * self.experts[0].count_step_flops()
        return int(self.encoder.count_step_flops() + router_f + active_exp_f)

    def count_executed_step_flops(self) -> int:
        """ACTUAL executed dense FLOPs/step in current PyTorch forward (evaluates all K experts then gathers top-k)."""
        router_f = 2 * self.latent_dim * self.n_experts
        all_exp_f = self.n_experts * self.experts[0].count_step_flops()
        return int(self.encoder.count_step_flops() + router_f + all_exp_f)


class Arm4_QJEPA2Fiber(nn.Module):
    """Arm-4: Rev 1 Monolithic NOUS-QJEPA (2-fiber z = [z^K, z^free] + knowledge-gated residual predictor)."""
    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 32, d_k: int = 4, d_free: int = 4):
        super().__init__()
        self.n_actions = n_actions
        self.d_k, self.d_free = d_k, d_free
        self.encoder = CausalNeuralJEPAEncoder(obs_dim, n_actions, hidden_dim, d_k + d_free)
        self.predictor = ActionCJEPAPredictor(d_k + d_free, n_actions, hidden_dim, action_conditioned=True)
        # Knowledge-gated factored readout: F_K(z^K) + G_K(z^K) * P_free(z^free)
        self.F_K = _NonlinearGRUHead(d_k, hidden_dim=12)
        self.G_K = nn.Sequential(nn.Linear(d_k, 8), nn.GELU(), nn.Linear(8, 1), nn.Sigmoid())
        self.P_free = _NonlinearGRUHead(d_free, hidden_dim=12)

    def encode(self, obs_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        act_oh = F.one_hot(act_seq.long(), num_classes=self.n_actions).float()
        prev_a = torch.zeros_like(act_oh)
        prev_a[:, 1:, :] = act_oh[:, :-1, :]
        return self.encoder(obs_seq, prev_a)

    def forward(self, obs_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        z = self.encode(obs_seq, act_seq)
        z_k, z_f = z[..., : self.d_k], z[..., self.d_k :]
        return self.F_K(z_k) + self.G_K(z_k) * self.P_free(z_f)

    def jepa_loss(self, obs_seq: torch.Tensor, act_seq: torch.Tensor):
        return compute_jepa_self_supervised_loss(
            self.encoder, self.predictor, obs_seq, act_seq, use_action_excess=True, use_c_mask=True
        )

    def count_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def count_step_flops(self) -> int:
        gk_f = 2 * self.d_k * 8 + 16
        return int(self.encoder.count_step_flops() + self.F_K.count_step_flops() + gk_f + self.P_free.count_step_flops())


class Arm5_NaiveNeuralFL(nn.Module):
    """Arm-5: Heterogeneous neural cells exchanging via uncalibrated FedDF/average (no 3-stage barrier)."""
    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 32, latent_dim: int = 8):
        super().__init__()
        self.n_actions = n_actions
        self.encoder = CausalNeuralJEPAEncoder(obs_dim, n_actions, hidden_dim, latent_dim)
        self.predictor = ActionCJEPAPredictor(latent_dim, n_actions, hidden_dim, action_conditioned=True)
        self.cells = nn.ModuleList([
            NeuralReprCell("nfl_repr", latent_dim, local_dim=12),
            NeuralStateCell("nfl_state", latent_dim, local_dim=8),
            NeuralBilinearCell("nfl_bilin", latent_dim, rank=4),
        ])

    def encode(self, obs_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        act_oh = F.one_hot(act_seq.long(), num_classes=self.n_actions).float()
        prev_a = torch.zeros_like(act_oh)
        prev_a[:, 1:, :] = act_oh[:, :-1, :]
        return self.encoder(obs_seq, prev_a)

    def forward(self, obs_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        z = self.encode(obs_seq, act_seq)
        # Naive uncalibrated average across heterogeneous cells (vulnerable to poisoned/OOD cells!)
        return torch.stack([c(z) for c in self.cells], dim=0).mean(dim=0)

    def jepa_loss(self, obs_seq: torch.Tensor, act_seq: torch.Tensor):
        return compute_jepa_self_supervised_loss(
            self.encoder, self.predictor, obs_seq, act_seq, use_action_excess=True, use_c_mask=True
        )

    def count_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def count_step_flops(self) -> int:
        return int(self.encoder.count_step_flops() + sum(c.count_step_flops() for c in self.cells))


class Arm6_NOUSHFCN(nn.Module):
    """Arm-6: Full Neural NOUS-HFC-N (Two-Tier Multi-Space JEPA + Heterogeneous Learnable Concept Cells
    + Unified FEM Federation + Knowledge-to-Representation Request + Amortized-MDL Growth + 6-Edge/R1..R6 DAG).
    """
    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 32, latent_dim: int = 8):
        super().__init__()
        self.n_actions = n_actions
        self.latent_dim = latent_dim
        self.encoder = CausalNeuralJEPAEncoder(obs_dim, n_actions, hidden_dim, latent_dim)
        self.predictor = ActionCJEPAPredictor(latent_dim, n_actions, hidden_dim, action_conditioned=True)
        # Dynamic heterogeneous Concept Cell registry (starts minimal; grows under Amortized-MDL!)
        self.cells = nn.ModuleDict({
            "cell_repr_0": NeuralReprCell("cell_repr_0", latent_dim, local_dim=12),
            "cell_state_0": NeuralStateCell("cell_state_0", latent_dim, local_dim=8),
            "cell_bilin_0": NeuralBilinearCell("cell_bilin_0", latent_dim, rank=4),
            "cell_latch_0": NeuralEventLatchCell("cell_latch_0", latent_dim, n_latches=2),
        })
        # Initial statuses: only primordial repr cell LIVE; heterogeneous specialists start HOLD until Amortized-MDL promotes!
        self.cells["cell_repr_0"].status = "LIVE"
        self.cells["cell_state_0"].status = "HOLD"
        self.cells["cell_bilin_0"].status = "HOLD"
        self.cells["cell_latch_0"].status = "HOLD"

        self.cell_weights = nn.ParameterDict({cid: nn.Parameter(torch.tensor(1.0)) for cid in self.cells})
        self.bias = nn.Parameter(torch.tensor(0.0))
        self.template_bank = PhiTemplateBank()
        self.falsif_dag = DistributedRelaxationDAG()
        for cid, c in self.cells.items():
            self.falsif_dag.add_node(cid, status=c.status)

    def live_cell_ids(self) -> list[str]:
        return [cid for cid, c in self.cells.items() if c.status == "LIVE"]

    def promote_cell(self, cid: str) -> None:
        self.cells[cid].status = "LIVE"
        self.falsif_dag.nodes[cid]["status"] = "LIVE"

    def archive_cell(self, cid: str) -> None:
        self.cells[cid].status = "HISTORICAL"
        self.falsif_dag.nodes[cid]["status"] = "HISTORICAL"

    def encode(self, obs_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        act_oh = F.one_hot(act_seq.long(), num_classes=self.n_actions).float()
        prev_a = torch.zeros_like(act_oh)
        prev_a[:, 1:, :] = act_oh[:, :-1, :]
        return self.encoder(obs_seq, prev_a)

    def forward(self, obs_seq: torch.Tensor, act_seq: torch.Tensor, include_hold: bool = False) -> torch.Tensor:
        z = self.encode(obs_seq, act_seq)
        active_ids = [
            cid for cid, c in self.cells.items()
            if c.status == "LIVE" or (include_hold and c.status == "HOLD")
        ]
        if not active_ids:
            return torch.zeros(obs_seq.shape[0], obs_seq.shape[1], 1, device=obs_seq.device)
        out = self.bias
        for cid in active_ids:
            out = out + self.cell_weights[cid] * self.cells[cid](z)
        return out

    def jepa_loss_with_cell_request(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        aux_cell_energy: torch.Tensor | None = None,
    ):
        """Bidirectional Knowledge -> Representation JEPA loss (LCN Prop. 11 + QJEPA)."""
        return compute_jepa_self_supervised_loss(
            self.encoder,
            self.predictor,
            obs_seq,
            act_seq,
            use_action_excess=True,
            use_c_mask=True,
            cell_request_loss=aux_cell_energy,
        )

    def spawn_dynamic_cell(self, cell_kind: str, tag: str = "dyn") -> str:
        """Level-4 structural growth: dynamically instantiate a brand-new learnable Concept Cell in HOLD!"""
        idx = len(self.cells)
        cid = f"cell_{tag}_{cell_kind}_{idx}"
        if cell_kind == "neural_repr":
            cell: NeuralConceptCell = NeuralReprCell(cid, self.latent_dim, local_dim=12)
        elif cell_kind == "neural_state":
            cell = NeuralStateCell(cid, self.latent_dim, local_dim=8)
        elif cell_kind == "neural_bilinear":
            cell = NeuralBilinearCell(cid, self.latent_dim, rank=4)
        elif cell_kind == "neural_event_latch":
            cell = NeuralEventLatchCell(cid, self.latent_dim, n_latches=2)
        else:
            raise ValueError(f"Unknown cell_kind: {cell_kind}")
        cell.status = "HOLD"
        self.cells[cid] = cell
        self.cell_weights[cid] = nn.Parameter(torch.tensor(0.5))
        self.falsif_dag.add_node(cid, status="HOLD", independently_certified=False)
        return cid

    def reactivate_cell(self, cid: str) -> None:
        self.cells[cid].status = "LIVE"
        self.falsif_dag.nodes[cid]["status"] = "LIVE"

    def historical_cell_ids(self) -> list[str]:
        return [cid for cid, c in self.cells.items() if c.status == "HISTORICAL"]

    def count_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    def count_active_params(self) -> int:
        live = self.live_cell_ids()
        return int(
            self.encoder.count_params()
            + sum(self.cells[cid].count_params() for cid in live)
            + len(live) + 1
        )

    def count_step_flops(self, all_cells_live: bool = False) -> int:
        """Theoretical active inference FLOPs/step (LIVE cells only unless all_cells_live=True)."""
        ids = list(self.cells.keys()) if all_cells_live else self.live_cell_ids()
        return int(self.encoder.count_step_flops() + sum(self.cells[cid].count_step_flops() for cid in ids) + 2 * len(ids))

    def count_executed_step_flops(self, include_hold: bool = False) -> int:
        """ACTUAL executed FLOPs/step (includes HOLD cells during candidate training & validation!)."""
        ids = [
            cid for cid, c in self.cells.items()
            if c.status == "LIVE" or (include_hold and c.status == "HOLD")
        ]
        return int(self.encoder.count_step_flops() + sum(self.cells[cid].count_step_flops() for cid in ids) + 2 * len(ids))

    def count_memory_bytes(self) -> int:
        return int(4 * self.count_params())
