"""NOUS-HFC Rev 2 Core Module 4: Coordinate-Free Evidence-Gated Functional Federation.

Pure CORE module (zero imports of world, evaluator, run scripts, or torch).
Reinterprets Federated Learning for heterogeneous autonomous sub-learners (Sections 5 & 6):
  - Rejects parameter averaging (FedAvg / FedMA: undefined for mismatched dims/architectures, collapses under O(d) rotations)
    and raw latent averaging (FedProto: collapses under coordinate non-identifiability R_1 + R_2 -> 0!).
  - Rejects uncalibrated proxy distillation (FedDF / FedMD: spreads R013-style poisoned peers!).
  - Defines Certified Functional Knowledge Packets (FKP):
      M_{i->j} = (behavioral probe outputs Phi_i(P), coordinate-invariant spectral invariants I_i,
                  support certificate D_i, counterfactual credit c_i)
  - Enforces a Three-Stage Anti-Contamination Barrier on the receiver:
      Stage 1: Support overlap verification (reject OOD peers before fitting)
      Stage 2: Marginalized HSS-KSE-R1 prior-mass gating (K-invariant FWER <= alpha_0)
      Stage 3: HOLD -> Strict Counterfactual Forward Credit validation (fixes R013 'Usage != Truth'!)
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .exact_kernel import (
    fit_marginal_hss_subspace,
    counterfactual_forward_credit,
    unit_chordal_metric,
)
from .concept_cell import ConceptCell


@dataclass
class FunctionalKnowledgePacket:
    """Coordinate-free exchange currency between heterogeneous learners (arbitrary d_i, arbitrary coordinates!)."""
    sender_id: str
    sender_kind: str
    probe_outputs: np.ndarray            # Coordinate-free behavioral outputs on shared experience probes
    spectral_invariants: np.ndarray      # Coordinate-invariant eigenvalues / Hankel decay
    support_center: np.ndarray
    support_radius: float
    cf_credit: float = 0.0
    comm_bytes: int = 0                  # Honest communication byte accounting!

    @staticmethod
    def from_cell(cell: ConceptCell, shared_probes: np.ndarray, spectral_inv: np.ndarray | None = None) -> "FunctionalKnowledgePacket":
        outs = cell.predict_sequence(shared_probes)
        spec = np.zeros(0) if spectral_inv is None else np.asarray(spectral_inv, float).ravel()
        # Honest communication cost: 8 bytes/float for probe vector + spectral vector + support metadata
        n_bytes = int(8 * (len(outs) + len(spec) + len(cell.support_center) + 2))
        return FunctionalKnowledgePacket(
            sender_id=cell.cell_id,
            sender_kind=cell.cell_kind,
            probe_outputs=outs,
            spectral_invariants=spec,
            support_center=cell.support_center.copy(),
            support_radius=float(cell.support_radius),
            cf_credit=float(cell.cf_credit_sum / max(cell.cf_checks, 1)),
            comm_bytes=n_bytes,
        )


def federated_ingest_evidence_gated(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_te: np.ndarray,
    peer_packets_tr: list[FunctionalKnowledgePacket],
    peer_packets_val: list[FunctionalKnowledgePacket],
    peer_packets_te: list[FunctionalKnowledgePacket],
    alpha_0: float = 0.05,
    cf_threshold_nats: float = 2.0,
) -> dict:
    """Three-Stage Anti-Contamination Functional Federation Receiver (NOUS-HFC).

    Stage 1 (Support Overlap Gate): skip peers whose certified support is strongly OOD for receiver X_tr.
    Stage 2 (Marginalized HSS-KSE-R1): test all overlapping peers under fixed total prior mass alpha_0.
    Stage 3 (HOLD -> Counterfactual Forward Credit): evaluate admitted peer on held-out forward window (X_val, y_val)
            by removing it counterfactually; COMMIT to LIVE only if Delta_L_cf > cf_threshold_nats!
    """
    n_tr = len(y_tr)
    n_val = len(y_val)
    n_te = len(y_te := np.zeros(len(X_te)))  # shape helper only
    rec_center = np.mean(X_tr, axis=0)
    rec_radius = max(float(np.quantile(np.linalg.norm(X_tr - rec_center[None, :], axis=1), 0.90)), 0.5)

    # Local marginalized baseline on ALL local data (for fair fallback if all peers are rejected!)
    X_full = np.vstack([X_tr, X_val])
    y_full = np.concatenate([y_tr, y_val])
    local_fit_tr = fit_marginal_hss_subspace(X_tr, y_tr, cand_features=[], alpha_0=alpha_0)
    local_fit_full = fit_marginal_hss_subspace(X_full, y_full, cand_features=[], alpha_0=alpha_0)
    D_val = np.hstack([np.ones((n_val, 1)), X_val])
    D_te = np.hstack([np.ones((len(X_te), 1)), X_te])
    pred_local_val = D_val @ local_fit_tr["beta_local"]
    pred_local_te = D_te @ local_fit_full["beta_local"]

    total_comm_bytes = sum(p.comm_bytes for p in peer_packets_tr)

    # Stage 1: Support Overlap Gate
    eligible_idx = []
    for i, pkt in enumerate(peer_packets_tr):
        if len(pkt.support_center) == len(rec_center):
            dist_c = float(np.linalg.norm(pkt.support_center - rec_center))
            if dist_c <= 2.5 * (pkt.support_radius + rec_radius):
                eligible_idx.append(i)
        else:
            eligible_idx.append(i)

    if not eligible_idx:
        return dict(
            pred_te=pred_local_te,
            admitted_peers=[],
            rejected_peers=[p.sender_id for p in peer_packets_tr],
            comm_bytes=total_comm_bytes,
            hss_activated=False,
        )

    # Stage 2: Marginalized HSS-KSE-R1 across ALL eligible peers (K-invariant prior mass alpha_0)
    cand_tr = [peer_packets_tr[i].probe_outputs[:, None] for i in eligible_idx]
    hss = fit_marginal_hss_subspace(X_tr, y_tr, cand_features=cand_tr, alpha_0=alpha_0)

    admitted_ids = []
    admitted_local_pos = []
    cf_scores = {}

    if hss["activated"]:
        # Stage 3: HOLD -> Strict Counterfactual Forward Credit on held-out (X_val, y_val)!
        for pos in hss["activated_indices"]:
            orig_i = eligible_idx[pos]
            sid = peer_packets_tr[orig_i].sender_id
            coef_u, beta_adj = hss["cand_fits"][pos]
            pred_with_val = D_val @ beta_adj + peer_packets_val[orig_i].probe_outputs * float(coef_u[0])
            cf_gain = counterfactual_forward_credit(y_val, pred_with_val, pred_local_val)
            cf_scores[sid] = float(cf_gain)
            if cf_gain > cf_threshold_nats:
                admitted_ids.append(sid)
                admitted_local_pos.append((orig_i, pos))

    if not admitted_local_pos:
        return dict(
            pred_te=pred_local_te,
            admitted_peers=[],
            rejected_peers=[p.sender_id for p in peer_packets_tr],
            cf_scores=cf_scores,
            comm_bytes=total_comm_bytes,
            hss_activated=bool(hss["activated"]),
        )

    # Refit cleanly on combined (X_tr + X_val) using ONLY counterfactual-certified peers via exact marginalized HSS!
    F_full_list = [
        np.concatenate([peer_packets_tr[i].probe_outputs, peer_packets_val[i].probe_outputs])
        for i, _ in admitted_local_pos
    ]
    F_te_list = [peer_packets_te[i].probe_outputs for i, _ in admitted_local_pos]
    # Use the highest counterfactual-credit certified peer (or exact marginalized BMA combination)
    best_idx_local = int(np.argmax([cf_scores[peer_packets_tr[i].sender_id] for i, _ in admitted_local_pos]))
    hss_final = fit_marginal_hss_subspace(X_full, y_full, cand_features=[F_full_list[best_idx_local]], alpha_0=0.5)
    coef_u, beta_adj = hss_final["cand_fits"][0]
    pred_te = D_te @ beta_adj + F_te_list[best_idx_local] * float(coef_u[0])

    return dict(
        pred_te=pred_te,
        admitted_peers=admitted_ids,
        rejected_peers=[p.sender_id for p in peer_packets_tr if p.sender_id not in admitted_ids],
        cf_scores=cf_scores,
        comm_bytes=total_comm_bytes,
        hss_activated=bool(hss["activated"]),
    )


# =====================================================================
# Naive FL Baselines (Strictly for Fair Comparison & Counterexamples!)
# =====================================================================
def naive_fedavg_linear(cells: list[ConceptCell], X_te: np.ndarray) -> np.ndarray:
    """Naive FedAvg parameter averaging across cells of same latent dim (collapses under O(d) rotation!)."""
    W_avg = np.mean([c.encoder_W for c in cells], axis=0)
    mu_avg = np.mean([c.encoder_mean for c in cells], axis=0)
    w_avg = np.mean([c.readout_w for c in cells], axis=0)
    b_avg = float(np.mean([c.readout_b for c in cells]))
    Z = (np.atleast_2d(X_te) - mu_avg[None, :]) @ W_avg
    return Z @ w_avg + b_avg


def naive_fedproto_latent_avg(cells: list[ConceptCell], X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    """Naive FedProto raw latent coordinate averaging (collapses when local frames are rotated/mismatched!)."""
    min_d = min(c.latent_dim for c in cells)
    Z_tr_avg = np.mean([c.local_encode(X_tr)[:, :min_d] for c in cells], axis=0)
    Z_te_avg = np.mean([c.local_encode(X_te)[:, :min_d] for c in cells], axis=0)
    A_tr = np.hstack([Z_tr_avg, np.ones((len(X_tr), 1))])
    A_te = np.hstack([Z_te_avg, np.ones((len(X_te), 1))])
    reg = np.eye(min_d + 1) * 1e-2
    reg[-1, -1] = 1e-8
    coef = np.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ y_tr)
    return A_te @ coef


def uncalibrated_feddf_distill(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    peer_packets_tr: list[FunctionalKnowledgePacket],
    peer_packets_te: list[FunctionalKnowledgePacket],
    distill_alpha: float = 0.5,
) -> np.ndarray:
    """Uncalibrated FedDF / Proxy Distillation: blends peer ensemble predictions without HSS/CF gate!
    Vulnerable to poisoned / OOD peers (demonstrated in R2-V3).
    """
    ens_tr = np.mean([p.probe_outputs for p in peer_packets_tr], axis=0)
    ens_te = np.mean([p.probe_outputs for p in peer_packets_te], axis=0)
    y_soft = (1.0 - distill_alpha) * y_tr + distill_alpha * ens_tr
    A_tr = np.hstack([np.ones((len(X_tr), 1)), X_tr, ens_tr[:, None]])
    A_te = np.hstack([np.ones((len(X_te), 1)), X_te, ens_te[:, None]])
    reg = np.eye(A_tr.shape[1]) * 0.1
    reg[0, 0] = 1e-8
    w = np.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ y_soft)
    return A_te @ w
