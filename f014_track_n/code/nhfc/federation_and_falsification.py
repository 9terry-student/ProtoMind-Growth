"""NOUS-HFC-N (FOUNDATION-014 Track N) Core Module 4: Unified FEM Federation,
Phi-Level Hyperprior Templates, and 6-Edge + R1..R6 Minimum-Relaxation Falsification.

Pure CORE module (zero imports of worlds, evaluators, or experiment scripts).
Unifies HFC (Rev 2) and LCN (Opus PR003):
  1. UnifiedFEMHub: exchanges coordinate-free behavioral FEMs strictly as BORROWED_PRIOR (zero evidential
     weight!) gated by Support Overlap + Marginalized HSS-KSE-R1 (tau0=0) + HOLD Counterfactual Credit;
     OR lineage-disjoint OWN_LIKELIHOOD fusion when compatible.
  2. PhiTemplateBank (LCN Prop. 2): aggregates cell beliefs across lives into phi-level hyperpriors
     (mu_phi, Sigma_phi) that initialize NEW learner cells on future lives ("Knowledge -> New Learner").
  3. DistributedRelaxationDAG: combines HFC's 6 edges (E_op, E_repr, E_prior, E_state, E_deriv, E_comp)
     with LCN's Minimum-Relaxation Diagnosis (R1 Scope, R2 Function Error, R3 Shared Repr Drift,
     R4 Borrowed Transfer Contamination, R5 Composition Edge, R6 Untie Principle) + Vovk-Wang E-Merging!
"""
from __future__ import annotations
from dataclasses import dataclass, field
from collections import deque
import math
import numpy as np
from .epistemic_kernel import (
    CellBeliefLedger,
    UnifiedFEM,
    fit_marginal_hss_subspace,
    counterfactual_forward_credit,
    merge_e_values_provenance_aware,
    log_bf_same_cause_vs_coincidence,
)


VALID_EDGES = ("E_op", "E_repr", "E_prior", "E_state", "E_deriv", "E_comp")


@dataclass
class TypedEdge:
    src: str
    dst: str
    edge_type: str
    sensitivity: float = 1.0
    active: bool = True


# =====================================================================
# 1. Unified FEM Hub (Three-Stage Anti-Contamination + Prior/Evidence Separation)
# =====================================================================
def ingest_unified_fems(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_te: np.ndarray,
    fems_tr: list[UnifiedFEM],
    fems_val: list[UnifiedFEM],
    fems_te: list[UnifiedFEM],
    receiver_belief: CellBeliefLedger | None = None,
    alpha_0: float = 0.05,
    cf_threshold_nats: float = 2.0,
) -> dict:
    """Ingest heterogeneous peer FEMs through the Three-Stage Anti-Contamination Barrier.

    Strictly respects LCN prior/evidence separation: admitted peer FEMs NEVER enter receiver's
    `own_evidence` ledger; they enter strictly as BORROWED_PRIOR predictors verified by forward CF credit!
    """
    X_full = np.vstack([X_tr, X_val])
    y_full = np.concatenate([y_tr, y_val])
    rec_center = np.mean(X_tr, axis=0)
    rec_radius = max(float(np.quantile(np.linalg.norm(X_tr - rec_center[None, :], axis=1), 0.90)), 0.5)

    loc_tr = fit_marginal_hss_subspace(X_tr, y_tr, cand_features=[], alpha_0=alpha_0)
    loc_full = fit_marginal_hss_subspace(X_full, y_full, cand_features=[], alpha_0=alpha_0)
    D_val = np.hstack([np.ones((len(X_val), 1)), X_val])
    D_te = np.hstack([np.ones((len(X_te), 1)), X_te])
    pred_loc_val = D_val @ loc_tr["beta_local"]
    pred_loc_te = D_te @ loc_full["beta_local"]

    comm_bytes = sum(f.compute_comm_bytes() for f in fems_tr)

    # Stage 1: Support Overlap Gate
    eligible = []
    for i, f in enumerate(fems_tr):
        if len(f.support_center) == len(rec_center):
            if float(np.linalg.norm(f.support_center - rec_center)) <= 2.5 * (f.support_radius + rec_radius):
                eligible.append(i)
        else:
            eligible.append(i)

    if not eligible:
        return dict(pred_te=pred_loc_te, admitted_ids=[], rejected_ids=[f.sender_id for f in fems_tr], comm_bytes=comm_bytes, cf_scores={})

    # Stage 2: Marginalized HSS-KSE-R1 (tau0=0 included, K-invariant prior budget alpha_0)
    cands = [fems_tr[i].behavioral_outputs[:, None] for i in eligible]
    hss = fit_marginal_hss_subspace(X_tr, y_tr, cand_features=cands, alpha_0=alpha_0)

    admitted = []
    cf_scores = {}
    if hss["activated"]:
        # Stage 3: HOLD -> Strict Counterfactual Forward Credit on held-out (X_val, y_val)!
        for pos in hss["activated_indices"]:
            orig_i = eligible[pos]
            sid = fems_tr[orig_i].sender_id
            coef_u, beta_adj = hss["cand_fits"][pos]
            pred_w = D_val @ beta_adj + fems_val[orig_i].behavioral_outputs * float(coef_u[0])
            cf_g = counterfactual_forward_credit(y_val, pred_w, pred_loc_val)
            cf_scores[sid] = float(cf_g)
            if cf_g > cf_threshold_nats:
                admitted.append((orig_i, sid, cf_g))

    if not admitted:
        return dict(pred_te=pred_loc_te, admitted_ids=[], rejected_ids=[f.sender_id for f in fems_tr], comm_bytes=comm_bytes, cf_scores=cf_scores)

    # Select best certified peer and fit marginalized BMA on full local window
    admitted.sort(key=lambda t: t[2], reverse=True)
    best_i = admitted[0][0]
    f_full = np.concatenate([fems_tr[best_i].behavioral_outputs, fems_val[best_i].behavioral_outputs])
    hss_f = fit_marginal_hss_subspace(X_full, y_full, cand_features=[f_full], alpha_0=0.5)
    coef_u, beta_adj = hss_f["cand_fits"][0]
    pred_te = D_te @ beta_adj + fems_te[best_i].behavioral_outputs * float(coef_u[0])

    # Explicitly preserve prior/evidence separation: NEVER add borrowed peer to receiver's own_evidence!
    if receiver_belief is not None:
        receiver_belief.borrowed_prior = True

    admitted_ids = [t[1] for t in admitted]
    return dict(
        pred_te=pred_te,
        admitted_ids=admitted_ids,
        rejected_ids=[f.sender_id for f in fems_tr if f.sender_id not in admitted_ids],
        comm_bytes=comm_bytes,
        cf_scores=cf_scores,
    )


# =====================================================================
# 2. Phi-Level Hyperprior Template Bank (LCN Prop. 2: Knowledge -> New Learner!)
# =====================================================================
@dataclass
class PhiTemplate:
    """Hierarchical hyperprior p(theta | phi) = N(mu_phi, Sigma_phi) learned across certified cells."""
    role_kind: str
    dim: int
    mu_phi: np.ndarray
    cov_phi: np.ndarray
    n_members: int = 0

    def precision_prior(self, floor: float = 1e-3) -> np.ndarray:
        return np.linalg.inv(self.cov_phi + floor * np.eye(self.dim))


class PhiTemplateBank:
    """Maintains phi-level templates abstracting parameter/belief distributions across lives.

    When a new life begins, a fresh learner cell initialized from p(theta | phi) enjoys reduced
    effective dimension & lower prior surprise (LCN Prop. 2 & 3) — strictly as BORROWED_PRIOR!
    """
    def __init__(self) -> None:
        self.templates: dict[str, PhiTemplate] = {}
        self._member_mus: dict[str, list[np.ndarray]] = {}

    def register_certified_cell_belief(self, role_kind: str, own_mu: np.ndarray) -> PhiTemplate:
        v = np.atleast_1d(np.asarray(own_mu, float)).copy()
        lst = self._member_mus.setdefault(role_kind, [])
        lst.append(v)
        M = np.vstack(lst)
        mu_phi = M.mean(axis=0)
        d = len(mu_phi)
        if len(lst) >= 2:
            centered = M - mu_phi[None, :]
            cov_phi = (centered.T @ centered) / max(len(lst) - 1, 1) + 0.02 * np.eye(d)
        else:
            cov_phi = np.eye(d) * 0.5
        tpl = PhiTemplate(role_kind=role_kind, dim=d, mu_phi=mu_phi, cov_phi=cov_phi, n_members=len(lst))
        self.templates[role_kind] = tpl
        return tpl

    def initialize_learner_belief(self, role_kind: str, dim: int) -> CellBeliefLedger:
        """Create a new learner belief initialized from phi-level template strictly as BORROWED_PRIOR."""
        b = CellBeliefLedger(dim=dim)
        if role_kind in self.templates and self.templates[role_kind].dim == dim:
            tpl = self.templates[role_kind]
            b.set_borrowed_prior(tpl.mu_phi, tpl.precision_prior())
        return b


# =====================================================================
# 3. Minimum-Relaxation Diagnosis (R1..R6) + 6-Edge Distributed Falsification
# =====================================================================
def diagnose_minimum_relaxation(
    belief: CellBeliefLedger,
    new_ctx_est: np.ndarray,
    new_ctx_info: np.ndarray,
    shared_encoder_co_fail_count: int = 0,
    composition_parts_valid: bool = False,
    tied_ctx_log_bf: float | None = None,
) -> dict:
    """LCN §5.3 + HFC Unified Minimum-Relaxation Falsification Diagnosis (R1..R6).

    Computes exact information-form model-selection score (Delta_DL - Delta_loglik) without data replay!
      R1_SCOPE           : New context disagrees, past contexts still agree with mu_C -> scope fork!
      R2_FUNC_ERROR      : Past contexts ALSO prefer shifted parameter -> global function revision!
      R3_SHARED_REPR     : Multiple cells sharing E_repr fail together -> behavioral re-anchoring!
      R4_BORROWED_CONTAM : Borrowed prior conflicts with own evidence -> strip borrowed prior!
      R5_COMP_EDGE       : Parts valid individually, only composite fails -> replace composition edge!
      R6_UNTIE_PRINCIPLE : Multi-context covariation log BF < -3.0 -> untie false shared cause!
    """
    est_n = np.atleast_1d(np.asarray(new_ctx_est, float))
    J_n = np.atleast_2d(np.asarray(new_ctx_info, float))
    d = len(est_n)
    scores: dict[str, float] = {}

    # Baseline log-likelihood loss across BOTH stored past contexts AND new context at current belief.mu
    diff_cur = est_n - belief.mu
    ll_loss_cur = 0.5 * float(diff_cur @ J_n @ diff_cur)

    past_loss_at_old = 0.0
    past_loss_at_new = 0.0
    for Jc, hc in belief.context_stats.values():
        mu_c = np.linalg.solve(Jc + 1e-8 * np.eye(d), hc)
        past_loss_at_old += 0.5 * float((mu_c - belief.mu) @ Jc @ (mu_c - belief.mu))
        past_loss_at_new += 0.5 * float((mu_c - est_n) @ Jc @ (mu_c - est_n))
    base_total_loss = past_loss_at_old + ll_loss_cur

    # R4: Borrowed transfer contamination (zero extra DL — removes contaminated borrowed prior!)
    own_mu, own_J = belief.own_estimate()
    if belief.borrowed_prior and own_mu is not None and own_J is not None:
        d_own = est_n - own_mu
        ll_loss_own = 0.5 * float(d_own @ J_n @ d_own)
        past_loss_at_own = 0.0
        for Jc, hc in belief.context_stats.values():
            mu_c = np.linalg.solve(Jc + 1e-8 * np.eye(d), hc)
            past_loss_at_own += 0.5 * float((mu_c - own_mu) @ Jc @ (mu_c - own_mu))
        scores["R4_BORROWED_CONTAM"] = 0.1 + (past_loss_at_own + ll_loss_own) - base_total_loss
    else:
        scores["R4_BORROWED_CONTAM"] = 1e6

    # R3: Shared representation drift (requires >= 2 co-failing cells on same E_repr; LCN Prop. 9!)
    if shared_encoder_co_fail_count >= 2:
        scores["R3_SHARED_REPR"] = (1.5 * d / shared_encoder_co_fail_count) + past_loss_at_old - base_total_loss
    else:
        scores["R3_SHARED_REPR"] = 1e6

    # R6: Tied principle untying (multi-context covariation refuted)
    if tied_ctx_log_bf is not None and tied_ctx_log_bf < -3.0:
        scores["R6_UNTIE_PRINCIPLE"] = 1.0 + tied_ctx_log_bf
    else:
        scores["R6_UNTIE_PRINCIPLE"] = 1e6

    # R5: Composition edge error (parts valid on own support, only composition fails)
    if composition_parts_valid:
        scores["R5_COMP_EDGE"] = 1.5 + past_loss_at_old - base_total_loss
    else:
        scores["R5_COMP_EDGE"] = 1e6

    # R1 (Scope/Context Fork) vs R2 (Global Function Error) using consistent total-loss delta!
    scores["R1_SCOPE"] = 2.0 * d + past_loss_at_old - base_total_loss
    scores["R2_FUNC_ERROR"] = 0.8 * d + past_loss_at_new - base_total_loss

    best_r = min(scores, key=lambda k: scores[k])
    return dict(selected_relaxation=best_r, scores=scores, ll_loss_cur=ll_loss_cur)


@dataclass
class DistributedRelaxationDAG:
    """6-edge surgical propagation + Vovk-Wang correlated e-merging + R1..R6 diagnosis."""
    nodes: dict[str, dict] = field(default_factory=dict)
    edges: list[TypedEdge] = field(default_factory=list)
    impact_threshold: float = 0.25

    def add_node(self, node_id: str, status: str = "LIVE", independently_certified: bool = True) -> None:
        self.nodes[node_id] = dict(status=status, certified=independently_certified, plasticity=0.2)

    def add_edge(self, src: str, dst: str, edge_type: str, sensitivity: float = 1.0) -> None:
        assert edge_type in VALID_EDGES, f"Invalid edge: {edge_type}"
        self.edges.append(TypedEdge(src=src, dst=dst, edge_type=edge_type, sensitivity=float(sensitivity)))

    def federated_e_check(self, witness_e_records: list[tuple[float, set[str]]], alpha: float = 0.05) -> dict:
        merged_e, mode = merge_e_values_provenance_aware(witness_e_records)
        return dict(merged_e=merged_e, mode=mode, triggered=merged_e >= (1.0 / alpha))

    def propagate(self, root_id: str, relaxation: str = "R2_FUNC_ERROR", initial_impact: float = 1.0) -> dict:
        """Surgical relaxation-aware propagation: ONLY touches support(relaxation)!"""
        if relaxation == "R4_BORROWED_CONTAM":
            # Only strip borrowed prior on root; zero propagation to unrelated peers!
            self.nodes[root_id]["plasticity"] = 1.0
            return dict(
                relaxation=relaxation,
                suspect_nodes=[root_id],
                detached_edges=[],
                unaffected_live=[n for n, v in self.nodes.items() if n != root_id and v["status"] == "LIVE"],
            )
        if relaxation == "R1_SCOPE":
            # Preserve root on old support, fork HOLD branch -> zero collateral damage!
            return dict(
                relaxation=relaxation,
                suspect_nodes=[],
                scope_fork_from=root_id,
                detached_edges=[],
                unaffected_live=[n for n, v in self.nodes.items() if v["status"] == "LIVE"],
            )

        self.nodes[root_id]["status"] = "SUSPECT"
        self.nodes[root_id]["plasticity"] = 1.0
        cum: dict[str, float] = {root_id: float(initial_impact)}
        q: deque[str] = deque([root_id])
        suspects: set[str] = {root_id}
        detached: list[tuple[str, str]] = []
        prior_preserved: list[str] = []
        sibling_recal: list[str] = []
        wake_comp: list[str] = []
        state_resync: list[str] = []

        while q:
            u = q.popleft()
            iu = cum[u]
            for e in self.edges:
                if not e.active or e.src != u:
                    continue
                v, et = e.dst, e.edge_type
                if et == "E_prior":
                    prior_preserved.append(v)
                    continue
                if et == "E_repr":
                    continue
                if et == "E_comp":
                    if self.nodes[v]["status"] in ("HOLD", "HISTORICAL"):
                        wake_comp.append(v)
                    else:
                        sibling_recal.append(v)
                    continue
                if et == "E_deriv":
                    if self.nodes[v]["certified"]:
                        e.active = False
                        detached.append((u, v))
                        continue
                if et == "E_state":
                    state_resync.append(v)
                nv = cum.get(v, 0.0) + iu * e.sensitivity
                if nv > cum.get(v, 0.0) + 1e-12:
                    cum[v] = nv
                    if nv >= self.impact_threshold:
                        self.nodes[v]["status"] = "SUSPECT"
                        self.nodes[v]["plasticity"] = 1.0
                        suspects.add(v)
                        q.append(v)

        self.edges = [e for e in self.edges if e.active]
        return dict(
            relaxation=relaxation,
            suspect_nodes=sorted(suspects),
            detached_edges=detached,
            prior_preserved=sorted(set(prior_preserved)),
            sibling_recal=sorted(set(sibling_recal)),
            wake_comp=sorted(set(wake_comp)),
            state_resync=sorted(set(state_resync)),
            unaffected_live=sorted(n for n, v in self.nodes.items() if n not in suspects and v["status"] == "LIVE"),
        )
