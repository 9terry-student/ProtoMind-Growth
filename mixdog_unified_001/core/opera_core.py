"""Unified NOUS-OPERA Core: Full Closed Learning Cycle integrating all subsystems.

Connects:
  observe -> WitnessBuffer & GroundedDualRepresentation
          -> FunctionalOperator discovery & ProbeDesign signature
          -> Level-2 MetaSubspaceLearner (Calibration-Free Split-Cross-Covariance + Slab-Subspace BMA)
          -> CompositionalLibrary (HOLD->LIVE post-birth e-process + Lipschitz/domain certificate)
          -> FOM-v2 Exchange & Safe BMA Ingestion + Sign-Invariant Child Prior
          -> ThreeZonePredictiveGate & JointPoisonDefender (explosive + compensating pair defense)
          -> IdentifiabilityInquiry (DEFER_IMPRECISE + open-set residual hypotheses + V-optimal action)
          -> Full P17 AuditRecord trail & P18 Provenance isolation (0 gradient steps in default locked mode).
"""
from __future__ import annotations

from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple
import numpy as np

from .falsification import DefenseReport, GateResult, JointPoisonDefender, ThreeZonePredictiveGate
from .fom import LikelihoodSiteMessage, SignInvariantChildPrior, fuse_messages, safe_bma_ingest
from .inquiry import ActionChoice, IdentifiabilityInquiry, InquiryResult, StructuralHypothesis
from .meta_growth import CompositionalLibrary, LawSplitRecord, MetaSubspaceLearner
from .operator import FunctionalOperator
from .representation import GroundedDualRepresentation, WitnessBuffer
from .types import (
    AuditRecord,
    CellLifecycle,
    DecisionZone,
    LineageAtom,
    MessageStatus,
    OperatorSignature,
    ProbeDesign,
    Provenance,
    SupportDomain,
)


class NOUSOperaCore:
    """Unified autonomous discovery and knowledge construction Core (non-gradient operational loop)."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        law_dim: int,
        horizon: int = 2,
        witness_capacity: int = 256,
        alpha: float = 0.05,
        seed: int = 0,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.law_dim = int(law_dim)
        self.horizon = int(horizon)
        self.step_count: int = 0
        self.era_count: int = 0

        self.witness_buffer = WitnessBuffer(
            capacity=witness_capacity,
            obs_dim=obs_dim,
            action_dim=action_dim,
            horizon=horizon,
            seed=seed,
        )
        self.representation = GroundedDualRepresentation(
            obs_dim=obs_dim,
            action_dim=action_dim,
            horizon=horizon,
            seed=seed,
        )
        self.meta_learner = MetaSubspaceLearner(
            dim=law_dim,
            alpha=alpha,
            seed=seed,
        )
        self.comp_library = CompositionalLibrary(total_alpha=alpha)
        self.poison_defender = JointPoisonDefender(alpha=alpha / 5.0)
        self.inquiry = IdentifiabilityInquiry(seed=seed)

        self.operators: Dict[str, FunctionalOperator] = {}
        self.predictive_gates: Dict[str, ThreeZonePredictiveGate] = {}
        self.child_priors: Dict[str, SignInvariantChildPrior] = {}
        self.ingested_posteriors: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
        self.audit_log: List[AuditRecord] = []

    def _log(self, event: str, entity_id: str, decision: str, evidence: Dict[str, object]) -> None:
        self.audit_log.append(
            AuditRecord(
                step=self.step_count,
                event=event,
                entity_id=entity_id,
                decision=decision,
                evidence=dict(evidence),
                provenance=Provenance.PROTOMIND_CORE_GENERATED,
            )
        )

    def observe_and_update_representation(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        future: np.ndarray,
        context: Optional[np.ndarray] = None,
        source_id: str = "core",
        root_id: int = 0,
    ) -> Dict[str, object]:
        """Step 1: Buffer raw witnesses and fit observable-grounded dual representation (0 grad steps)."""
        obs_a = np.atleast_2d(np.asarray(obs, dtype=float))
        act_a = np.atleast_2d(np.asarray(action, dtype=float))
        fut_a = np.asarray(future, dtype=float)
        if fut_a.ndim == 2:
            fut_a = fut_a[:, None, :]
        n = obs_a.shape[0]
        ctx_a = np.zeros(n, dtype=int) if context is None else np.asarray(context, dtype=int).reshape(-1)

        for i in range(n):
            self.step_count += 1
            atom = LineageAtom(source_id=source_id, root_id=root_id, episode_id=self.era_count, segment_id=i)
            self.witness_buffer.add(
                obs=obs_a[i],
                action=act_a[i],
                future=fut_a[i],
                context=int(ctx_a[i]),
                step=self.step_count,
                lineage=atom,
            )

        self.representation.fit_buffer(self.witness_buffer)
        cov_rep = self.witness_buffer.coverage_report()
        claim = self.representation.passive_cause_claim()
        info = {
            "n_witnesses": len(self.witness_buffer),
            "anchor_ok": cov_rep.two_worlds_anchor_ok,
            "passive_claim": claim,
            "fingerprint": self.representation.representation_fingerprint(),
        }
        self._log("representation_fit", "dual_rep", claim, info)
        return info

    def discover_law_era(
        self,
        law_id: str,
        X_split1: np.ndarray,
        y_split1: np.ndarray,
        X_split2: np.ndarray,
        y_split2: np.ndarray,
        X_fewshot_tr: np.ndarray,
        y_fewshot_tr: np.ndarray,
        X_fewshot_val: np.ndarray,
        y_fewshot_val: np.ndarray,
        design: ProbeDesign,
        noise_var: float = 0.05,
        source_id: str = "core",
        root_id: int = 0,
    ) -> Dict[str, object]:
        """Step 2: Prospectively score current Level-2 meta-prior on new law, then fit & ingest split signatures."""
        self.era_count += 1
        self.step_count += 1

        # 2a. Strictly prospective evaluation BEFORE ingesting the new law (P2'' / post-birth discipline)
        prosp = self.meta_learner.evaluate_and_update_eprocess(
            era=self.era_count,
            X_tr=X_fewshot_tr,
            y_tr=y_fewshot_tr,
            X_val=X_fewshot_val,
            y_val=y_fewshot_val,
            noise_var=noise_var,
        )

        # 2b. Fit independent episode-split operators for calibration-free split-cross-covariance
        lin1 = frozenset({LineageAtom(source_id=source_id, root_id=root_id, episode_id=self.era_count, segment_id=1)})
        lin2 = frozenset({LineageAtom(source_id=source_id, root_id=root_id, episode_id=self.era_count, segment_id=2)})
        op1 = FunctionalOperator.fit_ridge(f"{law_id}_s1", X_split1, y_split1, lineage=lin1, ridge=1e-2, root_count=1)
        op2 = FunctionalOperator.fit_ridge(f"{law_id}_s2", X_split2, y_split2, lineage=lin2, ridge=1e-2, root_count=1)
        X_all = np.vstack([X_split1, X_split2])
        y_all = np.concatenate([y_split1, y_split2])
        op_full = FunctionalOperator.fit_ridge(
            law_id, X_all, y_all, lineage=lin1 | lin2, ridge=1e-2, root_count=2
        )
        self.operators[law_id] = op_full
        self.predictive_gates[law_id] = ThreeZonePredictiveGate(eps=0.08, alpha=0.05)

        rec = LawSplitRecord(
            law_id=law_id,
            era=self.era_count,
            psi_split1=op1.weights.reshape(-1),
            psi_split2=op2.weights.reshape(-1),
            lineage=lin1 | lin2,
        )
        new_rank = self.meta_learner.ingest_law(rec)
        sig = op_full.signature(design)
        rep_fp = (
            self.representation.representation_fingerprint()
            if self.representation.is_fitted
            else "unfitted"
        )
        out = {
            "era": self.era_count,
            "law_id": law_id,
            "meta_rank": new_rank,
            "meta_state": self.meta_learner.state.value,
            "signature_norm": float(np.linalg.norm(sig.flat_mean())),
            "representation_fingerprint": rep_fp,
            **prosp,
        }
        self._log("discover_law_era", law_id, self.meta_learner.state.value, out)
        return out

    def propose_and_score_composition(
        self,
        op_id: str,
        fn: Callable[[np.ndarray], np.ndarray],
        X_train: np.ndarray,
        y_train: np.ndarray,
        post_birth_batches: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = (),
        outer_domain: Optional[SupportDomain] = None,
        min_rel_gain: float = 0.08,
    ) -> Dict[str, object]:
        """Propose a compositional operator into HOLD and score it strictly post-birth."""
        self.step_count += 1
        admitted, reason = self.comp_library.propose_candidate(
            op_id=op_id,
            fn=fn,
            X_train=X_train,
            y_train=y_train,
            lipschitz_upper=None,
            step=self.step_count,
            outer_domain=outer_domain,
            min_rel_gain=min_rel_gain,
        )
        lifecycle = CellLifecycle.HOLD if admitted else CellLifecycle.REJECTED
        if admitted:
            for X_tr, y_tr, X_va, y_va in post_birth_batches:
                self.step_count += 1
                lifecycle = self.comp_library.score_post_birth(op_id, X_tr, y_tr, X_va, y_va, step=self.step_count)
        res = {"op_id": op_id, "admitted": admitted, "reason": reason, "lifecycle": lifecycle.value}
        self._log("composition_library", op_id, lifecycle.value, res)
        return res

    def exchange_and_defend_fom(
        self,
        own_op_id: str,
        external_msgs: List[LikelihoodSiteMessage],
        design: ProbeDesign,
        heldout_targets: Optional[np.ndarray] = None,
    ) -> Dict[str, object]:
        """Step 3: Validate design_id, defend against poisoned senders, fuse via Lineage-DAG, and store safe BMA."""
        self.step_count += 1
        own_op = self.operators[own_op_id]
        own_sig = own_op.signature(design)
        own_msg = LikelihoodSiteMessage.from_signature(own_sig, status=MessageStatus.A_OWN_LIKELIHOOD)

        # Strictly verify ProbeDesign compatibility (never silently relabel mismatched designs!)
        for m in external_msgs:
            if m.design_id != design.design_id:
                raise ValueError(
                    f"External message {m.sender_id} design_id='{m.design_id}' != expected '{design.design_id}'"
                )

        # Run JointPoisonDefender against own anchor before fusing
        own_ev, own_evec = np.linalg.eigh(0.5 * (own_msg.cov + own_msg.cov.T))
        own_prec = (own_evec / np.maximum(own_ev, 1e-6)) @ own_evec.T
        surviving_msgs: List[LikelihoodSiteMessage] = []
        evicted_senders: List[str] = []
        for m in external_msgs:
            rep = self.poison_defender.detect_compensating_group(
                borrowed_theta=m.mean,
                borrowed_cov=m.cov,
                own_anchor_theta=own_msg.mean,
                own_anchor_prec=own_prec,
            )
            if rep.joint_discrepancy_pvalue < self.poison_defender.alpha:
                evicted_senders.append(m.sender_id)
            else:
                surviving_msgs.append(m)

        if not surviving_msgs:
            self.ingested_posteriors[own_op_id] = (own_msg.mean.copy(), own_msg.cov.copy(), 0.0)
            res = {
                "fusion_mode": "all_external_evicted",
                "evicted_senders": evicted_senders,
                "surviving_senders": [],
                "bma_ext_weight": 0.0,
                "own_ext_dist": float("inf"),
                "bma_mean": own_msg.mean.copy(),
                "bma_cov": own_msg.cov.copy(),
            }
            self._log("fom_exchange", own_op_id, "ALL_EVICTED", {"evicted_senders": evicted_senders})
            return res

        fused_ext_mean, fused_ext_cov, fusion_mode = fuse_messages(surviving_msgs, mode="auto")
        union_lineage = frozenset().union(*(m.lineage for m in surviving_msgs))
        # Conservative support: message with minimum coverage on design.probe_inputs
        min_support_msg = min(surviving_msgs, key=lambda m: m.support.coverage_fraction(design.probe_inputs))
        # Deduplicated root count from unique lineage episodes (never double-count overlapping lineages!)
        if union_lineage:
            dedup_roots = len({(a.source_id, a.root_id, a.episode_id) for a in union_lineage})
        else:
            dedup_roots = min(m.root_count for m in surviving_msgs)
        ext_status = (
            MessageStatus.A_OWN_LIKELIHOOD
            if all(m.status == MessageStatus.A_OWN_LIKELIHOOD for m in surviving_msgs)
            else MessageStatus.B_CALIBRATED_POST
        )
        ext_summary = LikelihoodSiteMessage(
            sender_id="fused_external",
            design_id=design.design_id,
            mean=fused_ext_mean,
            cov=fused_ext_cov,
            lineage=union_lineage,
            status=ext_status,
            support=min_support_msg.support,
            root_count=dedup_roots,
        )
        bma_mean, bma_cov, w_ext = safe_bma_ingest(
            own_msg.mean,
            own_msg.cov,
            ext_summary,
            design.probe_inputs,
            own_lineage=own_msg.lineage,
            heldout_targets=heldout_targets,
        )
        self.ingested_posteriors[own_op_id] = (bma_mean.copy(), bma_cov.copy(), float(w_ext))
        res = {
            "fusion_mode": fusion_mode,
            "evicted_senders": evicted_senders,
            "surviving_senders": [m.sender_id for m in surviving_msgs],
            "bma_ext_weight": w_ext,
            "own_ext_dist": float(np.linalg.norm(own_msg.mean - fused_ext_mean)),
            "bma_mean": bma_mean,
            "bma_cov": bma_cov,
        }
        self._log(
            "fom_exchange",
            own_op_id,
            fusion_mode,
            {"w_ext": w_ext, "own_ext_dist": res["own_ext_dist"], "evicted": evicted_senders},
        )
        return res

    def check_law_gate(
        self,
        law_id: str,
        ref_probe_pred: np.ndarray,
        design: ProbeDesign,
        *,
        ref_probe_replicate: Optional[np.ndarray] = None,
        ref_noise_var: Optional[float] = None,
        evidence_id: Optional[str] = None,
    ) -> GateResult:
        """Step 4: Three-zone time-uniform predictive gate on shared ProbeDesign with support & dedup checks."""
        self.step_count += 1
        op = self.operators[law_id]
        sig = op.signature(design)
        gate = self.predictive_gates[law_id]
        result = gate.update(
            sig.flat_mean(),
            ref_probe_pred,
            step=self.step_count,
            pred_ref_replicate=ref_probe_replicate,
            ref_noise_var=ref_noise_var,
            probe_inputs=design.probe_inputs,
            support=op.support,
            evidence_id=evidence_id,
        )
        self._log(
            "falsification_gate",
            law_id,
            result.zone.value,
            {
                "mean_gap": result.mean_gap,
                "ci_half": result.ci_half_width,
                "e_rej": result.e_rejected,
                "dup": result.duplicate_ignored,
            },
        )
        return result

    def plan_inquiry(
        self,
        hypotheses: Sequence[StructuralHypothesis],
        prior: np.ndarray,
        decision_loss: np.ndarray,
        actions: Sequence[np.ndarray] | np.ndarray,
        action_cost: Optional[Callable[[np.ndarray], float]] = None,
    ) -> Tuple[InquiryResult, Optional[ActionChoice]]:
        """Step 5: Run KL identifiability precheck first; emit DEFER_IMPRECISE if unidentifiable, else V-optimal action."""
        self.step_count += 1
        pre = self.inquiry.precheck(hypotheses, actions)
        if pre.zone == DecisionZone.DEFER_IMPRECISE:
            self._log(
                "inquiry_precheck",
                "hypotheses",
                pre.zone.value,
                {"n_queries": len(pre.queries), "min_max_kl": min((p.max_kl for p in pre.pairs), default=0.0)},
            )
            return pre, None
        choice = self.inquiry.select_action(hypotheses, prior, decision_loss, actions, action_cost=action_cost)
        self._log(
            "inquiry_action",
            "hypotheses",
            "ACT" if choice.action_index is not None else "STOP",
            {
                "action_index": choice.action_index,
                "expected_voi": choice.expected_value_of_information,
                "prior_bayes_risk": choice.prior_bayes_risk,
            },
        )
        return pre, choice

    def discover_residual_hypotheses(
        self,
        base: StructuralHypothesis,
        actions: np.ndarray,
        observations: np.ndarray,
        max_directions: int = 2,
    ) -> List[StructuralHypothesis]:
        """Generate open-set residual-tilted hypotheses from raw (actions, observations) relative to base."""
        self.step_count += 1
        hyps = self.inquiry.generate_residual_hypotheses(base, actions, observations, max_directions=max_directions)
        self._log(
            "residual_hypotheses",
            base.hypothesis_id,
            f"GENERATED_{len(hyps)}",
            {"n_generated": len(hyps), "ids": [h.hypothesis_id for h in hyps]},
        )
        return hyps

    def register_child_prior(self, child_id: str, parent_id: str) -> SignInvariantChildPrior:
        """Register sign-invariant subspace metric child prior linked to parent revision."""
        parent = self.operators[parent_id]
        cp = SignInvariantChildPrior(
            parent_id=parent_id,
            parent_revision=parent.revision,
            parent_direction=parent.weights,
        )
        self.child_priors[child_id] = cp
        self._log("register_child_prior", child_id, "LINKED", {"parent_id": parent_id, "parent_rev": parent.revision})
        return cp

    def fit_child_operator(self, child_id: str, X_child: np.ndarray, y_child: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Specialize a registered child operator using its sign-invariant subspace metric prior."""
        self.step_count += 1
        cp = self.child_priors[child_id]
        w_child, cov_child = cp.fit_child(X_child, y_child)
        self._log("fit_child_operator", child_id, "FITTED", {"parent_id": cp.parent_id, "norm": float(np.linalg.norm(w_child))})
        return w_child, cov_child

    def revise_operator(self, op_id: str, new_op: FunctionalOperator) -> List[str]:
        """Revise operator revision, reset its predictive gate state, and flag dependent children."""
        self.step_count += 1
        old_rev = self.operators[op_id].revision if op_id in self.operators else 0
        new_op.revision = old_rev + 1
        self.operators[op_id] = new_op
        if op_id in self.predictive_gates:
            old_g = self.predictive_gates[op_id]
            self.predictive_gates[op_id] = ThreeZonePredictiveGate(eps=old_g.eps, alpha=old_g.alpha)
        stale_children = [
            cid for cid, cp in self.child_priors.items()
            if cp.parent_id == op_id and not cp.is_valid_for_parent(new_op.revision)
        ]
        self._log(
            "revise_operator",
            op_id,
            "REVISED",
            {"new_rev": new_op.revision, "invalidated_children": stale_children},
        )
        return stale_children
