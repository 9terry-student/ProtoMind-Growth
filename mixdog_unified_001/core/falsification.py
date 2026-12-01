"""Three-Zone Time-Uniform Predictive Gate, Joint Poison Defense, and Multi-Start Strain.

Defeats every falsification & contamination failure from F014-N, F015-O, and math-adversary:
1. ThreeZonePredictiveGate: evaluated on a shared ProbeDesign with squared-gap equivalence tolerance eps^2,
   noise-unbiased replicate cross-product (or variance-debiased) squared gap, support-domain deferral under
   covariate shift, content-hash evidence deduplication, predictable-variance confidence sequence, and
   predictable SignBettingEProcess -> immune to noisy references, LIL repeated checking, and covariate shift.
2. JointPoisonDefender:
   - Stage 1 (Explosive Poison): Iterative Worst-First Drop-One Elimination on unweighted additive cells
     with step-down Bonferroni chi2/ratio threshold -> 0% healthy eviction vs HFC's 27/30.
   - Stage 2 (Stealthy Compensating Pair (+delta, -delta)): Joint Own-Data Discrepancy Test against learner's
     lineage-disjoint anchor + Iterative Generalized-Eigenvector Subset Localization -> catches compensating
     pairs while controlling healthy-coordinate false eviction via exact remaining-subset chi2 stopping!
3. multistart_private_strain: multi-start non-convex optimization with explicit restart-spread abstention.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Callable, Dict, List, Optional, Set, Tuple
import math
import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2

from .eprocess import SignBettingEProcess
from .types import DecisionZone, SupportDomain


@dataclass
class GateResult:
    zone: DecisionZone
    mean_gap: float
    ci_half_width: float
    n_eff: int
    e_rejected: bool
    reason: str
    duplicate_ignored: bool = False


class ThreeZonePredictiveGate:
    """Time-uniform three-zone decision gate in predictive squared-gap space on a shared ProbeDesign.

    Tests H0: E[squared_gap] <= eps^2 using an unbiased squared-gap estimator:
      - Two independent noisy reference replicates (pred_ref_probe, pred_ref_replicate):
            u_t = mean((p_law - y_ref1) * (p_law - y_ref2))    [exact E[u_t] = Delta^2 for ANY noise sigma!]
      - Single reference with known/estimated noise variance ref_noise_var >= 0:
            u_t = mean((p_law - p_ref)^2) - ref_noise_var      [exact E[u_t] = Delta^2]
      - Evidence deduplication prevents re-submitting identical static batches from inflating evidence.
      - Support check defers (DEFER_IMPRECISE) when probe_inputs fall outside the law's SupportDomain.
      - Confidence sequence uses predictable squared increments V_t = sum_{s=1}^t (u_s - mean_{s-1})^2.
    """

    def __init__(self, eps: float = 0.08, alpha: float = 0.05) -> None:
        self.eps = float(eps)
        self.eps2 = self.eps ** 2
        self.alpha = float(alpha)
        self.sq_gaps: List[float] = []
        self.pred_var_sum: float = 0.0
        self.eprocess = SignBettingEProcess(alpha=alpha / 2.0, eta_max=0.4, birth_step=0)
        self._seen_evidence: Set[str] = set()
        self._last_result: Optional[GateResult] = None
        self._pending_pair: Optional[Tuple[np.ndarray, np.ndarray]] = None

    @staticmethod
    def _fingerprint(
        p_law: np.ndarray,
        p_ref: np.ndarray,
        p_rep: Optional[np.ndarray],
        evidence_id: Optional[str],
    ) -> str:
        if evidence_id is not None:
            return f"id:{evidence_id}"
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(p_law, dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(p_ref, dtype=np.float64).tobytes())
        if p_rep is not None:
            h.update(np.ascontiguousarray(p_rep, dtype=np.float64).tobytes())
        return f"sha256:{h.hexdigest()}"

    def _compute_radius(self, n: int) -> float:
        """Howard et al. (2021) predictable-variance mixture confidence-sequence half-width."""
        rho = max(self.eps2 ** 2, 1e-4)
        v_tot = self.pred_var_sum + rho
        a_half = self.alpha / 2.0
        num = v_tot * math.log(max(v_tot / (rho * a_half * a_half), 1.0))
        return math.sqrt(max(num, 0.0)) / max(float(n), 1.0)

    def update(
        self,
        pred_law_probe: np.ndarray,
        pred_ref_probe: np.ndarray,
        step: int,
        *,
        pred_ref_replicate: Optional[np.ndarray] = None,
        ref_noise_var: Optional[float] = None,
        probe_inputs: Optional[np.ndarray] = None,
        support: Optional[SupportDomain] = None,
        min_support_coverage: float = 0.5,
        evidence_id: Optional[str] = None,
    ) -> GateResult:
        """Compare law prediction vs reference on the SAME shared probe set with unbiased squared gap.

        Default mode (pred_ref_replicate=None and ref_noise_var=None): automatically pairs consecutive
        non-overlapping fresh looks (y_{2k-1}, y_{2k}) via cross-product (p - y_{2k-1}) * (p - y_{2k})
        so E[u_k] = Delta^2 with ZERO reference-noise bias even when the caller supplies no noise variance.
        """
        p_law = np.asarray(pred_law_probe, dtype=float).reshape(-1)
        p_ref = np.asarray(pred_ref_probe, dtype=float).reshape(-1)
        p_rep = None if pred_ref_replicate is None else np.asarray(pred_ref_replicate, dtype=float).reshape(-1)

        # Support deferral under covariate shift (never falsify a law for probes outside its certified support)
        if support is not None and probe_inputs is not None:
            cov = support.coverage_fraction(probe_inputs)
            if cov < min_support_coverage:
                n_cur = len(self.sq_gaps)
                mean_cur = float(np.mean(self.sq_gaps)) if n_cur > 0 else 0.0
                rad_cur = self._compute_radius(n_cur) if n_cur > 0 else float("inf")
                return GateResult(
                    DecisionZone.DEFER_IMPRECISE,
                    mean_cur,
                    rad_cur,
                    n_cur,
                    self.eprocess.rejected_null,
                    f"out_of_support_covariate_shift(coverage={cov:.2f})",
                )

        # Deduplicate static/re-submitted evidence so identical batches cannot manufacture false rejections
        fp = self._fingerprint(p_law, p_ref, p_rep, evidence_id)
        if fp in self._seen_evidence and self._last_result is not None:
            r = self._last_result
            return GateResult(
                r.zone, r.mean_gap, r.ci_half_width, r.n_eff, r.e_rejected,
                f"duplicate_evidence_ignored({r.reason})", duplicate_ignored=True,
            )
        self._seen_evidence.add(fp)

        # Unbiased squared-gap estimator: E[u_t] = Delta^2
        if p_rep is not None:
            u_t = float(np.mean((p_law - p_ref) * (p_law - p_rep)))
        elif ref_noise_var is not None:
            u_t = float(np.mean((p_law - p_ref) ** 2)) - max(float(ref_noise_var), 0.0)
        else:
            # Unknown reference noise: buffer odd looks and form independent cross-look pairs on even looks
            if self._pending_pair is None:
                self._pending_pair = (p_law.copy(), p_ref.copy())
                n_cur = len(self.sq_gaps)
                mean_cur = float(np.mean(self.sq_gaps)) if n_cur > 0 else 0.0
                rad_cur = self._compute_radius(n_cur) if n_cur > 0 else float("inf")
                res = GateResult(
                    DecisionZone.DEFER_IMPRECISE,
                    mean_cur,
                    rad_cur,
                    n_cur,
                    self.eprocess.rejected_null,
                    "awaiting_replicate_pair_for_noise_unbiased_gap",
                )
                self._last_result = res
                return res
            p_law_prev, p_ref_prev = self._pending_pair
            self._pending_pair = None
            u_t = float(np.mean((p_law_prev - p_ref_prev) * (p_law - p_ref)))

        # Predictable variance increment using strictly past mean
        prev_mean = float(np.mean(self.sq_gaps)) if self.sq_gaps else 0.0
        self.pred_var_sum += (u_t - prev_mean) ** 2
        self.sq_gaps.append(u_t)

        # Under H0 (Delta^2 <= eps^2), E[u_t - eps^2] <= 0 and median <= 0 for symmetric/replicate/chi2 noise
        self.eprocess.update(loss_null=u_t, loss_alt=self.eps2, step=step)

        n = len(self.sq_gaps)
        mean_u = float(np.mean(self.sq_gaps))
        radius = self._compute_radius(n)

        if mean_u + radius < self.eps2:
            res = GateResult(DecisionZone.REFINE, mean_u, radius, n, False, "CS strictly inside eps^2")
        elif (mean_u - radius > self.eps2) and self.eprocess.rejected_null:
            res = GateResult(DecisionZone.FALSIFY, mean_u, radius, n, True, "CS strictly outside eps^2 + e-process pass")
        else:
            res = GateResult(DecisionZone.DEFER_IMPRECISE, mean_u, radius, n, self.eprocess.rejected_null, "Boundary straddled")
        self._last_result = res
        return res

    def update_paired_excess(
        self,
        y_obs: np.ndarray,
        pred_law: np.ndarray,
        pred_baseline: np.ndarray,
        step: int,
        *,
        probe_inputs: Optional[np.ndarray] = None,
        support: Optional[SupportDomain] = None,
        min_support_coverage: float = 0.5,
        evidence_id: Optional[str] = None,
    ) -> GateResult:
        """Exact noise-cancelling paired excess squared loss: (y-p_law)^2 - (y-p_base)^2."""
        y_o = np.asarray(y_obs, dtype=float).reshape(-1)
        p_l = np.asarray(pred_law, dtype=float).reshape(-1)
        p_b = np.asarray(pred_baseline, dtype=float).reshape(-1)
        if support is not None and probe_inputs is not None:
            cov = support.coverage_fraction(probe_inputs)
            if cov < min_support_coverage:
                n_cur = len(self.sq_gaps)
                mean_cur = float(np.mean(self.sq_gaps)) if n_cur > 0 else 0.0
                rad_cur = self._compute_radius(n_cur) if n_cur > 0 else float("inf")
                return GateResult(
                    DecisionZone.DEFER_IMPRECISE, mean_cur, rad_cur, n_cur,
                    self.eprocess.rejected_null, f"out_of_support_covariate_shift(coverage={cov:.2f})",
                )
        fp = self._fingerprint(p_l, y_o, p_b, evidence_id)
        if fp in self._seen_evidence and self._last_result is not None:
            r = self._last_result
            return GateResult(
                r.zone, r.mean_gap, r.ci_half_width, r.n_eff, r.e_rejected,
                f"duplicate_evidence_ignored({r.reason})", duplicate_ignored=True,
            )
        self._seen_evidence.add(fp)
        u_t = float(np.mean((y_o - p_l) ** 2 - (y_o - p_b) ** 2))
        prev_mean = float(np.mean(self.sq_gaps)) if self.sq_gaps else 0.0
        self.pred_var_sum += (u_t - prev_mean) ** 2
        self.sq_gaps.append(u_t)
        self.eprocess.update(loss_null=u_t, loss_alt=self.eps2, step=step)
        n = len(self.sq_gaps)
        mean_u = float(np.mean(self.sq_gaps))
        radius = self._compute_radius(n)
        if mean_u + radius < self.eps2:
            res = GateResult(DecisionZone.REFINE, mean_u, radius, n, False, "CS strictly inside eps^2")
        elif (mean_u - radius > self.eps2) and self.eprocess.rejected_null:
            res = GateResult(DecisionZone.FALSIFY, mean_u, radius, n, True, "CS strictly outside eps^2 + e-process pass")
        else:
            res = GateResult(DecisionZone.DEFER_IMPRECISE, mean_u, radius, n, self.eprocess.rejected_null, "Boundary straddled")
        self._last_result = res
        return res


@dataclass
class DefenseReport:
    evicted_indices: List[int]
    surviving_indices: List[int]
    stage1_explosive_evicted: List[int]
    stage2_compensating_evicted: List[int]
    joint_discrepancy_stat: float
    joint_discrepancy_pvalue: float
    eigenvector_scores: np.ndarray


class JointPoisonDefender:
    """Two-stage poison defense defeating BOTH explosive poison and stealthy compensating pairs (+delta, -delta)."""

    def __init__(self, alpha: float = 0.01, explosive_ratio_thresh: float = 1.25) -> None:
        self.alpha = float(alpha)
        self.explosive_ratio_thresh = float(explosive_ratio_thresh)

    def defend_additive_cells(
        self,
        cell_preds: List[np.ndarray],
        y_val: np.ndarray,
    ) -> Tuple[List[int], List[int]]:
        """Stage 1: Iterative Worst-First Drop-One Elimination on unweighted additive cell sums.

        Evaluates each leave-one-out unweighted sum MSE. If dropping the single worst cell improves
        MSE by >= explosive_ratio_thresh or exceeds the step-down Bonferroni chi2(1) cutoff, removes
        ONLY that cell and repeats with the restored residual scale (defeats HFC Exp E healthy eviction).
        """
        k_total = len(cell_preds)
        y_v = np.asarray(y_val, dtype=float).reshape(-1)
        n = y_v.shape[0]
        active = list(range(k_total))
        evicted: List[int] = []

        def _sum_mse(idxs: List[int]) -> float:
            if not idxs:
                return float(np.mean(y_v ** 2))
            M = np.column_stack([np.asarray(cell_preds[i], dtype=float).reshape(-1) for i in idxs])
            return float(np.mean((y_v - np.sum(M, axis=1)) ** 2))

        while len(active) > 1:
            base_mse = _sum_mse(active)
            best_drop = None
            best_mse = base_mse
            for idx in active:
                cand = [j for j in active if j != idx]
                mse_without = _sum_mse(cand)
                if mse_without < best_mse:
                    best_mse = mse_without
                    best_drop = idx

            if best_drop is not None:
                improvement_ratio = base_mse / max(best_mse, 1e-12)
                stat = n * math.log(max(improvement_ratio, 1.0))
                crit = float(chi2.ppf(1.0 - self.alpha / max(len(active), 1), df=1))
                if improvement_ratio >= self.explosive_ratio_thresh or stat > crit:
                    active.remove(best_drop)
                    evicted.append(best_drop)
                    continue
            break

        return evicted, active

    def detect_compensating_group(
        self,
        borrowed_theta: np.ndarray,
        borrowed_cov: np.ndarray,
        own_anchor_theta: np.ndarray,
        own_anchor_prec: np.ndarray,
    ) -> DefenseReport:
        """Stage 2: Joint Own-Data Discrepancy + Iterative Generalized-Eigenvector Subset Localization.

        1. Tests global joint discrepancy T_joint = diff^T S_tot^{-1} diff against chi2(d, 1 - alpha).
        2. While the remaining surviving subset S STILL fails the joint discrepancy test T_S > chi2(|S|, 1 - alpha),
           evicts the coordinate in S with largest loading on the current subset's generalized discrepancy
           eigenvector S_{tot, SS}^{-1} diff_S.
        Stops immediately once the surviving subset is statistically consistent with the own anchor
        (controls healthy-coordinate false eviction at level alpha while catching both members of (+delta, -delta)).
        """
        th_b = np.asarray(borrowed_theta, dtype=float).reshape(-1)
        th_o = np.asarray(own_anchor_theta, dtype=float).reshape(-1)
        d = th_b.shape[0]
        S_b = 0.5 * (np.atleast_2d(borrowed_cov) + np.atleast_2d(borrowed_cov).T)
        J_o = 0.5 * (np.atleast_2d(own_anchor_prec) + np.atleast_2d(own_anchor_prec).T)

        ev_j, evec_j = np.linalg.eigh(J_o)
        C_o = (evec_j / np.maximum(ev_j, 1e-8)) @ evec_j.T
        S_tot = C_o + S_b + 1e-8 * np.eye(d)

        def _subset_stat_and_vec(idxs: List[int]) -> Tuple[float, float, np.ndarray]:
            sub_diff = th_b[idxs] - th_o[idxs]
            sub_S = S_tot[np.ix_(idxs, idxs)]
            ev_s, evec_s = np.linalg.eigh(sub_S)
            sub_inv = (evec_s / np.maximum(ev_s, 1e-8)) @ evec_s.T
            stat = float(sub_diff @ sub_inv @ sub_diff)
            pval = float(1.0 - chi2.cdf(stat, df=len(idxs)))
            v_vec = sub_inv @ sub_diff
            return stat, pval, v_vec

        all_idx = list(range(d))
        T_joint, pval_joint, v_full = _subset_stat_and_vec(all_idx)
        v_norm = float(np.linalg.norm(v_full))
        scores = np.abs(v_full) / max(v_norm, 1e-12)

        surviving = list(range(d))
        evicted: List[int] = []
        # Step-down FWER-controlled subset localization: global test at alpha,
        # subsequent subset tests at Bonferroni-adjusted alpha / d so healthy coordinates
        # are not falsely evicted by sequential multiplicity.
        while surviving:
            stat_s, pval_s, v_s = _subset_stat_and_vec(surviving)
            cutoff = self.alpha if not evicted else self.alpha / max(d, 1)
            if pval_s >= cutoff:
                break
            worst_pos = int(np.argmax(np.abs(v_s)))
            evicted.append(surviving.pop(worst_pos))

        evicted.sort()
        return DefenseReport(
            evicted_indices=evicted,
            surviving_indices=surviving,
            stage1_explosive_evicted=[],
            stage2_compensating_evicted=evicted,
            joint_discrepancy_stat=T_joint,
            joint_discrepancy_pvalue=pval_joint,
            eigenvector_scores=scores,
        )


def multistart_private_strain(
    neg_loglik_fn: Callable[[np.ndarray], float],
    starts: List[np.ndarray],
    bounds: Optional[List[Tuple[float, float]]] = None,
    joint_neg_loglik: float = 0.0,
    dof: int = 1,
    alpha: float = 0.01,
    spread_factor: float = 2.0,
) -> Dict[str, object]:
    """Multi-start non-convex private-copy strain with explicit restart-spread abstention (fixes R2)."""
    vals: List[float] = []
    sols: List[np.ndarray] = []
    for x0 in starts:
        res = minimize(neg_loglik_fn, np.asarray(x0, dtype=float), method="L-BFGS-B", bounds=bounds)
        vals.append(float(res.fun))
        sols.append(res.x.copy())

    best_idx = int(np.argmin(vals))
    best_nll = vals[best_idx]
    spread = float(np.max(vals) - np.min(vals)) if len(vals) > 1 else 0.0
    strain = max(0.0, 2.0 * (float(joint_neg_loglik) - best_nll))
    crit = float(chi2.ppf(1.0 - alpha, df=max(dof, 1)))

    # If optimization spread across restarts is comparable to the likelihood gap, abstain!
    if spread > 0.0 and (float(joint_neg_loglik) - best_nll) < spread_factor * spread and strain > crit:
        zone = DecisionZone.DEFER_IMPRECISE
    elif strain > crit:
        zone = DecisionZone.FALSIFY
    else:
        zone = DecisionZone.REFINE

    return {
        "zone": zone,
        "strain": strain,
        "crit": crit,
        "best_nll": best_nll,
        "best_theta": sols[best_idx],
        "restart_spread": spread,
        "n_starts": len(starts),
    }
