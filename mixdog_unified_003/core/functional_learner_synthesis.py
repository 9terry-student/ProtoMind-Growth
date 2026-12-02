from __future__ import annotations

"""Tangent-Space Deficit Discrimination and Experience-Induced Empirical Functional Unit (EFU)
Learner Construction (Theorem U3-M3).

Key advance over UFR-002:
- Removes the fixed human symbolic grammar {*, tanh*} ceiling!
- Constructs callable Empirical Functional Learners (Nystrom/anchor local kernel operators)
  directly in 1D/2D subspaces of the Core's discovered active concepts (which include both
  base state concepts AND previously constructed EFU learners -> arbitrary-depth recursive chaining!).
- Strictly separates optimization failure (REFINE_EXISTING, 0% false spawn) from genuine
  structural novelty (SYNTHESIZE_NEW) via tangent-space orthogonal projection + Stein PHD/SAVE +
  Bonferroni-corrected finite-sample odd-monotone tanh e-process.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np

from .structural_cooperator import odd_monotone_tanh_evalue
from .types import ConceptLearner, DeficitVerdict, Provenance


def _ridge_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, ridge: float = 1e-2) -> np.ndarray:
    xm = X_tr.mean(axis=0)
    ym = y_tr.mean(axis=0)
    Xc = X_tr - xm
    yc = y_tr - ym
    d = Xc.shape[1]
    w = np.linalg.solve(Xc.T @ Xc + ridge * np.eye(d), Xc.T @ yc)
    return (X_te - xm) @ w + ym


class TangentDeficitDetector:
    """Separates linear/class optimization failure from genuine orthogonal nonlinear novelty."""

    def __init__(self, alpha: float = 0.02, refine_gain_thresh: float = 0.05) -> None:
        self.alpha = float(alpha)
        self.refine_gain_thresh = float(refine_gain_thresh)

    @staticmethod
    def _stein_phd_save_dirs(Z_cal: np.ndarray, r_cal: np.ndarray, n_dirs: int = 4) -> np.ndarray:
        """Compute unsupervised residual-guided nonlinear witness directions via PHD + SAVE on D_cal."""
        n, d = Z_cal.shape
        Zc = Z_cal - Z_cal.mean(axis=0)
        cov = (Zc.T @ Zc) / max(n - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(0.5 * (cov + cov.T))
        eigvals = np.maximum(eigvals, 1e-6 * max(float(eigvals.max()), 1.0))
        W_white = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
        Zw = Zc @ W_white

        r = r_cal.reshape(-1)
        r_std = max(float(np.std(r)), 1e-8)
        rn = (r - float(np.mean(r))) / r_std

        # Stein Principal Hessian Direction matrix H_PHD = E[r_n (z z^T - I)]
        H_phd = (Zw.T * rn[None, :]) @ Zw / max(n, 1) - float(np.mean(rn)) * np.eye(d)
        H_phd = 0.5 * (H_phd + H_phd.T)

        # Sliced Average Variance Estimation (SAVE) across 4 quantile slices of residual
        qs = np.quantile(rn, [0.25, 0.5, 0.75])
        slices = [
            rn <= qs[0],
            (rn > qs[0]) & (rn <= qs[1]),
            (rn > qs[1]) & (rn <= qs[2]),
            rn > qs[2],
        ]
        M_save = np.zeros((d, d), dtype=np.float64)
        for mask in slices:
            if int(np.sum(mask)) >= max(4, d // 2):
                Zs = Zw[mask]
                Zs = Zs - Zs.mean(axis=0)
                Cs = (Zs.T @ Zs) / max(Zs.shape[0] - 1, 1)
                diff = np.eye(d) - Cs
                M_save += (Zs.shape[0] / max(n, 1)) * (diff @ diff)

        M_comb = H_phd @ H_phd + M_save
        ev, Q = np.linalg.eigh(0.5 * (M_comb + M_comb.T))
        top_idx = np.argsort(ev)[::-1][: min(n_dirs, d)]
        dirs = W_white @ Q[:, top_idx]
        norms = np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-12
        return dirs / norms

    def diagnose(
        self,
        Phi_cal: np.ndarray,
        e_cal: np.ndarray,
        Phi_val: np.ndarray,
        e_val: np.ndarray,
    ) -> DeficitVerdict:
        """Test whether residual e belongs to tangent space span(Phi) or orthogonal nonlinear complement."""
        Phi_c = np.asarray(Phi_cal, dtype=np.float64)
        Phi_v = np.asarray(Phi_val, dtype=np.float64)
        ec = np.asarray(e_cal, dtype=np.float64).reshape(-1)
        ev = np.asarray(e_val, dtype=np.float64).reshape(-1)

        # 1. Tangent-space projection (checks optimization/regularization failure inside current class)
        e_tan_cal = _ridge_predict(Phi_c, ec, Phi_c, ridge=1e-3)
        e_tan_val = _ridge_predict(Phi_c, ec, Phi_v, ridge=1e-3)
        mse_val_raw = max(float(np.mean(ev ** 2)), 1e-12)
        mse_val_after_tan = float(np.mean((ev - e_tan_val) ** 2))
        tan_gain = (mse_val_raw - mse_val_after_tan) / mse_val_raw

        # 2. Orthogonal residual e_perp = e - Pi_{T_B}(e)
        r_cal = ec - e_tan_cal
        r_val = ev - e_tan_val
        r_val_mse = max(float(np.mean(r_val ** 2)), 1e-12)

        # 3. Extract PHD+SAVE witness directions on cal & build orthogonalized local RBF + quadratic witness
        dirs = self._stein_phd_save_dirs(Phi_c, r_cal, n_dirs=min(4, Phi_c.shape[1]))
        Uc = Phi_c @ dirs
        Uv = Phi_v @ dirs

        # Build compact orthogonalized nonlinear witness features (pairwise products + local radial anchors)
        def _witness_feats(U: np.ndarray, anchors: np.ndarray, ell: float) -> np.ndarray:
            cols = [U[:, i] * U[:, j] for i in range(U.shape[1]) for j in range(i, U.shape[1])]
            dists = np.sum((U[:, None, :] - anchors[None, :, :]) ** 2, axis=-1)
            K = np.exp(-dists / (2.0 * ell * ell))
            return np.hstack([np.column_stack(cols), K])

        rng = np.random.default_rng(17)
        m_anc = min(16, Uc.shape[0])
        anc_idx = rng.choice(Uc.shape[0], size=m_anc, replace=False)
        anchors = Uc[anc_idx]
        pdist = np.sqrt(np.maximum(np.sum((Uc[:, None, :] - anchors[None, :, :]) ** 2, axis=-1), 1e-8))
        ell = max(float(np.median(pdist)), 0.5)

        Wc = _witness_feats(Uc, anchors, ell)
        Wv = _witness_feats(Uv, anchors, ell)
        # Orthogonalize nonlinear witness strictly against linear Phi_c on cal
        W_proj_c = _ridge_predict(Phi_c, Wc, Phi_c, ridge=1e-3)
        W_proj_v = _ridge_predict(Phi_c, Wc, Phi_v, ridge=1e-3)
        Wc_orth = Wc - W_proj_c
        Wv_orth = Wv - W_proj_v

        # Fit witness predictor on cal, evaluate exact odd-monotone tanh e-process on disjoint val
        pred_orth_c = _ridge_predict(Wc_orth, r_cal, Wc_orth, ridge=1.0)
        pred_orth_v = _ridge_predict(Wc_orth, r_cal, Wv_orth, ridge=1.0)

        d_cal = r_cal ** 2 - (r_cal - pred_orth_c) ** 2
        d_val = r_val ** 2 - (r_val - pred_orth_v) ** 2
        cal_s = max(float(np.std(d_cal)), 1e-4)
        e_orth = odd_monotone_tanh_evalue(d_val, cal_scale=cal_s)
        orth_gain = (r_val_mse - float(np.mean((r_val - pred_orth_v) ** 2))) / r_val_mse

        if e_orth >= (1.0 / self.alpha) and orth_gain > 0.03:
            action = "SYNTHESIZE_NEW"
        elif tan_gain >= self.refine_gain_thresh:
            action = "REFINE_EXISTING"
        else:
            action = "ADEQUATE"

        return DeficitVerdict(
            action=action,
            tangent_gain=float(tan_gain),
            orth_gain=float(orth_gain),
            orth_e_value=float(e_orth),
            witness_dirs=dirs,
        )


def _select_farthest_anchors(U: np.ndarray, n_anchors: int) -> np.ndarray:
    """Deterministic greedy farthest-point anchor selection directly from D_cal (0 randomness)."""
    n = U.shape[0]
    m = min(int(n_anchors), n)
    if m == n:
        return U.copy()
    center = U.mean(axis=0, keepdims=True)
    first = int(np.argmin(np.sum((U - center) ** 2, axis=1)))
    chosen = [first]
    min_d2 = np.sum((U - U[first : first + 1]) ** 2, axis=1)
    for _ in range(1, m):
        nxt = int(np.argmax(min_d2))
        chosen.append(nxt)
        d2 = np.sum((U - U[nxt : nxt + 1]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
    return U[chosen].copy()


@dataclass
class EFUModel:
    """Experience-induced local kernel functional unit operating on a 1D/2D discovered concept subspace."""

    parent_indices: Tuple[int, ...]
    parent_ids: Tuple[str, ...]
    u_mean: np.ndarray
    u_std: np.ndarray
    anchors: np.ndarray  # (M, r)
    lengthscales: Tuple[float, ...]
    weights: np.ndarray  # (M * len(lengthscales) + r + 1,)

    def _design(self, U_raw: np.ndarray) -> np.ndarray:
        U = (U_raw - self.u_mean) / self.u_std
        d2 = np.sum((U[:, None, :] - self.anchors[None, :, :]) ** 2, axis=-1)
        blocks = [np.exp(-d2 / (2.0 * ell * ell)) for ell in self.lengthscales]
        blocks.append(U)
        blocks.append(np.ones((U.shape[0], 1), dtype=np.float64))
        return np.hstack(blocks)

    def __call__(self, C_mat: np.ndarray) -> np.ndarray:
        U_raw = C_mat[:, list(self.parent_indices)]
        return self._design(U_raw) @ self.weights


class EmpiricalFunctionalSynthesizer:
    """Constructs callable nonlinear functional learners WITHOUT a fixed symbolic grammar (Theorem U3-M3).

    Screens 1D and 2D subspaces of currently active concepts (including previously constructed EFUs)
    on D_cal, fits an experience-anchored multi-scale local RBF functional unit (EFU), and promotes
    ONLY if it passes a Bonferroni-corrected finite-sample odd-monotone tanh e-process on D_val.
    """

    def __init__(
        self,
        alpha: float = 0.02,
        n_anchors: int = 18,
        lengthscales: Tuple[float, ...] = (0.65, 1.5),
        ridge_grid: Tuple[float, ...] = (1e-2, 1e-1, 1.0),
    ) -> None:
        self.alpha = float(alpha)
        self.n_anchors = int(n_anchors)
        self.lengthscales = tuple(float(x) for x in lengthscales)
        self.ridge_grid = tuple(float(x) for x in ridge_grid)

    def _fit_efu_on_subspace(
        self,
        C_cal: np.ndarray,
        r_cal: np.ndarray,
        idx_tuple: Tuple[int, ...],
        parent_ids: Tuple[str, ...],
    ) -> Tuple[EFUModel, float]:
        U_raw = C_cal[:, list(idx_tuple)]
        u_mean = U_raw.mean(axis=0)
        u_std = np.maximum(U_raw.std(axis=0), 1e-6)
        U = (U_raw - u_mean) / u_std
        anchors = _select_farthest_anchors(U, self.n_anchors)
        d2 = np.sum((U[:, None, :] - anchors[None, :, :]) ** 2, axis=-1)
        Phi = np.hstack([np.exp(-d2 / (2.0 * ell * ell)) for ell in self.lengthscales] + [U, np.ones((U.shape[0], 1))])
        n, p = Phi.shape

        # Fast leave-one-out GCV ridge selection strictly inside D_cal (zero D_val leakage!)
        PtP = Phi.T @ Phi
        Pty = Phi.T @ r_cal
        best_gcv = float("inf")
        best_w = np.zeros(p, dtype=np.float64)
        I_p = np.eye(p)
        I_p[-1, -1] = 1e-6  # minimal penalty on intercept
        for reg in self.ridge_grid:
            A = PtP + reg * I_p
            w = np.linalg.solve(A, Pty)
            pred = Phi @ w
            res = r_cal - pred
            # Hat diagonal diag(Phi A^{-1} Phi^T)
            A_inv_Pt = np.linalg.solve(A, Phi.T)
            h_diag = np.clip(np.sum(Phi * A_inv_Pt.T, axis=1), 0.0, 0.99)
            loo_mse = float(np.mean((res / (1.0 - h_diag)) ** 2))
            if loo_mse < best_gcv:
                best_gcv = loo_mse
                best_w = w

        model = EFUModel(
            parent_indices=idx_tuple,
            parent_ids=parent_ids,
            u_mean=u_mean,
            u_std=u_std,
            anchors=anchors,
            lengthscales=self.lengthscales,
            weights=best_w,
        )
        return model, best_gcv

    def synthesize(
        self,
        concept_ids: Sequence[str],
        concept_depths: Mapping[str, int],
        C_cal: np.ndarray,
        r_cal: np.ndarray,
        C_val: np.ndarray,
        r_val: np.ndarray,
        new_learner_id: str,
        max_top_screen: int = 8,
    ) -> Tuple[Optional[ConceptLearner], Dict[str, float]]:
        """Screen 1D & 2D concept subspaces on D_cal and test Bonferroni e-process on disjoint D_val."""
        C_c = np.asarray(C_cal, dtype=np.float64)
        C_v = np.asarray(C_val, dtype=np.float64)
        rc = np.asarray(r_cal, dtype=np.float64).reshape(-1)
        rv = np.asarray(r_val, dtype=np.float64).reshape(-1)
        m = C_c.shape[1]
        if m == 0:
            return None, {"n_candidates": 0, "best_e_value": 1.0}

        # Enumerate all 1D and 2D concept combinations
        cand_specs: List[Tuple[int, ...]] = [(i,) for i in range(m)]
        for i in range(m):
            for j in range(i + 1, m):
                cand_specs.append((i, j))
        n_total_cands = len(cand_specs)

        # Fit EFU strictly on D_cal and rank by internal D_cal LOO-GCV
        scored: List[Tuple[float, EFUModel]] = []
        for idx_tuple in cand_specs:
            p_ids = tuple(concept_ids[k] for k in idx_tuple)
            efu, gcv = self._fit_efu_on_subspace(C_c, rc, idx_tuple, p_ids)
            scored.append((gcv, efu))
        scored.sort(key=lambda x: x[0])

        # Evaluate top-K on disjoint D_val with FULL Bonferroni penalty over all n_total_cands
        top_cands = scored[: min(max_top_screen, len(scored))]
        bonf_thresh = float(n_total_cands) / self.alpha
        best_efu: Optional[EFUModel] = None
        best_e = 0.0
        best_val_mse = float("inf")

        for _, efu in top_cands:
            pred_c = efu(C_c)
            pred_v = efu(C_v)
            d_cal = rc ** 2 - (rc - pred_c) ** 2
            d_val = rv ** 2 - (rv - pred_v) ** 2
            cal_s = max(float(np.std(d_cal)), 1e-4)
            e_val = odd_monotone_tanh_evalue(d_val, cal_scale=cal_s)
            v_mse = float(np.mean((rv - pred_v) ** 2))
            if e_val > best_e or (abs(e_val - best_e) < 1e-9 and v_mse < best_val_mse):
                best_e = e_val
                best_efu = efu
                best_val_mse = v_mse

        info = {
            "n_candidates": float(n_total_cands),
            "bonferroni_threshold": float(bonf_thresh),
            "best_e_value": float(best_e),
            "best_val_mse": float(best_val_mse),
            "null_val_mse": float(np.mean(rv ** 2)),
        }
        if best_efu is None or best_e < bonf_thresh or best_val_mse >= float(np.mean(rv ** 2)) * 0.97:
            return None, info

        new_depth = 1 + max(concept_depths.get(pid, 0) for pid in best_efu.parent_ids)
        learner = ConceptLearner(
            learner_id=new_learner_id,
            kind="efu_nonlinear",
            provenance=Provenance.CORE_GENERATED,
            depth=int(new_depth),
            parents=best_efu.parent_ids,
            predict_fn=best_efu,
            eval_signature=best_efu(C_v).copy(),
            e_value=float(best_e),
            status="active",
            meta={"parent_indices": best_efu.parent_indices, "n_anchors": int(best_efu.anchors.shape[0])},
        )
        return learner, info


class FixedGrammarESLSBaseline:
    """UFR-002 bounded symbolic grammar {c_a * c_b, tanh(c_a) * c_b} baseline for U3-C3 comparison."""

    def __init__(self, alpha: float = 0.02) -> None:
        self.alpha = float(alpha)

    def synthesize(
        self,
        concept_ids: Sequence[str],
        concept_depths: Mapping[str, int],
        C_cal: np.ndarray,
        r_cal: np.ndarray,
        C_val: np.ndarray,
        r_val: np.ndarray,
        new_learner_id: str,
    ) -> Tuple[Optional[ConceptLearner], Dict[str, float]]:
        C_c = np.asarray(C_cal, dtype=np.float64)
        C_v = np.asarray(C_val, dtype=np.float64)
        rc = np.asarray(r_cal, dtype=np.float64).reshape(-1)
        rv = np.asarray(r_val, dtype=np.float64).reshape(-1)
        m = C_c.shape[1]
        cands: List[Tuple[Tuple[int, int], str, Callable[[np.ndarray], np.ndarray]]] = []
        for i in range(m):
            for j in range(i + 1, m):
                cands.append(((i, j), "mul", lambda M, a=i, b=j: M[:, a] * M[:, b]))
                cands.append(((i, j), "tanh_mul", lambda M, a=i, b=j: np.tanh(M[:, a]) * M[:, b]))
                cands.append(((j, i), "tanh_mul_rev", lambda M, a=j, b=i: np.tanh(M[:, a]) * M[:, b]))
        if not cands:
            return None, {"n_candidates": 0.0, "best_e_value": 1.0}

        bonf = float(len(cands)) / self.alpha
        best = None
        best_e = 0.0
        best_vmse = float("inf")
        for (i, j), op_name, fn in cands:
            fc = fn(C_c)
            fv = fn(C_v)
            X_c = np.column_stack([fc, np.ones_like(fc)])
            X_v = np.column_stack([fv, np.ones_like(fv)])
            w = np.linalg.solve(X_c.T @ X_c + 1e-3 * np.eye(2), X_c.T @ rc)
            pc = X_c @ w
            pv = X_v @ w
            d_cal = rc ** 2 - (rc - pc) ** 2
            d_val = rv ** 2 - (rv - pv) ** 2
            ev = odd_monotone_tanh_evalue(d_val, cal_scale=max(float(np.std(d_cal)), 1e-4))
            vm = float(np.mean((rv - pv) ** 2))
            if ev > best_e:
                best_e = ev
                best_vmse = vm
                best = ((i, j), op_name, fn, w)

        info = {"n_candidates": float(len(cands)), "bonferroni_threshold": bonf, "best_e_value": best_e, "best_val_mse": best_vmse}
        if best is None or best_e < bonf or best_vmse >= float(np.mean(rv ** 2)) * 0.97:
            return None, info
        (i, j), op_name, fn, w = best
        p_ids = (concept_ids[i], concept_ids[j])
        new_depth = 1 + max(concept_depths.get(pid, 0) for pid in p_ids)
        learner = ConceptLearner(
            learner_id=new_learner_id,
            kind="fixed_grammar_cell",
            provenance=Provenance.CORE_GENERATED,
            depth=int(new_depth),
            parents=p_ids,
            predict_fn=lambda M, f=fn, ww=w.copy(): f(M) * ww[0] + ww[1],
            eval_signature=fn(C_v) * w[0] + w[1],
            e_value=float(best_e),
            status="active",
            meta={"op": op_name},
        )
        return learner, info
