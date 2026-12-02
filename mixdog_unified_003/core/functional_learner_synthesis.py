from __future__ import annotations

"""Construct-then-certify functional learner synthesis (UFR-003 Phase B).

- TangentDeficitDetector: certifies whether a residual is predictable inside the linear span of existing
  knowledge (REFINE_EXISTING) and returns the remainder on which construction is attempted.
- knowledge_conditioned_directions: recursive-feature-machine AGOP directions of the residual over the
  state coordinates, computed in coordinates augmented by the outputs of existing learners, so discovered
  directions are conditioned on what the Core already knows.
- EmpiricalFunctionalSynthesizer: fits experience-anchored kernel units (EFUs) on candidate 1D/2D subspaces
  (discovered directions, existing atoms, atom pairs, atom x direction) on D_cal and promotes only under a
  Bonferroni-corrected e-value on D_val. The same function class both detects the deficit and constructs.
- FixedGrammarESLSBaseline: the UFR-002 bounded grammar {c_a c_b, tanh(c_a) c_b} over the same inputs.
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
    """Certifies whether the residual is predictable inside the linear span of existing knowledge."""

    def __init__(self, alpha: float = 0.02, refine_gain_thresh: float = 0.05) -> None:
        self.alpha = float(alpha)
        self.refine_gain_thresh = float(refine_gain_thresh)

    def diagnose(
        self,
        Phi_cal: np.ndarray,
        e_cal: np.ndarray,
        Phi_val: np.ndarray,
        e_val: np.ndarray,
    ) -> DeficitVerdict:
        ec = np.asarray(e_cal, dtype=np.float64).reshape(-1)
        ev = np.asarray(e_val, dtype=np.float64).reshape(-1)
        Phi_c = np.asarray(Phi_cal, dtype=np.float64)
        if Phi_c.ndim != 2 or Phi_c.shape[1] == 0:
            return DeficitVerdict("ADEQUATE", 0.0, 1.0)
        Phi_v = np.asarray(Phi_val, dtype=np.float64)
        t_cal = _ridge_predict(Phi_c, ec, Phi_c, ridge=1e-3)
        t_val = _ridge_predict(Phi_c, ec, Phi_v, ridge=1e-3)
        d_cal = ec ** 2 - (ec - t_cal) ** 2
        d_val = ev ** 2 - (ev - t_val) ** 2
        e_tan = odd_monotone_tanh_evalue(d_val, cal_scale=max(float(np.std(d_cal)), 1e-4))
        gain = 1.0 - float(np.mean((ev - t_val) ** 2)) / max(float(np.mean(ev ** 2)), 1e-12)
        action = "REFINE_EXISTING" if (e_tan >= 1.0 / self.alpha and gain >= self.refine_gain_thresh) else "ADEQUATE"
        return DeficitVerdict(action, float(gain), float(e_tan))


def _nuisance_reference(
    nuisance_cal: Optional[np.ndarray], nuisance_val: Optional[np.ndarray], rc: np.ndarray, rv: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """D_cal-centred nuisance blocks and the nuisance-only linear prediction q on D_cal and D_val."""
    if nuisance_cal is None or np.asarray(nuisance_cal).shape[1] == 0:
        m = float(np.mean(rc))
        return np.zeros((rc.size, 0)), np.zeros((rv.size, 0)), np.full_like(rc, m), np.full_like(rv, m)
    N_c = np.asarray(nuisance_cal, dtype=np.float64)
    N_v = np.asarray(nuisance_val, dtype=np.float64)
    n_mean = N_c.mean(axis=0)
    N_c, N_v = N_c - n_mean, N_v - n_mean
    return N_c, N_v, _ridge_predict(N_c, rc, N_c, ridge=1e-3), _ridge_predict(N_c, rc, N_v, ridge=1e-3)


def _sqdist(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    return np.maximum(np.sum(X * X, axis=1)[:, None] + np.sum(Y * Y, axis=1)[None, :] - 2.0 * X @ Y.T, 0.0)


def _kernel_agop(X: np.ndarray, r: np.ndarray, M: np.ndarray, ridge_grid: Sequence[float]) -> np.ndarray:
    """Average gradient outer product of a LOO-tuned Mahalanobis-RBF kernel ridge fit (one RFM step)."""
    L = np.linalg.cholesky(M + 1e-9 * np.eye(M.shape[0]))
    Xm = X @ L
    D2 = _sqdist(Xm, Xm)
    ell2 = float(np.median(D2[D2 > 0]))
    K = np.exp(-D2 / (2.0 * ell2))
    rc = r - float(np.mean(r))
    best_loo, best_a = float("inf"), np.zeros_like(rc)
    for lam in ridge_grid:
        A_inv = np.linalg.inv(K + float(lam) * np.eye(K.shape[0]))
        a = A_inv @ rc
        loo = float(np.mean((a / np.diag(A_inv)) ** 2))
        if loo < best_loo:
            best_loo, best_a = loo, a
    KA = K * best_a[None, :]
    G = ((KA @ Xm - KA.sum(axis=1, keepdims=True) * Xm) / ell2) @ L.T
    M_new = G.T @ G / X.shape[0]
    return M_new * (X.shape[1] / max(float(np.trace(M_new)), 1e-12))


def knowledge_conditioned_directions(
    X: np.ndarray,
    r: np.ndarray,
    coord_idx: Sequence[int],
    n_dirs: int = 2,
    iters: int = 3,
    max_n: int = 600,
    seed: int = 0,
    ridge_grid: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0),
) -> np.ndarray:
    """Top AGOP directions of r restricted to the coordinate block, from an RFM over all columns of X.

    Columns outside `coord_idx` (existing learner outputs) take part in the kernel fit, so the
    coordinate-block directions describe what the residual needs beyond existing knowledge.
    Returns a (X.shape[1], k) matrix that is zero outside `coord_idx`.
    """
    X = np.asarray(X, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64).reshape(-1)
    idx = np.arange(X.shape[0])
    if idx.size > max_n:
        idx = np.random.default_rng(int(seed)).choice(idx.size, size=int(max_n), replace=False)
    Xs, rs = X[idx], r[idx]
    M = np.eye(X.shape[1])
    for _ in range(int(iters) + 1):
        M = _kernel_agop(Xs, rs, M, ridge_grid)
    ci = np.asarray(list(coord_idx), dtype=int)
    _, V = np.linalg.eigh(M[np.ix_(ci, ci)])
    k = min(int(n_dirs), ci.size)
    D = np.zeros((X.shape[1], k), dtype=np.float64)
    D[ci, :] = V[:, ::-1][:, :k]
    return D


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
    """Experience-anchored kernel unit on a 1D/2D linear projection of its named inputs."""

    input_ids: Tuple[str, ...]
    in_mean: np.ndarray
    in_std: np.ndarray
    proj: np.ndarray  # (len(input_ids), k)
    u_mean: np.ndarray
    u_std: np.ndarray
    anchors: np.ndarray  # (M, k)
    lengthscales: Tuple[float, ...]
    weights: np.ndarray

    def _design(self, X_in: np.ndarray) -> np.ndarray:
        U = (((np.asarray(X_in, dtype=np.float64) - self.in_mean) / self.in_std) @ self.proj - self.u_mean) / self.u_std
        d2 = _sqdist(U, self.anchors)
        blocks = [np.exp(-d2 / (2.0 * ell * ell)) for ell in self.lengthscales]
        return np.hstack(blocks + [U, np.ones((U.shape[0], 1), dtype=np.float64)])

    def __call__(self, X_in: np.ndarray) -> np.ndarray:
        return self._design(X_in) @ self.weights


class EmpiricalFunctionalSynthesizer:
    """Construct-then-certify synthesis of EFUs without a fixed symbolic grammar.

    Candidate subspaces: each discovered direction, the discovered pair, each atom, each atom pair, and
    each atom x direction. Every candidate is fitted on D_cal (ridge by LOO) and scored by the odd-monotone
    e-value on D_val; the best is promoted only if it clears the Bonferroni threshold n_candidates / alpha.
    """

    def __init__(
        self,
        alpha: float = 0.02,
        n_anchors: int = 18,
        lengthscales: Tuple[float, ...] = (0.65, 1.5),
        ridge_grid: Tuple[float, ...] = (1e-2, 1e-1, 1.0),
        n_dirs: int = 2,
        rfm_iters: int = 3,
        rfm_max_n: int = 600,
    ) -> None:
        self.alpha = float(alpha)
        self.n_anchors = int(n_anchors)
        self.lengthscales = tuple(float(x) for x in lengthscales)
        self.ridge_grid = tuple(float(x) for x in ridge_grid)
        self.n_dirs = int(n_dirs)
        self.rfm_iters = int(rfm_iters)
        self.rfm_max_n = int(rfm_max_n)

    def _fit_efu(
        self,
        C_cal: np.ndarray,
        r_cal: np.ndarray,
        rows: np.ndarray,
        proj: np.ndarray,
        ids: Sequence[str],
        mean: np.ndarray,
        std: np.ndarray,
        N_cal: np.ndarray,
    ) -> Tuple[EFUModel, np.ndarray]:
        """Joint ridge of r on [EFU design, nuisance N] (LOO-selected); returns the EFU and the nuisance weights."""
        U = ((C_cal[:, rows] - mean[rows]) / std[rows]) @ proj
        u_mean = U.mean(axis=0)
        u_std = np.maximum(U.std(axis=0), 1e-6)
        anchors = _select_farthest_anchors((U - u_mean) / u_std, self.n_anchors)
        model = EFUModel(
            input_ids=tuple(ids[i] for i in rows),
            in_mean=mean[rows].copy(),
            in_std=std[rows].copy(),
            proj=proj.copy(),
            u_mean=u_mean,
            u_std=u_std,
            anchors=anchors,
            lengthscales=self.lengthscales,
            weights=np.zeros(0),
        )
        Phi_e = model._design(C_cal[:, rows])
        k = Phi_e.shape[1]
        Phi = np.hstack([Phi_e, N_cal])
        I_p = np.eye(Phi.shape[1])
        I_p[k - 1, k - 1] = 1e-6
        PtP, Pty = Phi.T @ Phi, Phi.T @ r_cal
        best_loo, best_w = float("inf"), np.zeros(Phi.shape[1])
        for reg in self.ridge_grid:
            A = PtP + reg * I_p
            w = np.linalg.solve(A, Pty)
            h = np.clip(np.sum(Phi * np.linalg.solve(A, Phi.T).T, axis=1), 0.0, 0.99)
            loo = float(np.mean(((r_cal - Phi @ w) / (1.0 - h)) ** 2))
            if loo < best_loo:
                best_loo, best_w = loo, w
        model.weights = best_w[:k]
        return model, best_w[k:]

    def synthesize(
        self,
        concept_ids: Sequence[str],
        concept_depths: Mapping[str, int],
        C_cal: np.ndarray,
        r_cal: np.ndarray,
        C_val: np.ndarray,
        r_val: np.ndarray,
        new_learner_id: str,
        coord_ids: Optional[Sequence[str]] = None,
        atom_ids: Optional[Sequence[str]] = None,
        nuisance_cal: Optional[np.ndarray] = None,
        nuisance_val: Optional[np.ndarray] = None,
        seed: int = 0,
    ) -> Tuple[Optional[ConceptLearner], Dict[str, float]]:
        """`coord_ids`: columns searched for oblique directions; `atom_ids`: existing units usable as axes.

        Both default to all columns. Parents of the new learner are the atoms among its inputs.
        Certification is relative to the nuisance-only linear fit (existing knowledge): each candidate is
        fitted jointly with the nuisance columns and must beat the nuisance-only prediction on D_val.
        Directions come from two RFMs: over the coordinates alone and over all columns (knowledge-conditioned).
        """
        ids = list(concept_ids)
        C_c = np.asarray(C_cal, dtype=np.float64)
        C_v = np.asarray(C_val, dtype=np.float64)
        rc = np.asarray(r_cal, dtype=np.float64).reshape(-1)
        rv = np.asarray(r_val, dtype=np.float64).reshape(-1)
        p = len(ids)
        coord = list(range(p)) if coord_ids is None else [ids.index(c) for c in coord_ids]
        atoms = list(range(p)) if atom_ids is None else [ids.index(a) for a in atom_ids]
        mean = C_c.mean(axis=0)
        std = np.maximum(C_c.std(axis=0), 1e-6)

        N_c, N_v, q_c, q_v = _nuisance_reference(nuisance_cal, nuisance_val, rc, rv)

        X_c = (C_c - mean) / std
        eye = np.eye(p)
        dir_sets: List[np.ndarray] = []
        if coord:
            sub = knowledge_conditioned_directions(
                X_c[:, coord], rc - q_c, list(range(len(coord))), n_dirs=self.n_dirs, iters=self.rfm_iters, max_n=self.rfm_max_n, seed=seed
            )
            D_coord = np.zeros((p, sub.shape[1]))
            D_coord[coord, :] = sub
            dir_sets.append(D_coord)
            if len(coord) < p:
                dir_sets.append(
                    knowledge_conditioned_directions(
                        X_c, rc, coord, n_dirs=self.n_dirs, iters=self.rfm_iters, max_n=self.rfm_max_n, seed=seed
                    )
                )
        cands: List[np.ndarray] = []
        for D in dir_sets:
            cands += [D[:, [j]] for j in range(D.shape[1])]
            if D.shape[1] >= 2:
                cands.append(D[:, :2])
        for i, a in enumerate(atoms):
            cands.append(eye[:, [a]])
            cands += [eye[:, [a, b]] for b in atoms[i + 1:]]
            for D in dir_sets:
                cands += [np.column_stack([eye[:, a], D[:, j]]) for j in range(D.shape[1])]

        thresh = float(len(cands)) / self.alpha
        null_mse = float(np.mean((rv - q_v) ** 2))
        best: Optional[Tuple[float, float, EFUModel, np.ndarray]] = None
        for P in cands:
            rows = np.flatnonzero(np.any(np.abs(P) > 0.0, axis=1))
            model, w_n = self._fit_efu(C_c, rc, rows, P[rows], ids, mean, std, N_c)
            pc = model(C_c[:, rows]) + N_c @ w_n
            pv = model(C_v[:, rows]) + N_v @ w_n
            d_cal = (rc - q_c) ** 2 - (rc - pc) ** 2
            d_val = (rv - q_v) ** 2 - (rv - pv) ** 2
            e = odd_monotone_tanh_evalue(d_val, cal_scale=max(float(np.std(d_cal)), 1e-4))
            v_mse = float(np.mean((rv - pv) ** 2))
            if best is None or e > best[0] or (e == best[0] and v_mse < best[1]):
                best = (e, v_mse, model, rows)

        info = {
            "n_candidates": float(len(cands)),
            "bonferroni_threshold": thresh,
            "best_e_value": 1.0 if best is None else float(best[0]),
            "best_val_mse": float("inf") if best is None else float(best[1]),
            "null_val_mse": null_mse,
        }
        if best is None or best[0] < thresh or best[1] >= 0.97 * null_mse:
            return None, info

        e_best, _, model, rows = best
        parents = tuple(ids[i] for i in rows if i in atoms)
        learner = ConceptLearner(
            learner_id=new_learner_id,
            kind="efu_nonlinear",
            provenance=Provenance.CORE_GENERATED,
            depth=1 + max((int(concept_depths.get(pid, 0)) for pid in parents), default=0),
            parents=parents,
            input_ids=model.input_ids,
            predict_fn=model,
            eval_signature=model(C_v[:, rows]).copy(),
            e_value=float(e_best),
            status="active",
            meta={"subspace_dim": int(model.proj.shape[1]), "n_candidates": len(cands)},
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
        atom_ids: Optional[Sequence[str]] = None,
        nuisance_cal: Optional[np.ndarray] = None,
        nuisance_val: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[ConceptLearner], Dict[str, float]]:
        """Grammar cells over all column pairs; parents are the atoms among the two inputs (default: all).

        Certified relative to the nuisance-only linear fit, as in EmpiricalFunctionalSynthesizer.
        """
        ids = list(concept_ids)
        atoms = set(ids if atom_ids is None else atom_ids)
        C_c = np.asarray(C_cal, dtype=np.float64)
        C_v = np.asarray(C_val, dtype=np.float64)
        rc = np.asarray(r_cal, dtype=np.float64).reshape(-1)
        rv = np.asarray(r_val, dtype=np.float64).reshape(-1)
        N_c, N_v, q_c, q_v = _nuisance_reference(nuisance_cal, nuisance_val, rc, rv)
        m = C_c.shape[1]
        ops: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
            "mul": lambda U: U[:, 0] * U[:, 1],
            "tanh_mul": lambda U: np.tanh(U[:, 0]) * U[:, 1],
        }
        cands: List[Tuple[Tuple[int, int], str]] = []
        for i in range(m):
            for j in range(i + 1, m):
                cands += [((i, j), "mul"), ((i, j), "tanh_mul"), ((j, i), "tanh_mul")]
        if not cands:
            return None, {"n_candidates": 0.0, "best_e_value": 1.0}

        bonf = float(len(cands)) / self.alpha
        best = None
        best_e = 0.0
        best_vmse = float("inf")
        for (i, j), op_name in cands:
            fn = ops[op_name]
            fc = fn(C_c[:, [i, j]])
            fv = fn(C_v[:, [i, j]])
            X_c = np.column_stack([fc, np.ones_like(fc), N_c])
            X_v = np.column_stack([fv, np.ones_like(fv), N_v])
            w = np.linalg.solve(X_c.T @ X_c + 1e-3 * np.eye(X_c.shape[1]), X_c.T @ rc)
            pc = X_c @ w
            pv = X_v @ w
            d_cal = (rc - q_c) ** 2 - (rc - pc) ** 2
            d_val = (rv - q_v) ** 2 - (rv - pv) ** 2
            ev = odd_monotone_tanh_evalue(d_val, cal_scale=max(float(np.std(d_cal)), 1e-4))
            vm = float(np.mean((rv - pv) ** 2))
            if ev > best_e:
                best_e = ev
                best_vmse = vm
                best = ((i, j), op_name, fn, w)

        info = {"n_candidates": float(len(cands)), "bonferroni_threshold": bonf, "best_e_value": best_e, "best_val_mse": best_vmse}
        if best is None or best_e < bonf or best_vmse >= float(np.mean((rv - q_v) ** 2)) * 0.97:
            return None, info
        (i, j), op_name, fn, w = best
        w = w[:2]
        in_ids = (ids[i], ids[j])
        parents = tuple(pid for pid in in_ids if pid in atoms)
        learner = ConceptLearner(
            learner_id=new_learner_id,
            kind="fixed_grammar_cell",
            provenance=Provenance.CORE_GENERATED,
            depth=1 + max((int(concept_depths.get(pid, 0)) for pid in parents), default=0),
            parents=parents,
            input_ids=in_ids,
            predict_fn=lambda U, f=fn, ww=w.copy(): f(U) * ww[0] + ww[1],
            eval_signature=fn(C_v[:, [i, j]]) * w[0] + w[1],
            e_value=float(best_e),
            status="active",
            meta={"op": op_name},
        )
        return learner, info
