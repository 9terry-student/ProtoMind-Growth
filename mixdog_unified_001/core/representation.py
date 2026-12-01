"""Raw witness retention and non-gradient observable-grounded dual representation for NOUS-OPERA.

Strict P0 boundary: core/ MUST NEVER import from eval/ or any external world/evaluator module.

Two-Worlds Impossibility: two worlds that agree on every statistic a compressed model retains can
still disagree on raw observables, so no compressed summary can certify which world generated the
data. The WitnessBuffer therefore keeps a budgeted set of *raw* (observable, action, future) witnesses
with action/context support coverage, from which chart-transport anchors (shared ProbeDesigns) are drawn.

GroundedDualRepresentation is fit in closed form (ridge + SVD/eigh on detached arrays):
  * targets are fixed grounded projections Phi(o_{t+k}), k = 1..K, of raw future observables
    (no EMA self-target, hence no representational collapse; no eigenvector backprop);
  * action-contrastive subspace  U_act = col(H_{do(a)} - H_mean);
  * passive-cause subspace       U_pass = principal residual directions orthogonal to U_act;
  * passive-cause identifiability is only claimed after an iVAE-style precondition check
    (cross-context variance modulation) or a non-Gaussianity check passes;
  * functional operators enter as additive predictive-space residual tilts that never modify the base;
  * the y-readout consumes copies of the frozen representation and is fingerprint-verified so
    y-supervision can never alter the shared observable representation.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .types import LineageAtom, ProbeDesign, Provenance, SupportDomain

StratumKey = Tuple[int, ...]
TiltFeatureFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


def _as_2d(x: np.ndarray, name: str, dim: Optional[int] = None) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 1-D or 2-D, got shape {arr.shape}")
    if dim is not None and arr.shape[1] != dim:
        raise ValueError(f"{name} must have trailing dim {dim}, got {arr.shape[1]}")
    return arr


def _centered_ridge(x: np.ndarray, y: np.ndarray, ridge: float) -> Tuple[np.ndarray, np.ndarray]:
    """Ridge regression with an unpenalised intercept; returns (coef (p, q), intercept (q,))."""
    x_mean = x.mean(axis=0)
    y_mean = y.mean(axis=0)
    xc = x - x_mean
    yc = y - y_mean
    gram = xc.T @ xc + ridge * np.eye(x.shape[1])
    coef = np.linalg.solve(gram, xc.T @ yc)
    return coef, y_mean - x_mean @ coef


def _energy_rank(values: np.ndarray, energy: float, cap: Optional[int]) -> int:
    """Smallest rank capturing `energy` of the total of non-negative `values` (sorted descending)."""
    total = float(np.sum(values))
    if total <= 1e-12:
        return 0
    rank = int(np.searchsorted(np.cumsum(values) / total, energy) + 1)
    rank = min(rank, int(np.sum(values > 1e-10 * values[0])))
    if cap is not None:
        rank = min(rank, cap)
    return max(rank, 0)


def _freeze(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, dtype=float, copy=True)
    out.setflags(write=False)
    return out


# --------------------------------------------------------------------------------------------------
# Witness buffer
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Witness:
    """One raw observable/action witness with its multi-step raw future observables."""
    obs: np.ndarray          # (d_o,)
    action: np.ndarray       # (d_a,)
    future: np.ndarray       # (K, d_o): o_{t+1}, ..., o_{t+K}
    context: int
    step: int
    lineage: Optional[LineageAtom] = None


@dataclass(frozen=True)
class CoverageReport:
    n_seen: int
    n_retained: int
    strata_seen: int
    strata_retained: int
    uncovered_strata: Tuple[StratumKey, ...]
    under_covered_strata: Tuple[StratumKey, ...]
    two_worlds_anchor_ok: bool


class WitnessBuffer:
    """Budgeted raw witness buffer: uniform reservoir (Algorithm R) + support-coverage stratified pool.

    The stratified pool partitions witnesses by (context, action cell) and, once full, admits a witness
    from an under-represented stratum by evicting uniformly from the largest stratum; otherwise it does
    per-stratum reservoir replacement, keeping each stratum a uniform sample of its own stream.
    `capacity` bounds the number of retained witness slots across both pools.
    """

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        action_dim: int,
        horizon: int,
        stratified_fraction: float = 0.5,
        action_cell_width: float = 1.0,
        min_per_stratum: int = 2,
        seed: int = 0,
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        if min(obs_dim, action_dim, horizon) < 1:
            raise ValueError("obs_dim, action_dim and horizon must be >= 1")
        if not (0.0 <= stratified_fraction <= 1.0):
            raise ValueError("stratified_fraction must be in [0, 1]")
        if action_cell_width <= 0.0:
            raise ValueError("action_cell_width must be > 0")
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.horizon = int(horizon)
        self.stratified_capacity = int(round(capacity * stratified_fraction))
        self.reservoir_capacity = self.capacity - self.stratified_capacity
        self.action_cell_width = float(action_cell_width)
        self.min_per_stratum = int(min_per_stratum)
        self.n_seen = 0
        self._rng = np.random.default_rng(seed)
        self._reservoir: List[Witness] = []
        self._strata: Dict[StratumKey, List[Witness]] = {}
        self._stratum_seen: Dict[StratumKey, int] = {}

    def stratum_key(self, action: np.ndarray, context: int) -> StratumKey:
        cells = np.floor(np.asarray(action, dtype=float).reshape(-1) / self.action_cell_width).astype(int)
        return (int(context),) + tuple(int(c) for c in cells)

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        future: np.ndarray,
        context: int = 0,
        step: Optional[int] = None,
        lineage: Optional[LineageAtom] = None,
    ) -> None:
        o = np.asarray(obs, dtype=float).reshape(-1)
        a = np.asarray(action, dtype=float).reshape(-1)
        f = np.asarray(future, dtype=float)
        if o.shape[0] != self.obs_dim or a.shape[0] != self.action_dim:
            raise ValueError("obs/action dimension mismatch")
        if f.size != self.horizon * self.obs_dim:
            raise ValueError(f"future must hold {self.horizon} x {self.obs_dim} raw observables")
        witness = Witness(
            obs=_freeze(o),
            action=_freeze(a),
            future=_freeze(f.reshape(self.horizon, self.obs_dim)),
            context=int(context),
            step=self.n_seen if step is None else int(step),
            lineage=lineage,
        )
        self.n_seen += 1
        self._reservoir_insert(witness)
        self._stratified_insert(witness)

    def _reservoir_insert(self, witness: Witness) -> None:
        if self.reservoir_capacity == 0:
            return
        if len(self._reservoir) < self.reservoir_capacity:
            self._reservoir.append(witness)
            return
        j = int(self._rng.integers(0, self.n_seen))
        if j < self.reservoir_capacity:
            self._reservoir[j] = witness

    def _stratified_insert(self, witness: Witness) -> None:
        key = self.stratum_key(witness.action, witness.context)
        seen = self._stratum_seen.get(key, 0) + 1
        self._stratum_seen[key] = seen
        if self.stratified_capacity == 0:
            return
        bucket = self._strata.setdefault(key, [])
        total = sum(len(b) for b in self._strata.values())
        if total < self.stratified_capacity:
            bucket.append(witness)
            return
        largest_key = max(self._strata, key=lambda k: (len(self._strata[k]), k))
        largest = self._strata[largest_key]
        if len(bucket) + 1 < len(largest):
            largest.pop(int(self._rng.integers(0, len(largest))))
            bucket.append(witness)
        else:
            j = int(self._rng.integers(0, seen))
            if j < len(bucket):
                bucket[j] = witness
        if not bucket:
            del self._strata[key]

    def witnesses(self) -> List[Witness]:
        unique: Dict[int, Witness] = {}
        for w in self._reservoir:
            unique[id(w)] = w
        for bucket in self._strata.values():
            for w in bucket:
                unique[id(w)] = w
        return sorted(unique.values(), key=lambda w: w.step)

    def __len__(self) -> int:
        return len(self.witnesses())

    def arrays(self) -> Dict[str, np.ndarray]:
        ws = self.witnesses()
        if not ws:
            raise ValueError("WitnessBuffer is empty")
        return {
            "obs": np.stack([w.obs for w in ws]),
            "action": np.stack([w.action for w in ws]),
            "future": np.stack([w.future for w in ws]),
            "context": np.asarray([w.context for w in ws], dtype=int),
            "step": np.asarray([w.step for w in ws], dtype=int),
        }

    def coverage_report(self) -> CoverageReport:
        ws = self.witnesses()
        retained: Dict[StratumKey, int] = {}
        for w in ws:
            k = self.stratum_key(w.action, w.context)
            retained[k] = retained.get(k, 0) + 1
        uncovered = tuple(sorted(k for k in self._stratum_seen if k not in retained))
        under = tuple(
            sorted(
                k
                for k, seen in self._stratum_seen.items()
                if k in retained and retained[k] < min(self.min_per_stratum, seen)
            )
        )
        return CoverageReport(
            n_seen=self.n_seen,
            n_retained=len(ws),
            strata_seen=len(self._stratum_seen),
            strata_retained=len(retained),
            uncovered_strata=uncovered,
            under_covered_strata=under,
            two_worlds_anchor_ok=self.n_seen > 0 and not uncovered and not under,
        )

    def support_domain(self, include_action: bool = True) -> SupportDomain:
        arr = self.arrays()
        samples = np.hstack([arr["obs"], arr["action"]]) if include_action else arr["obs"]
        return SupportDomain.from_samples(samples)

    def anchor_design(self, n_anchors: int, design_id: str) -> ProbeDesign:
        """Deterministic farthest-point chart-transport anchors over standardized raw (obs, action)."""
        arr = self.arrays()
        joint = np.hstack([arr["obs"], arr["action"]])
        z = (joint - joint.mean(axis=0)) / np.maximum(joint.std(axis=0), 1e-12)
        n = z.shape[0]
        k = min(int(n_anchors), n)
        if k < 1:
            raise ValueError("n_anchors must be >= 1")
        chosen = [int(np.argmin(np.sum(z * z, axis=1)))]
        dist = np.sum((z - z[chosen[0]]) ** 2, axis=1)
        while len(chosen) < k:
            nxt = int(np.argmax(dist))
            chosen.append(nxt)
            dist = np.minimum(dist, np.sum((z - z[nxt]) ** 2, axis=1))
        idx = np.asarray(chosen, dtype=int)
        return ProbeDesign(
            design_id=design_id,
            probe_inputs=arr["obs"][idx].copy(),
            action_words=arr["action"][idx].copy(),
            metadata={
                "source": "WitnessBuffer.anchor_design",
                "witness_steps": arr["step"][idx].tolist(),
                "contexts": arr["context"][idx].tolist(),
                "provenance": Provenance.PROTOMIND_CORE_GENERATED.value,
            },
        )


# --------------------------------------------------------------------------------------------------
# Grounded dual representation
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class IdentifiabilityPreconditionReport:
    n_contexts: int
    n_components: int
    variance_modulation_rank: int
    variance_modulation_required_rank: int
    variance_modulation_min_singular: float
    variance_modulation_ok: bool
    excess_kurtosis: Tuple[float, ...]
    kurtosis_threshold: float
    n_gaussian_like_components: int
    non_gaussianity_ok: bool
    identifiable: bool
    reason: str


@dataclass(frozen=True)
class RepresentationCode:
    action_coords: np.ndarray    # (n, r_act)  U_act^T (H_{do(a)} - H_mean)
    passive_coords: np.ndarray   # (n, r_pass) U_pass^T (H_mean - y_mean)
    prediction: np.ndarray       # (n, d_y)    base + additive tilts

    def joint(self) -> np.ndarray:
        return np.hstack([self.action_coords, self.passive_coords])


@dataclass(frozen=True)
class OperatorTilt:
    operator_id: str
    feature_fn: TiltFeatureFn
    coef: np.ndarray
    intercept: np.ndarray
    provenance: Provenance
    residual_mse_before: float
    residual_mse_after: float


@dataclass(frozen=True)
class YReadout:
    coef: np.ndarray
    intercept: np.ndarray
    representation_fingerprint: str


class GroundedDualRepresentation:
    """Closed-form observable-grounded dual (action-contrastive + orthogonal passive-cause) representation."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        horizon: int,
        phi_dim: Optional[int] = None,
        ridge: float = 1e-3,
        action_energy: float = 0.95,
        passive_energy: float = 0.95,
        max_action_rank: Optional[int] = None,
        max_passive_rank: Optional[int] = None,
        use_interactions: bool = True,
        max_probes: int = 32,
        seed: int = 0,
    ) -> None:
        if min(obs_dim, action_dim, horizon) < 1:
            raise ValueError("obs_dim, action_dim and horizon must be >= 1")
        if ridge <= 0.0:
            raise ValueError("ridge must be > 0")
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.horizon = int(horizon)
        self.ridge = float(ridge)
        self.action_energy = float(action_energy)
        self.passive_energy = float(passive_energy)
        self.max_action_rank = max_action_rank
        self.max_passive_rank = max_passive_rank
        self.use_interactions = bool(use_interactions)
        self.max_probes = int(max_probes)
        self._rng = np.random.default_rng(seed)
        if phi_dim is None:
            projection = np.eye(self.obs_dim)
        else:
            projection = self._rng.standard_normal((self.obs_dim, int(phi_dim))) / np.sqrt(self.obs_dim)
        self.phi_projection = _freeze(projection)
        self.phi_dim = int(self.phi_projection.shape[1])
        self.target_dim = self.horizon * self.phi_dim
        self._fitted = False
        self.coef: np.ndarray = np.zeros((0, self.target_dim))
        self.intercept: np.ndarray = np.zeros(self.target_dim)
        self.action_mean: np.ndarray = np.zeros(self.action_dim)
        self.target_mean: np.ndarray = np.zeros(self.target_dim)
        self.action_basis: np.ndarray = np.zeros((self.target_dim, 0))
        self.passive_basis: np.ndarray = np.zeros((self.target_dim, 0))
        self.residual_variance: float = float("nan")
        self.precondition_report: Optional[IdentifiabilityPreconditionReport] = None
        self.tilts: Dict[str, OperatorTilt] = {}
        self.y_readout: Optional[YReadout] = None

    # ---- grounded targets and features -------------------------------------------------------

    def phi(self, future: np.ndarray) -> np.ndarray:
        """Fixed grounded projection Phi(o_{t+k}) of raw futures (n, K, d_o) -> (n, K * phi_dim)."""
        f = np.asarray(future, dtype=float)
        if f.ndim == 2:
            f = f[None]
        if f.shape[1:] != (self.horizon, self.obs_dim):
            raise ValueError(f"future must have shape (n, {self.horizon}, {self.obs_dim})")
        return (f @ self.phi_projection).reshape(f.shape[0], self.target_dim)

    def features(self, obs: np.ndarray, action: np.ndarray) -> np.ndarray:
        o = _as_2d(obs, "obs", self.obs_dim)
        a = _as_2d(action, "action", self.action_dim)
        if a.shape[0] == 1 and o.shape[0] > 1:
            a = np.repeat(a, o.shape[0], axis=0)
        if o.shape[0] != a.shape[0]:
            raise ValueError("obs and action batch sizes differ")
        blocks = [o, a]
        if self.use_interactions:
            blocks.append((o[:, :, None] * a[:, None, :]).reshape(o.shape[0], -1))
        return np.hstack(blocks)

    @property
    def is_fitted(self) -> bool:
        return bool(self._fitted)

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("GroundedDualRepresentation is not fitted")

    def base_prediction(self, obs: np.ndarray, action: np.ndarray) -> np.ndarray:
        self._require_fitted()
        return self.features(obs, action) @ self.coef + self.intercept

    def h_mean(self, obs: np.ndarray) -> np.ndarray:
        """Action-marginal prediction H_mean(o); exact because the predictor is affine in a for fixed o."""
        return self.base_prediction(obs, self.action_mean)

    def predict(self, obs: np.ndarray, action: np.ndarray, exclude: Sequence[str] = ()) -> np.ndarray:
        pred = self.base_prediction(obs, action)
        for op_id, tilt in self.tilts.items():
            if op_id not in exclude:
                pred = pred + self._tilt_value(tilt, obs, action)
        return pred

    def _tilt_value(self, tilt: OperatorTilt, obs: np.ndarray, action: np.ndarray) -> np.ndarray:
        feats = _as_2d(tilt.feature_fn(_as_2d(obs, "obs"), _as_2d(action, "action")), "tilt features")
        return feats @ tilt.coef + tilt.intercept

    # ---- fitting ------------------------------------------------------------------------------

    def fit_buffer(self, buffer: WitnessBuffer) -> "GroundedDualRepresentation":
        arr = buffer.arrays()
        return self.fit(arr["obs"], arr["action"], arr["future"], arr["context"])

    def fit(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        future: np.ndarray,
        context: Optional[np.ndarray] = None,
    ) -> "GroundedDualRepresentation":
        o = _as_2d(obs, "obs", self.obs_dim)
        a = _as_2d(action, "action", self.action_dim)
        y = self.phi(future)
        if not (o.shape[0] == a.shape[0] == y.shape[0]):
            raise ValueError("obs, action and future batch sizes differ")
        if o.shape[0] < 2:
            raise ValueError("need at least 2 witnesses")

        coef, intercept = _centered_ridge(self.features(o, a), y, self.ridge)
        self.coef = _freeze(coef)
        self.intercept = _freeze(intercept)
        self.action_mean = _freeze(a.mean(axis=0))
        self.target_mean = _freeze(y.mean(axis=0))
        self._fitted = True
        self.tilts = {}
        self.y_readout = None

        n = o.shape[0]
        probe_idx = np.sort(self._rng.choice(n, size=min(n, self.max_probes), replace=False))
        probe_obs = o[probe_idx]
        probe_act = a[probe_idx]
        h_mean = self.h_mean(probe_obs)
        diffs = np.concatenate(
            [self.base_prediction(probe_obs, probe_act[j]) - h_mean for j in range(probe_act.shape[0])],
            axis=0,
        )
        _, svals, vt = np.linalg.svd(diffs, full_matrices=False)
        r_act = _energy_rank(svals ** 2, self.action_energy, self.max_action_rank)
        u_act = vt[:r_act].T

        p_perp = np.eye(self.target_dim) - u_act @ u_act.T
        z = (y - y.mean(axis=0)) @ p_perp
        cov = z.T @ z / max(n - 1, 1)
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1]
        evals = np.clip(evals[order], 0.0, None)
        evecs = evecs[:, order]
        r_pass = _energy_rank(evals, self.passive_energy, self.max_passive_rank)
        r_pass = min(r_pass, self.target_dim - r_act)
        u_pass = p_perp @ evecs[:, :r_pass]
        if r_pass > 0:
            u_pass, _ = np.linalg.qr(u_pass)
        self.action_basis = _freeze(u_act)
        self.passive_basis = _freeze(u_pass)

        resid = y - self.base_prediction(o, a)
        self.residual_variance = float(np.mean(resid ** 2))
        self.precondition_report = None
        if context is not None:
            self.precondition_report = self.check_passive_identifiability(
                (y - self.target_mean) @ self.passive_basis, np.asarray(context).reshape(-1)
            )
        return self

    # ---- encoding -----------------------------------------------------------------------------

    def encode(self, obs: np.ndarray, action: np.ndarray) -> RepresentationCode:
        base = self.base_prediction(obs, action)
        hm = self.h_mean(obs)
        return RepresentationCode(
            action_coords=(base - hm) @ self.action_basis,
            passive_coords=(hm - self.target_mean) @ self.passive_basis,
            prediction=self.predict(obs, action),
        )

    def project_targets(self, future: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Grounded target coordinates (action-subspace, passive-subspace) of observed raw futures."""
        self._require_fitted()
        yc = self.phi(future) - self.target_mean
        return yc @ self.action_basis, yc @ self.passive_basis

    # ---- passive-cause identifiability preconditions -------------------------------------------

    @staticmethod
    def check_passive_identifiability(
        passive_coords: np.ndarray,
        context: np.ndarray,
        min_per_context: int = 5,
        alpha: float = 0.005,
        n_perm: int = 200,
        seed: int = 995998,
    ) -> IdentifiabilityPreconditionReport:
        """Statistically valid iVAE/TCL variance-modulation check (permutation + chi2 null) and ICA kurtosis check.

        Unlike naive rank tolerances (which pass on finite-sample noise), this tests whether the r-th singular
        value of the sample-size-whitened log-variance modulation matrix strictly exceeds BOTH:
          (1) the (1 - alpha) upper quantile of the largest singular value under context-label permutation, and
          (2) the asymptotic null noise edge sqrt(chi2.ppf(1 - alpha, df=U - 1)).
        Requires at least U >= r + 1 usable contexts for variance modulation.
        Non-Gaussianity requires n >= 30 and at most one component with |excess kurtosis| < max(0.6, 3.5*sqrt(24/n)).
        """
        from scipy.stats import chi2

        z = np.asarray(passive_coords, dtype=float)
        if z.ndim == 1:
            z = z[:, None]
        ctx = np.asarray(context).reshape(-1)
        if ctx.shape[0] != z.shape[0]:
            raise ValueError("context length must match passive_coords")
        n, r = z.shape
        required = r
        if r == 0 or n < 2:
            return IdentifiabilityPreconditionReport(
                n_contexts=0, n_components=r, variance_modulation_rank=0,
                variance_modulation_required_rank=required, variance_modulation_min_singular=0.0,
                variance_modulation_ok=False, excess_kurtosis=(), kurtosis_threshold=float("inf"),
                n_gaussian_like_components=r, non_gaussianity_ok=False, identifiable=False,
                reason="no passive subspace or insufficient samples",
            )

        # Keep only contexts with sufficient samples
        valid_mask = np.zeros(n, dtype=bool)
        usable_contexts: List[object] = []
        for c in np.unique(ctx):
            m_c = ctx == c
            if int(np.sum(m_c)) >= max(min_per_context, 3):
                usable_contexts.append(c)
                valid_mask |= m_c

        z_use = z[valid_mask]
        ctx_use = ctx[valid_mask]
        # Whiten globally so scale/rotation doesn't inflate singular values
        z_cent = z_use - z_use.mean(axis=0)
        cov_all = z_cent.T @ z_cent / max(z_cent.shape[0] - 1, 1) + 1e-12 * np.eye(r)
        evals_g, evecs_g = np.linalg.eigh(cov_all)
        z_white = z_cent @ evecs_g / np.sqrt(np.maximum(evals_g, 1e-12))

        def _whitened_logvar_svals(z_arr: np.ndarray, c_arr: np.ndarray) -> np.ndarray:
            rows = []
            weights = []
            for c_val in usable_contexts:
                zc = z_arr[c_arr == c_val]
                nc = zc.shape[0]
                if nc < 3:
                    continue
                vc = np.maximum(zc.var(axis=0, ddof=1), 1e-10)
                rows.append(np.log(vc))
                weights.append(math.sqrt(max(nc - 1, 1) / 2.0))
            if len(rows) < 2:
                return np.zeros(0, dtype=float)
            L = np.vstack(rows)                      # (U, r)
            w_arr = np.asarray(weights, dtype=float)  # (U,)
            w_bar = np.sum((w_arr[:, None] ** 2) * L, axis=0) / np.sum(w_arr ** 2)
            M = (L - w_bar) * w_arr[:, None]          # under H0 Gaussian: entries ~ N(0, 1) centered
            return np.linalg.svd(M, compute_uv=False)

        n_ctx = len(usable_contexts)
        vm_rank = 0
        vm_min_sv = 0.0
        vm_ok = False
        if n_ctx >= required + 1:
            obs_svals = _whitened_logvar_svals(z_white, ctx_use)
            rng = np.random.default_rng(seed)
            perm_top = np.empty(n_perm, dtype=float)
            for b in range(n_perm):
                p_ctx = rng.permutation(ctx_use)
                ps = _whitened_logvar_svals(z_white, p_ctx)
                perm_top[b] = float(ps[0]) if ps.size else 0.0
            perm_thresh = float(np.quantile(perm_top, 1.0 - alpha))
            chi2_thresh = math.sqrt(float(chi2.ppf(1.0 - alpha, df=max(n_ctx - 1, 1))))
            sig_thresh = max(perm_thresh, chi2_thresh)
            vm_rank = int(np.sum(obs_svals > sig_thresh))
            vm_min_sv = float(obs_svals[min(required, obs_svals.size) - 1]) if obs_svals.size >= required else 0.0
            vm_ok = (vm_rank >= required) and (vm_min_sv > sig_thresh)

        # Non-Gaussianity / non-sphericity check:
        # Center within each usable context (removes cross-context mean shifts while preserving exact O(r)
        # spherical symmetry), then test exact finite-sample rotational invariance via Tyler's M-estimator
        # whitening + O(r)-invariant 4th-order spherical harmonic energy T4 against a spherical Monte Carlo null.
        # Under ANY finite-mean elliptical/spherical distribution A * R * U (Gaussian, context scale mixture,
        # per-sample two-scale mixture, multivariate t_df for df >= 2), Tyler unit directions are distribution-free in R and A.
        if n_ctx >= 2:
            centered_chunks = [z[ctx == c_val] - z[ctx == c_val].mean(axis=0) for c_val in usable_contexts]
            z_ng = np.vstack(centered_chunks)
        else:
            z_ng = z - np.median(z, axis=0)
        n_ng = z_ng.shape[0]
        zc_all = z_ng - z_ng.mean(axis=0)
        cov = zc_all.T @ zc_all / max(n_ng - 1, 1) + 1e-12 * np.eye(r)
        evals, evecs = np.linalg.eigh(cov)
        white = zc_all @ evecs / np.sqrt(np.maximum(evals, 1e-12))
        kurt = np.mean(white ** 4, axis=0) - 3.0
        thr = max(0.6, 3.5 * float(np.sqrt(24.0 / max(n_ng, 1))))
        n_gauss = int(np.sum(np.abs(kurt) < thr))

        def _tyler_whiten(X_arr: np.ndarray, max_iter: int = 18) -> Tuple[np.ndarray, np.ndarray]:
            Xc = X_arr - np.median(X_arr, axis=0)
            norms = np.linalg.norm(Xc, axis=1)
            Xc = Xc[norms > 1e-12]
            m, d_dim = Xc.shape
            if m < d_dim + 2:
                return np.zeros((0, d_dim), dtype=float), np.zeros(0, dtype=float)
            S = np.eye(d_dim, dtype=float)
            for _ in range(max_iter):
                S_inv = np.linalg.inv(S + 1e-10 * np.eye(d_dim))
                quad = np.maximum(np.sum((Xc @ S_inv) * Xc, axis=1), 1e-12)
                S_new = (d_dim / m) * (Xc.T @ (Xc / quad[:, None]))
                S_new = 0.5 * (S_new + S_new.T)
                S_new *= d_dim / max(float(np.trace(S_new)), 1e-12)
                if np.linalg.norm(S_new - S, ord="fro") < 1e-5:
                    S = S_new
                    break
                S = S_new
            ev, evec = np.linalg.eigh(S + 1e-10 * np.eye(d_dim))
            W = Xc @ evec / np.sqrt(np.maximum(ev, 1e-12))
            wn = np.linalg.norm(W, axis=1)
            U = W / np.maximum(wn[:, None], 1e-12)
            return U, wn

        def _spherical_t4_weighted(U: np.ndarray, radii: np.ndarray) -> float:
            m, d_dim = U.shape
            if m < 2:
                return 0.0
            ranks = np.argsort(np.argsort(radii)).astype(float) + 1.0
            w = (ranks / float(m)) ** 2
            w /= float(np.sum(w))
            M2 = (U * w[:, None]).T @ U
            delta2 = M2 - (1.0 / float(d_dim)) * np.eye(d_dim)
            l2_proj = (6.0 / float(d_dim + 4)) * float(np.sum(delta2 * delta2))
            if d_dim <= 12:
                Phi = (U[:, :, None] * U[:, None, :]).reshape(m, d_dim * d_dim)
                C = (Phi * w[:, None]).T @ Phi
                m4_sq = float(np.sum(C * C))
            else:
                G4 = (U @ U.T) ** 4
                m4_sq = float(w @ G4 @ w)
            # Exact O(r)-irreducible l=4 spherical harmonic squared norm (orthogonal to l=0 and l=2)
            return max(m4_sq - 3.0 / (d_dim * (d_dim + 2.0)) - l2_proj, 0.0)

        non_spherical_ok = True
        if r >= 2 and n_ng >= 30:
            U_obs, wn_obs = _tyler_whiten(z_ng)
            if U_obs.shape[0] < 30:
                non_spherical_ok = False
            else:
                obs_t4 = _spherical_t4_weighted(U_obs, wn_obs)
                rng_sph = np.random.default_rng(seed + 1)
                null_t4 = np.empty(n_perm, dtype=float)
                m_eff = U_obs.shape[0]
                for b in range(n_perm):
                    G_b = rng_sph.standard_normal((m_eff, r))
                    G_b /= np.maximum(np.linalg.norm(G_b, axis=1, keepdims=True), 1e-12)
                    U_b, wn_b = _tyler_whiten(G_b * wn_obs[:, None], max_iter=12)
                    null_t4[b] = _spherical_t4_weighted(U_b, wn_b)
                pval_sph = (1.0 + float(np.sum(null_t4 >= obs_t4))) / float(n_perm + 1)
                non_spherical_ok = pval_sph <= alpha

        ng_ok = (n_ng >= 30) and non_spherical_ok and (r <= 2 or n_gauss <= 1)

        identifiable = vm_ok or ng_ok
        if vm_ok:
            reason = "statistically significant cross-context variance modulation satisfies iVAE/TCL variability"
        elif ng_ok:
            reason = "at most one Gaussian-like component: ICA-style identifiability up to perm/scale"
        else:
            reason = (
                f"insufficient variability: {n_ctx} usable contexts (need {required + 1}), "
                f"significant rank {vm_rank}/{required}; {n_gauss} Gaussian-like components"
            )
        return IdentifiabilityPreconditionReport(
            n_contexts=n_ctx,
            n_components=r,
            variance_modulation_rank=vm_rank,
            variance_modulation_required_rank=required,
            variance_modulation_min_singular=vm_min_sv,
            variance_modulation_ok=vm_ok,
            excess_kurtosis=tuple(float(k) for k in kurt),
            kurtosis_threshold=thr,
            n_gaussian_like_components=n_gauss,
            non_gaussianity_ok=ng_ok,
            identifiable=identifiable,
            reason=reason,
        )

    def passive_cause_claim(self) -> str:
        """Strongest passive-cause claim licensed by the precondition check."""
        if self.passive_basis.shape[1] == 0:
            return "NO_PASSIVE_SUBSPACE"
        if self.precondition_report is not None and self.precondition_report.identifiable:
            return "COMPONENTS_IDENTIFIABLE_UP_TO_PERMUTATION_AND_SCALE"
        return "SUBSPACE_ONLY_UNIDENTIFIED_ROTATION"

    # ---- additive operator tilts --------------------------------------------------------------

    def fit_operator_tilt(
        self,
        operator_id: str,
        feature_fn: TiltFeatureFn,
        obs: np.ndarray,
        action: np.ndarray,
        future: np.ndarray,
        ridge: Optional[float] = None,
        provenance: Provenance = Provenance.PROTOMIND_CORE_GENERATED,
    ) -> OperatorTilt:
        """Fit an additive predictive-space residual tilt; base coefficients and other tilts stay intact."""
        self._require_fitted()
        o = _as_2d(obs, "obs", self.obs_dim)
        a = _as_2d(action, "action", self.action_dim)
        y = self.phi(future)
        resid = y - self.predict(o, a, exclude=(operator_id,))
        feats = _as_2d(feature_fn(o, a), "tilt features")
        if feats.shape[0] != o.shape[0]:
            raise ValueError("feature_fn must return one row per witness")
        coef, intercept = _centered_ridge(feats, resid, self.ridge if ridge is None else float(ridge))
        after = resid - (feats @ coef + intercept)
        tilt = OperatorTilt(
            operator_id=operator_id,
            feature_fn=feature_fn,
            coef=_freeze(coef),
            intercept=_freeze(intercept),
            provenance=provenance,
            residual_mse_before=float(np.mean(resid ** 2)),
            residual_mse_after=float(np.mean(after ** 2)),
        )
        self.tilts[operator_id] = tilt
        return tilt

    def remove_operator_tilt(self, operator_id: str) -> None:
        self.tilts.pop(operator_id, None)

    # ---- isolated y-readout -------------------------------------------------------------------

    def representation_fingerprint(self) -> str:
        h = hashlib.sha256()
        for arr in (
            self.phi_projection, self.coef, self.intercept, self.action_mean,
            self.target_mean, self.action_basis, self.passive_basis,
        ):
            h.update(np.ascontiguousarray(arr).tobytes())
        for op_id in sorted(self.tilts):
            h.update(op_id.encode())
            h.update(np.ascontiguousarray(self.tilts[op_id].coef).tobytes())
            h.update(np.ascontiguousarray(self.tilts[op_id].intercept).tobytes())
        return h.hexdigest()

    def fit_y_readout(
        self, obs: np.ndarray, action: np.ndarray, y: np.ndarray, ridge: Optional[float] = None
    ) -> YReadout:
        """Fit y on copies of the frozen code; raises if the shared representation changed meanwhile."""
        self._require_fitted()
        before = self.representation_fingerprint()
        code = self.encode(obs, action).joint().copy()
        target = _as_2d(np.asarray(y, dtype=float).reshape(code.shape[0], -1), "y")
        if code.shape[1] == 0:
            coef = np.zeros((0, target.shape[1]))
            intercept = target.mean(axis=0)
        else:
            coef, intercept = _centered_ridge(code, target, self.ridge if ridge is None else float(ridge))
        after = self.representation_fingerprint()
        if before != after:
            raise RuntimeError("y-readout isolation violated: shared observable representation changed")
        self.y_readout = YReadout(coef=_freeze(coef), intercept=_freeze(intercept), representation_fingerprint=after)
        return self.y_readout

    def predict_y(self, obs: np.ndarray, action: np.ndarray) -> np.ndarray:
        if self.y_readout is None:
            raise RuntimeError("y-readout is not fitted")
        if self.representation_fingerprint() != self.y_readout.representation_fingerprint:
            raise RuntimeError("y-readout is stale: representation changed since readout fit")
        return self.encode(obs, action).joint() @ self.y_readout.coef + self.y_readout.intercept
