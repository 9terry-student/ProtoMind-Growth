"""LC-JEPA (Latent-Cocycle JEPA) — P1ST-002 single scalar tool model. ZERO gradient steps.

One model, four coupled roles (docs/02_LC_JEPA_MATHEMATICAL_FOUNDATIONS_KO.md):
1. Measurement (what to attend): a scalar controllable measurement m(x) = w' psi(x) obtained from the
   gauge-invariant dual-excitation generalized eigenproblem (frozen P1ST-001 spectral solver, Stage 2 off).
2. Geometry (cocycle linearization): rho = log h' of the canonical chart h solves the linear cohomological
   equation rho(F_a(m)) - rho(m) - log g_a = -log F_a'(m) for the measured action maps F_a; global LS solve.
3. Structure vs. uncertainty: latent zeta follows exact Aff+(1) operators; noise lives only in measurement
   space, m = h^{-1}(zeta) + eps. Refined by maximum likelihood from the cocycle (and identity) charts.
4. Perception through knowledge: zeta_t is inferred from the measured history with the learned operators.
Self-falsification compares held-out k-step measurement prediction of the structured latent model against
an unstructured per-action measurement-space model, plus a controllability (dual-excitation) check.

PROVENANCE: architecture and priors are EXTERNAL_RESEARCH_AGENT design; fitted charts, operators, relations
and APPROVED/ABSTAIN decisions are CORE_GENERATED data-dependent outputs of this prototype.
Core never imports eval/.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import BSpline, make_lsq_spline
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from mixdog_phase1_single_tool.core.co_jepa_acor import COJEPALearner
from mixdog_phase1_single_tool.core.types import AffineOperator, EpisodeBatch

LEARNER_FIXED_SEED_P1ST002: int = 2200501


@dataclass(frozen=True)
class LCJEPAConfig:
    n_rho_interior: int = 6
    rho_penalties: Tuple[float, ...] = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
    n_map_interior: int = 3
    map_trim_quantile: float = 0.02
    min_action_count: int = 20
    chart_grid: int = 2001
    refine_max_nfev: int = 60
    infer_iters: int = 30
    excitation_ratio_max: float = 0.30
    nested_degree: int = 3
    structure_ratio_max: float = 1.25
    structure_alpha: float = 0.05
    n_boot: int = 2000


@dataclass
class LCDiagnostics:
    status: str  # "APPROVED" | "ABSTAIN" | "UNAVAILABLE"
    reason: str
    measurement_status: str = ""
    selected_candidate: str = ""
    select_score: float = float("nan")
    cocycle_available: bool = False
    cocycle_slopes: List[float] = field(default_factory=list)
    cocycle_resid: float = float("nan")
    cocycle_cond_ratio: float = float("nan")
    refine_train_mse: float = float("nan")
    cert_ratio_null: float = float("nan")
    cert_ratio_no_state: float = float("nan")
    cert_action_log_ratio: List[float] = field(default_factory=list)
    cert_action_log_ratio_lo: List[float] = field(default_factory=list)
    provenance: str = "CORE_GENERATED_INDEPENDENT_PROTOTYPE"


def _quantile_knots(x: np.ndarray, lo: float, hi: float, n_interior: int) -> np.ndarray:
    inner = np.quantile(x[(x > lo) & (x < hi)], np.linspace(0.0, 1.0, n_interior + 2)[1:-1])
    return np.concatenate([[lo] * 4, inner, [hi] * 4])


class ActionMap:
    """Measured action map m' = F_a(m): cubic least-squares spline, linear extension off its data range."""

    def __init__(self, x: np.ndarray, y: np.ndarray, n_interior: int) -> None:
        order = np.argsort(x)
        x, y = x[order], y[order]
        self.lo, self.hi = float(x[0]), float(x[-1])
        self.spl = make_lsq_spline(x, y, _quantile_knots(x, self.lo, self.hi, n_interior))
        self.dspl = self.spl.derivative()
        self.edge = (float(self.spl(self.lo)), float(self.spl(self.hi)), float(self.dspl(self.lo)), float(self.dspl(self.hi)))

    def __call__(self, m: np.ndarray) -> np.ndarray:
        v_lo, v_hi, d_lo, d_hi = self.edge
        inner = self.spl(np.clip(m, self.lo, self.hi))
        return inner + d_lo * np.minimum(m - self.lo, 0.0) + d_hi * np.maximum(m - self.hi, 0.0)

    def derivative(self, m: np.ndarray) -> np.ndarray:
        return self.dspl(m)


def fit_action_maps(m0: np.ndarray, act: np.ndarray, m1: np.ndarray, n_act: int, cfg: LCJEPAConfig) -> List[ActionMap]:
    maps = []
    for a in range(n_act):
        x, y = m0[act == a], m1[act == a]
        lo, hi = np.quantile(x, [cfg.map_trim_quantile, 1.0 - cfg.map_trim_quantile])
        keep = (x >= lo) & (x <= hi)
        maps.append(ActionMap(x[keep], y[keep], cfg.n_map_interior))
    return maps


class CocycleChart:
    """h(m) = int_{m_ref}^{m} exp(rho(s)) ds with cubic B-spline rho on [lo, hi], linear beyond."""

    def __init__(self, knots: np.ndarray, theta: np.ndarray, m_ref: float, n_grid: int) -> None:
        self.knots, self.theta = knots, theta
        self.lo, self.hi = float(knots[0]), float(knots[-1])
        self.grid = np.linspace(self.lo, self.hi, n_grid)
        dens = np.exp(BSpline(knots, theta, 3)(self.grid))
        h = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(self.grid))])
        self.d_lo, self.d_hi = float(dens[0]), float(dens[-1])
        self.h_grid = h - np.interp(m_ref, self.grid, h)

    def h(self, m: np.ndarray) -> np.ndarray:
        inner = np.interp(np.clip(m, self.lo, self.hi), self.grid, self.h_grid)
        return inner + self.d_lo * np.minimum(m - self.lo, 0.0) + self.d_hi * np.maximum(m - self.hi, 0.0)

    def h_inv(self, zeta: np.ndarray) -> np.ndarray:
        z_lo, z_hi = self.h_grid[0], self.h_grid[-1]
        inner = np.interp(np.clip(zeta, z_lo, z_hi), self.h_grid, self.grid)
        return inner + np.minimum(zeta - z_lo, 0.0) / self.d_lo + np.maximum(zeta - z_hi, 0.0) / self.d_hi

    def h_inv_deriv(self, zeta: np.ndarray) -> np.ndarray:
        m = np.clip(self.h_inv(zeta), self.lo, self.hi)
        return np.exp(-BSpline(self.knots, self.theta, 3)(m))


def _second_diff(n: int) -> np.ndarray:
    d = np.zeros((n - 2, n))
    for i in range(n - 2):
        d[i, i : i + 3] = (1.0, -2.0, 1.0)
    return d


def solve_cocycle(
    m0: np.ndarray, act: np.ndarray, maps: List[ActionMap], knots: np.ndarray, n_act: int, penalty: float
) -> Optional[Tuple[np.ndarray, np.ndarray, float, float]]:
    """Penalized LS for (theta, log g) in rho(F_a(m)) - rho(m) - log g_a = -log F_a'(m); gauge sum(theta)=0.

    Returns (theta, slopes, mean squared cocycle residual, gauge-fixed condition ratio) or None if the
    measured maps leave fewer valid equations than unknowns.
    """
    lo, hi = knots[0], knots[-1]
    n_b = len(knots) - 4
    blocks, rhs = [], []
    for a in range(n_act):
        x = m0[(act == a) & (m0 >= maps[a].lo) & (m0 <= maps[a].hi)]
        fx, dx = maps[a](x), maps[a].derivative(x)
        ok = (dx > 1e-3) & (x >= lo) & (x <= hi) & (fx >= lo) & (fx <= hi)
        x, fx, dx = x[ok], fx[ok], dx[ok]
        ca = np.zeros((x.size, n_act))
        ca[:, a] = -1.0
        blocks.append(np.concatenate([BSpline.design_matrix(fx, knots, 3).toarray() - BSpline.design_matrix(x, knots, 3).toarray(), ca], 1))
        rhs.append(-np.log(dx))
    a_dat = np.concatenate(blocks)
    b_dat = np.concatenate(rhs)
    if a_dat.shape[0] < 2 * (n_b + n_act):
        return None
    n_rows = float(a_dat.shape[0])
    gauge = np.concatenate([np.full(n_b, np.sqrt(n_rows)), np.zeros(n_act)])[None, :]
    pen = np.concatenate([np.sqrt(penalty * n_rows) * _second_diff(n_b), np.zeros((n_b - 2, n_act))], 1)
    a_full = np.concatenate([a_dat, gauge, pen])
    b_full = np.concatenate([b_dat, [0.0], np.zeros(n_b - 2)])
    sol, *_ = np.linalg.lstsq(a_full, b_full, rcond=None)
    sv = np.linalg.svd(np.concatenate([a_dat, gauge]), compute_uv=False)
    resid = float(np.mean((a_dat @ sol - b_dat) ** 2))
    return sol[:n_b], np.exp(sol[n_b:]), resid, float(sv[-1] / sv[0])


def latent_trajectories(zeta0: np.ndarray, actions: np.ndarray, gam: np.ndarray, dlt: np.ndarray) -> np.ndarray:
    n, horizon = actions.shape
    out = np.empty((n, horizon + 1))
    out[:, 0] = zeta0
    for t in range(horizon):
        out[:, t + 1] = gam[actions[:, t]] * out[:, t] + dlt[actions[:, t]]
    return out


def _trajectory_ls(zeta_obs: np.ndarray, actions: np.ndarray, gam: np.ndarray, n_act: int) -> Tuple[np.ndarray, np.ndarray]:
    """Linear LS for (zeta0 per episode, delta) of exact affine trajectories with fixed slopes."""
    n_ep, horizon = actions.shape
    design = np.zeros((n_ep * (horizon + 1), n_ep + n_act))
    for e in range(n_ep):
        g_cum, c = 1.0, np.zeros(n_act)
        for t in range(horizon + 1):
            r = e * (horizon + 1) + t
            design[r, e] = g_cum
            design[r, n_ep:] = c
            if t < horizon:
                a = actions[e, t]
                c = gam[a] * c
                c[a] += 1.0
                g_cum *= gam[a]
    coef, *_ = np.linalg.lstsq(design, zeta_obs.reshape(-1), rcond=None)
    return coef[:n_ep], coef[n_ep:]


class LCJEPA:
    """Latent-Cocycle JEPA learner (see module docstring)."""

    compose_word = COJEPALearner.compose_word
    rollout_latent = COJEPALearner.rollout_latent
    discover_algebraic_relations = COJEPALearner.discover_algebraic_relations
    infer_operator_two_pairs = COJEPALearner.infer_operator_two_pairs
    plan_action_sequence = COJEPALearner.plan_action_sequence

    def __init__(self, config: LCJEPAConfig = LCJEPAConfig(), seed: int = LEARNER_FIXED_SEED_P1ST002,
                 use_cocycle: bool = True, use_refine: bool = True) -> None:
        self.cfg = config
        self.seed = seed
        self.use_cocycle = use_cocycle
        self.use_refine = use_refine
        self.measurer_: Optional[COJEPALearner] = None
        self.chart_: Optional[CocycleChart] = None
        self.gam_: np.ndarray = np.empty(0)
        self.dlt_: np.ndarray = np.empty(0)
        self.mu_: float = 0.0
        self.scale_: float = 1.0
        self.operators_: List[AffineOperator] = []
        self.n_actions_: int = 0
        self.maps_: List[ActionMap] = []
        self.diagnostics_: Optional[LCDiagnostics] = None

    # ------------------------------------------------------------------ measurement and chart
    def measure(self, x: np.ndarray) -> np.ndarray:
        return self.measurer_.encode(x)

    def encode(self, x: np.ndarray) -> np.ndarray:
        return (self.chart_.h(self.measure(x)) - self.mu_) / self.scale_

    def _m_from_std_zeta(self, zeta_std: np.ndarray) -> np.ndarray:
        return self.chart_.h_inv(self.scale_ * zeta_std + self.mu_)

    # ------------------------------------------------------------------ state inference
    def _infer_zeta0_raw(self, chart: CocycleChart, m_hist: np.ndarray, act_hist: np.ndarray,
                         gam: np.ndarray, dlt: np.ndarray) -> np.ndarray:
        """Per-episode Gauss-Newton for zeta_0 minimizing sum_t (m_t - h^{-1}(zeta_t))^2 (raw chart units)."""
        n, t1 = m_hist.shape
        g_cum = np.ones((n, t1))
        d_cum = np.zeros((n, t1))
        for t in range(t1 - 1):
            a = act_hist[:, t]
            g_cum[:, t + 1] = gam[a] * g_cum[:, t]
            d_cum[:, t + 1] = gam[a] * d_cum[:, t] + dlt[a]
        z0 = chart.h(m_hist[:, 0])
        for _ in range(self.cfg.infer_iters):
            zeta = g_cum * z0[:, None] + d_cum
            r = chart.h_inv(zeta) - m_hist
            jac = chart.h_inv_deriv(zeta) * g_cum
            z0 = z0 - np.sum(r * jac, 1) / (np.sum(jac * jac, 1) + 1e-12)
        return z0

    def infer_states(self, obs_ep: np.ndarray, actions_ep: np.ndarray, filtered: bool = True) -> np.ndarray:
        """Standardized latent states; filtered uses x_{0..t}, a_{0..t-1} for each t, else full-episode smoothing."""
        n, t1, d = obs_ep.shape
        m = self.measure(obs_ep.reshape(-1, d)).reshape(n, t1)
        out = np.empty((n, t1))
        stops = range(1, t1 + 1) if filtered else (t1,)
        for stop in stops:
            z0 = self._infer_zeta0_raw(self.chart_, m[:, :stop], actions_ep[:, : stop - 1], self.gam_, self.dlt_)
            traj = latent_trajectories(z0, actions_ep[:, : stop - 1], self.gam_, self.dlt_)
            if filtered:
                out[:, stop - 1] = traj[:, -1]
            else:
                out[:, :] = traj
        return (out - self.mu_) / self.scale_

    # ------------------------------------------------------------------ fitting
    def _refine(self, chart0: CocycleChart, gam0: np.ndarray, m_ep: np.ndarray, act_ep: np.ndarray,
                knots: np.ndarray, m_ref: float, penalty: float) -> Tuple[CocycleChart, np.ndarray, np.ndarray, float]:
        n_ep, t1 = m_ep.shape
        n_act, n_b = self.n_actions_, len(knots) - 4
        basis = np.linalg.svd(np.eye(n_b) - 1.0 / n_b, full_matrices=False)[0][:, : n_b - 1]
        chart0 = CocycleChart(knots, basis @ (basis.T @ chart0.theta), m_ref, self.cfg.chart_grid)
        zeta0_init, dlt0 = _trajectory_ls(chart0.h(m_ep), act_ep, gam0, n_act)
        d2 = _second_diff(n_b)
        n_dat = m_ep.size
        pen_w = np.sqrt(penalty * n_dat)

        def unpack(p):
            return basis @ p[: n_b - 1], np.exp(p[n_b - 1 : n_b - 1 + n_act]), p[n_b - 1 + n_act : n_b - 1 + 2 * n_act], p[n_b - 1 + 2 * n_act :]

        def resid(p):
            theta, g, dl, z0 = unpack(p)
            ch = CocycleChart(knots, theta, m_ref, self.cfg.chart_grid)
            r = ch.h_inv(latent_trajectories(z0, act_ep, g, dl)) - m_ep
            return np.concatenate([r.reshape(-1), pen_w * (d2 @ theta)])

        n_par = n_b - 1 + 2 * n_act + n_ep
        sparsity = lil_matrix((n_dat + n_b - 2, n_par), dtype=int)
        sparsity[:n_dat, : n_b - 1 + 2 * n_act] = 1
        sparsity[n_dat:, : n_b - 1] = 1
        for e in range(n_ep):
            sparsity[e * t1 : (e + 1) * t1, n_b - 1 + 2 * n_act + e] = 1
        p0 = np.concatenate([basis.T @ chart0.theta, np.log(gam0), dlt0, zeta0_init])
        sol = least_squares(resid, p0, jac_sparsity=sparsity, method="trf", max_nfev=self.cfg.refine_max_nfev)
        theta, g, dl, z0 = unpack(sol.x)
        chart = CocycleChart(knots, theta, m_ref, self.cfg.chart_grid)
        mse = float(np.mean(sol.fun[:n_dat] ** 2))
        return chart, g, dl, mse

    def _select_score(self, chart: CocycleChart, gam: np.ndarray, dlt: np.ndarray, m_sel: np.ndarray, act_sel: np.ndarray) -> float:
        z0 = self._infer_zeta0_raw(chart, m_sel, act_sel, gam, dlt)
        r = chart.h_inv(latent_trajectories(z0, act_sel, gam, dlt)) - m_sel
        return float(np.mean(r ** 2) / np.var(m_sel))

    def _unavailable(self, reason: str, mstatus: str = "") -> LCDiagnostics:
        self.chart_ = None
        self.operators_ = []
        self.diagnostics_ = LCDiagnostics(status="UNAVAILABLE", reason=reason, measurement_status=mstatus)
        return self.diagnostics_

    def fit(self, episodes: EpisodeBatch) -> LCDiagnostics:
        cfg = self.cfg
        self.n_actions_ = n_act = episodes.n_actions
        self.measurer_ = COJEPALearner(enable_stage2=False, seed=self.seed)
        mdiag = self.measurer_.fit(episodes)
        if mdiag.status == "UNAVAILABLE":
            return self._unavailable("measurement_unavailable:" + mdiag.reason, mdiag.status)
        # Same episode-level 60/20/20 split as the measurement solver (identical RNG stream).
        perm = np.random.default_rng(self.seed).permutation(episodes.n_episodes)
        n_tr = len(self.measurer_.train_ep_indices_)
        n_sel = max(3, int(round(0.20 * episodes.n_episodes)))
        ep = {k: episodes.slice_episodes(idx) for k, idx in
              (("tr", perm[:n_tr]), ("sel", perm[n_tr : n_tr + n_sel]), ("cert", perm[n_tr + n_sel :]))}
        m = {k: self.measure(v.obs.reshape(-1, v.obs_dim)).reshape(v.n_episodes, -1) for k, v in ep.items()}
        m_tr, act_tr = m["tr"], ep["tr"].actions
        m0, m1, a0 = m_tr[:, :-1].reshape(-1), m_tr[:, 1:].reshape(-1), act_tr.reshape(-1)
        if min(int(np.sum(a0 == a)) for a in range(n_act)) < cfg.min_action_count:
            return self._unavailable("insufficient_action_coverage", mdiag.status)
        self.maps_ = fit_action_maps(m0, a0, m1, n_act, cfg)

        lo, hi = np.quantile(m_tr, [0.005, 0.995])
        knots = _quantile_knots(m_tr.reshape(-1), lo, hi, cfg.n_rho_interior)
        m_ref = float(np.median(m_tr))
        n_b = len(knots) - 4

        diag = LCDiagnostics(status="", reason="", measurement_status=mdiag.status)
        ident_slopes = np.array([max(op.a, 0.05) for op in self.measurer_.operators_])
        # The penalty acts only inside refinement, so the identity start is crossed with the same grid as the
        # cocycle start; the cocycle ablation then differs from LC_FULL only in the initial chart.
        ident_pens = cfg.rho_penalties if self.use_refine else cfg.rho_penalties[:1]
        candidates = [(f"identity_pen{pen:g}", np.zeros(n_b), ident_slopes, pen) for pen in ident_pens]
        if self.use_cocycle:
            report_pen = cfg.rho_penalties[len(cfg.rho_penalties) // 2]
            for pen in cfg.rho_penalties:
                sol = solve_cocycle(m0, a0, self.maps_, knots, n_act, pen)
                if sol is None:
                    continue
                theta, slopes, resid, cond = sol
                candidates.append((f"cocycle_pen{pen:g}", theta, slopes, pen))
                # The condition ratio uses the unpenalized gauge-fixed system, so it is penalty independent.
                diag.cocycle_available = True
                diag.cocycle_cond_ratio = cond
                if pen == report_pen:
                    diag.cocycle_slopes = [float(s) for s in slopes]
                    diag.cocycle_resid = resid

        best = None
        for name, theta, slopes, pen in candidates:
            chart0 = CocycleChart(knots, theta, m_ref, cfg.chart_grid)
            if self.use_refine:
                chart, gam, dlt, mse = self._refine(chart0, slopes, m_tr, act_tr, knots, m_ref, pen)
            else:
                z0, dlt = _trajectory_ls(chart0.h(m_tr), act_tr, slopes, n_act)
                chart, gam = chart0, slopes
                mse = float(np.mean((chart.h_inv(latent_trajectories(z0, act_tr, gam, dlt)) - m_tr) ** 2))
            score = self._select_score(chart, gam, dlt, m["sel"], ep["sel"].actions)
            if best is None or score < best[0]:
                best = (score, name, chart, gam, dlt, mse)
        score, name, chart, gam, dlt, mse = best
        diag.selected_candidate, diag.select_score, diag.refine_train_mse = name, score, mse

        # Affine gauge: standardize latent states of D_train (conjugates operators, leaves residuals invariant).
        z_tr = latent_trajectories(self._infer_zeta0_raw(chart, m_tr, act_tr, gam, dlt), act_tr, gam, dlt)
        self.chart_, self.gam_, self.dlt_ = chart, gam, dlt
        self.mu_, self.scale_ = float(np.mean(z_tr)), float(np.std(z_tr))
        self.operators_ = [
            AffineOperator(a=float(g), b=float((d + (g - 1.0) * self.mu_) / self.scale_)) for g, d in zip(gam, dlt)
        ]
        self.diagnostics_ = self._certify(diag, m_tr, act_tr, m["cert"], ep["cert"].actions)
        return self.diagnostics_

    # ------------------------------------------------------------------ self-falsification on D_cert
    def _certify(self, diag: LCDiagnostics, m_tr: np.ndarray, act_tr: np.ndarray,
                 m_cert: np.ndarray, act_cert: np.ndarray) -> LCDiagnostics:
        """Dual-excitation check plus per-action nested structure test in the learned common chart.

        Joint affine conjugacy means EVERY action is affine in ONE chart, so the structural hypothesis is tested
        per action (Bonferroni): affine vs degree-d polynomial maps in zeta = h(m), both fit on D_train and scored
        out-of-sample in measurement space on D_cert with an episode-cluster bootstrap.
        """
        cfg = self.cfg
        n_cert, t1 = m_cert.shape
        start, target, act = m_cert[:, :-1], m_cert[:, 1:], act_cert
        lat = self.chart_.h_inv(self.gam_[act] * self.chart_.h(start) + self.dlt_[act])
        s_f, t_f, a_f = start.reshape(-1), target.reshape(-1), act.reshape(-1)
        null = np.polyval(np.polyfit(s_f, t_f, 3), s_f)
        nost = np.empty_like(t_f)
        for a in range(self.n_actions_):
            nost[a_f == a] = t_f[a_f == a].mean()
        e_lat = float(np.mean((lat.reshape(-1) - t_f) ** 2))
        diag.cert_ratio_null = e_lat / float(np.mean((null - t_f) ** 2))
        diag.cert_ratio_no_state = e_lat / float(np.mean((nost - t_f) ** 2))

        z_tr0, z_tr1 = self.chart_.h(m_tr[:, :-1]).reshape(-1), self.chart_.h(m_tr[:, 1:]).reshape(-1)
        a_tr = act_tr.reshape(-1)
        z_c0 = self.chart_.h(start)
        rng = np.random.default_rng(self.seed)
        boot_idx = rng.integers(0, n_cert, size=(cfg.n_boot, n_cert))
        conf = 1.0 - cfg.structure_alpha / self.n_actions_
        falsified = []
        for a in range(self.n_actions_):
            x, y = z_tr0[a_tr == a], z_tr1[a_tr == a]
            lo, hi = np.quantile(x, [0.01, 0.99])
            zc = np.clip(z_c0, lo, hi)
            sq = {}
            for name, deg in (("aff", 1), ("poly", cfg.nested_degree)):
                pred = self.chart_.h_inv(np.polyval(np.polyfit(x, y, deg), zc))
                sq[name] = np.where(act == a, (pred - target) ** 2, 0.0)
            per_ep = {k: v.sum(1) for k, v in sq.items()}
            ratio = per_ep["aff"].sum() / per_ep["poly"].sum()
            boot = np.log(per_ep["aff"][boot_idx].sum(1) / per_ep["poly"][boot_idx].sum(1))
            diag.cert_action_log_ratio.append(float(np.log(ratio)))
            diag.cert_action_log_ratio_lo.append(float(np.quantile(boot, 1.0 - conf)))
            if diag.cert_action_log_ratio_lo[-1] > np.log(cfg.structure_ratio_max):
                falsified.append(a)
        if diag.cert_ratio_null > cfg.excitation_ratio_max or diag.cert_ratio_no_state > cfg.excitation_ratio_max:
            diag.status, diag.reason = "ABSTAIN", "no_dual_excitation_on_cert"
        elif falsified:
            diag.status, diag.reason = "ABSTAIN", f"joint_affine_conjugacy_falsified_actions{falsified}"
        else:
            diag.status, diag.reason = "APPROVED", "structure_not_falsified_on_cert"
        return diag
