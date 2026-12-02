"""LC2 v2: trajectory prediction, profile claims, and structure equivalence."""

from dataclasses import dataclass, field
from time import process_time

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix
from scipy.stats import norm, t

from mixdog_phase1_single_tool.core.co_jepa_acor import COJEPALearner
from mixdog_phase1_single_tool.core.types import AffineOperator, EpisodeBatch
from mixdog_phase1_single_tool_002.core.lc_jepa import (
    CocycleChart, LCJEPA, _quantile_knots, _second_diff, _trajectory_ls, latent_trajectories,
)

LEARNER_SEED = 2300501
BOOTSTRAP_SEED = 2300502
PENALTIES = (None, 0.1, 0.001, 0.00001)
STRUCTURE_STATES = ("STRUCTURE_WITHIN_TOLERANCE_IN_CLASS", "STRUCTURE_INCONCLUSIVE", "STRUCTURE_REJECTED")


@dataclass(frozen=True)
class LC2Config:
    n_rho_interior: int = 6
    chart_grid: int = 2001
    fit_caps: tuple = (("selection", 60), ("free", 120), ("anchor", 60), ("profile", 80),
                       ("structure", 60), ("translation", 120), ("refit", 120))
    infer_iters: int = 30
    alpha: float = 0.05
    profile_penalty: float = 1e-6
    profile_log_step: float = 0.125
    profile_slope_domain: tuple = (0.5, 2.0)
    structure_tolerance: float = 0.01**2


@dataclass
class LC2Diagnostics:
    status: str = "UNAVAILABLE"
    reason: str = ""
    measurement_status: str = ""
    selected_candidate: str | None = None
    selection_mse: list = field(default_factory=list)
    prediction_kind: str | None = None
    validation_multistep_mse: dict = field(default_factory=dict)
    structure_delta: dict | None = None
    translation: dict | None = None
    slope_claims: list | None = None
    profile: dict | None = None
    reference_action: int | None = None
    optimizer: dict = field(default_factory=dict)
    component_cpu_seconds: dict = field(default_factory=dict)
    prediction_refit: dict | None = None
    fit_cpu_seconds: float = 0.0
    provenance: str = "CORE_GENERATED_INDEPENDENT_PROTOTYPE"


@dataclass
class TrajectoryFit:
    chart: CocycleChart
    slopes: np.ndarray
    offsets: np.ndarray
    initial_states: np.ndarray
    nonlinear: np.ndarray | None
    center: float
    scale: float
    converged: bool
    jac: object
    residual: np.ndarray
    slope_columns: np.ndarray
    nfev: int
    status: int


def _step(z, a, g, d, nonlinear, center, scale):
    lin = g[a]*z + d[a]
    if nonlinear is None:
        return lin
    u = np.tanh((z-center)/scale)
    return lin + (nonlinear[a, 0]+nonlinear[a, 1]*u)*u*u


def _state_path(z0, actions, g, d, nonlinear, center, scale):
    if nonlinear is None:
        return latent_trajectories(z0, actions, g, d)
    z = np.empty((len(z0), actions.shape[1]+1))
    z[:, 0] = z0
    for j, a in enumerate(actions.T):
        z[:, j+1] = _step(z[:, j], a, g, d, nonlinear, center, scale)
    return z


def fit_trajectory_model(chart, m, actions, n_actions, cfg, *, initial=None, penalty=None, fixed=None,
                         nonlinear=False, fit_kind="selection"):
    """TRF in measurement units, with explicit or profiled-out slope coordinates."""
    n, width = m.shape
    n_b = len(chart.theta)
    basis = np.linalg.svd(np.eye(n_b)-1/n_b, full_matrices=False)[0][:, :-1]
    q = n_b-1 if penalty is not None else 0
    fixed = {} if fixed is None else fixed
    free = np.array([a for a in range(n_actions) if a not in fixed], dtype=int)
    ref = float(np.median(m))
    if initial is None:
        g0 = np.ones(n_actions)
        z0, d0 = _trajectory_ls(chart.h(m), actions, g0, n_actions)
    else:
        g0, d0, z0 = initial.slopes, initial.offsets, initial.initial_states
    z_meas = chart.h(m)
    center, scale = float(z_meas.mean()), float(z_meas.std())
    p0 = np.r_[basis.T @ chart.theta if q else [], np.log(g0[free]), d0,
               np.zeros(2*n_actions if nonlinear else 0), z0]
    k = len(p0)-n
    d2 = np.sqrt((penalty or 0)*m.size)*(_second_diff(n_b) @ basis)
    regs = n_b-2 if q else 0
    row, col = np.indices((m.size, k))
    dat = np.arange(m.size)
    rr, rc = np.indices((regs, q))
    rows = np.r_[row.ravel(), dat, rr.ravel()+m.size]
    cols = np.r_[col.ravel(), k+dat//width, rc.ravel()]
    sparsity = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(m.size+regs, len(p0)))

    def unpack(p):
        ch = CocycleChart(chart.knots, basis @ p[:q], ref, cfg.chart_grid) if q else chart
        g = np.empty(n_actions)
        g[free] = np.exp(p[q:q+len(free)])
        for a, slope in fixed.items():
            g[a] = slope
        end = q+len(free)+n_actions
        d = p[end-n_actions:end]
        c = p[end:k].reshape(n_actions, 2) if nonlinear else None
        return ch, g, d, c

    def residual(p):
        ch, g, d, c = unpack(p)
        z = _state_path(p[k:], actions, g, d, c, center, scale)
        return np.r_[(ch.h_inv(z)-m).ravel(), d2 @ p[:q] if q else []]

    cap = dict(cfg.fit_caps)[fit_kind]
    sol = least_squares(residual, p0, jac_sparsity=sparsity, method="trf", x_scale="jac", max_nfev=cap)
    ch, g, d, c = unpack(sol.x)
    return TrajectoryFit(ch, g, d, sol.x[k:], c, center, scale, bool(sol.success), sol.jac, sol.fun[:m.size],
                         q+np.arange(len(free)), sol.nfev, sol.status)


def _paired(samples, critical):
    mean = float(np.mean(samples))
    se = float(np.std(samples, ddof=1)/np.sqrt(len(samples)))
    return {"mean": mean, "se": se, "lo": mean-critical*se, "hi": mean+critical*se}


def _contrast_accepted(contrast, converged):
    return bool(contrast["lo"] <= 0) if converged and np.isfinite(tuple(contrast.values())).all() else None


def structure_outcome(excess, cfg):
    interval = _paired(excess, t.ppf(1-cfg.alpha/2, len(excess)-1))
    tau = cfg.structure_tolerance
    status = ("STRUCTURE_REJECTED" if interval["lo"] > tau else
              "STRUCTURE_WITHIN_TOLERANCE_IN_CLASS" if interval["hi"] <= tau else "STRUCTURE_INCONCLUSIVE")
    return status, interval


def _reference_action(m, actions, n_actions):
    ids = actions.ravel()
    counts = np.bincount(ids, minlength=n_actions)
    sums = np.bincount(ids, weights=np.diff(m, axis=1).ravel()**2, minlength=n_actions)
    return int(np.argmax(np.divide(sums, counts, out=np.full(n_actions, -np.inf), where=counts > 0)))


def _sandwich(fit, shape, critical):
    n, width = shape
    nt = n*width
    jac = fit.jac
    k = jac.shape[1]-n
    x = jac[:nt, :k].toarray().reshape(n, width, k)
    j0 = np.asarray(jac[:nt, k:].sum(axis=1)).reshape(n, width)
    denom = np.sum(j0*j0, axis=1)
    keep = denom > 0
    projection = np.zeros((n, k))
    projection[keep] = np.einsum("ntk,nt->nk", x[keep], j0[keep])/denom[keep, None]
    x -= j0[..., None]*projection[:, None]
    xx = x.reshape(nt, k)
    jpen = jac[nt:, :k].toarray()
    bread = xx.T @ xx + jpen.T @ jpen
    unpenalized = xx.T @ xx
    _, singular, vectors = np.linalg.svd(unpenalized, hermitian=True)
    keep = singular > singular[0]*np.finfo(float).eps*max(xx.shape)
    null_weight = np.sum(vectors[~keep, :][:, fit.slope_columns]**2, axis=0)
    score = np.einsum("ntk,nt->nk", x, fit.residual.reshape(n, width))
    influence = score @ np.linalg.pinv(bread, hermitian=True)
    se = np.sqrt((influence**2).sum(0)*n/(n-1))[fit.slope_columns]
    logg = np.log(fit.slopes)
    intervals = []
    for a, spread in enumerate(critical*se):
        if null_weight[a] > np.sqrt(np.finfo(float).eps):
            intervals.append((0.0, float("inf")))
        else:
            with np.errstate(over="ignore"):
                intervals.append((float(np.exp(logg[a]-spread)), float(np.exp(logg[a]+spread))))
    return intervals, int(keep.sum())


def _initial_chart(m, cfg, *, clipped):
    lo, hi = np.quantile(m, [0.005, 0.995]) if clipped else (m.min(), m.max())
    knots = _quantile_knots(m.ravel(), lo, hi, cfg.n_rho_interior)
    return CocycleChart(knots, np.zeros(len(knots)-4), float(np.median(m)), cfg.chart_grid)


class LC2:
    """Predictive chart selection and inference share measurements, not fit criteria."""

    _infer_affine = LCJEPA._infer_zeta0_raw

    def __init__(self, config=LC2Config(), *, pen_profile=False, fit_refit_candidate=False):
        self.cfg = config
        self.seed = LEARNER_SEED
        self.pen_profile = pen_profile
        self.fit_refit_candidate = fit_refit_candidate

    def measure(self, obs):
        return self.measurer_.encode(obs)

    def _prediction(self, refit):
        if refit:
            return self.refit_, self.refit_measurer_
        return self.prediction_, self.measurer_

    def encode(self, obs, *, refit=False):
        f, measurer = self._prediction(refit)
        return (f.chart.h(measurer.encode(obs))-self.mu_)/self.scale_

    def coordinate_claim(self):
        return self.diagnostics_.slope_claims

    def _measure_batch(self, ep):
        return self.measure(ep.obs.reshape(-1, ep.obs_dim)).reshape(ep.obs.shape[:2])

    def _path(self, f, m, act, *, fit_initial):
        chart, g, d, c = f.chart, f.slopes, f.offsets, f.nonlinear
        z0 = chart.h(m[:, 0])
        if fit_initial and c is None:
            if not np.any(chart.theta):
                gains = np.column_stack((np.ones(len(z0)), np.cumprod(g[act], axis=1)))
                offsets = latent_trajectories(np.zeros(len(z0)), act, g, d)
                z0 = np.sum(gains*(chart.h(m)-offsets), axis=1)/np.sum(gains*gains, axis=1)
            else:
                z0 = self._infer_affine(chart, m, act, g, d)
        elif fit_initial:
            z0 = self._infer_affine(chart, m, act, g, d)
            for _ in range(self.cfg.infer_iters):
                z = _state_path(z0, act, g, d, c, f.center, f.scale)
                u = np.tanh((z[:, :-1]-f.center)/f.scale)
                factors = g[act]+(2*c[act, 0]*u+3*c[act, 1]*u*u)*(1-u*u)/f.scale
                gains = np.column_stack((np.ones(len(z0)), np.cumprod(factors, axis=1)))
                residual = chart.h_inv(z)-m
                j = gains*chart.h_inv_deriv(z)
                z0 -= np.sum(residual*j, axis=1)/(np.sum(j*j, axis=1)+1e-12)
        return _state_path(z0, act, g, d, c, f.center, f.scale)

    def _loss(self, f, m, act):
        z = self._path(f, m, act, fit_initial=True)
        return np.mean((f.chart.h_inv(z)-m)**2, axis=1)

    def _fit(self, chart, m, a, *, kind, **kwargs):
        f = fit_trajectory_model(chart, m, a, self.n_actions_, self.cfg, fit_kind=kind, **kwargs)
        self.diagnostics_.optimizer.setdefault(kind, []).append({"nfev": f.nfev, "status": f.status})
        return f

    def fit(self, episodes: EpisodeBatch):
        started = process_time()
        self.diagnostics_ = diag = LC2Diagnostics()
        self.n_actions_ = episodes.n_actions
        self.operators_, self.prediction_ = [], None
        self.refit_, self.refit_measurer_ = None, None
        n = episodes.n_episodes
        if n < 25 or episodes.horizon < 2:
            diag.reason = "outer_training_split_cannot_fit_b2"
        else:
            perm = np.random.default_rng(self.seed).permutation(n)
            cut = round(n*0.60)
            self.splits_ = (perm[:cut], perm[cut:cut+round(n*0.20)], perm[cut+round(n*0.20):])
            splits = [episodes.slice_episodes(ix) for ix in self.splits_]
            self.measurer_ = COJEPALearner(enable_stage2=False, seed=self.seed)
            started_measurement = process_time()
            md = self.measurer_.fit(splits[0])
            diag.component_cpu_seconds["measurement"] = process_time()-started_measurement
            diag.measurement_status = md.status
            if md.status == "UNAVAILABLE":
                diag.reason = md.reason
            elif md.status != "APPROVED":
                diag.status, diag.reason = "ABSTAIN", md.reason
            else:
                self._fit_geometry(splits, diag)
        diag.fit_cpu_seconds = process_time()-started
        return diag

    def _fit_geometry(self, splits, diag):
        timings = diag.component_cpu_seconds
        started = process_time()
        m, sel, cert = [self._measure_batch(ep) for ep in splits]
        a, a_sel, a_cert = [ep.actions for ep in splits]
        init = _initial_chart(m, self.cfg, clipped=True)
        base = self._fit(init, m, a, kind="selection")
        candidates = [base] + [self._fit(init, m, a, kind="selection", initial=base, penalty=p) for p in PENALTIES[1:]]
        diag.selection_mse = [float(self._loss(f, sel, a_sel).mean()) if f.converged else None for f in candidates]
        resolved = [i for i, loss in enumerate(diag.selection_mse) if loss is not None]
        if not resolved:
            diag.reason = "selection_fit_nonconvergence"
            timings["selection"] = process_time()-started
            return
        winner = min(resolved, key=diag.selection_mse.__getitem__)
        diag.selected_candidate = "C0" if winner == 0 else f"pen{PENALTIES[winner]:g}"
        prediction = candidates[winner]
        timings["selection"] = process_time()-started

        started = process_time()
        if self.pen_profile:
            penalty = PENALTIES[winner] or 0.0
            free = prediction if winner else self._fit(init, m, a, kind="free", initial=base, penalty=penalty)
        else:
            penalty = self.cfg.profile_penalty
            prof_chart = _initial_chart(m, self.cfg, clipped=False)
            free = self._fit(prof_chart, m, a, kind="free", initial=base, penalty=penalty)
        diag.reference_action = action = _reference_action(m, a, self.n_actions_)
        anchor = self._fit(free.chart, m, a, kind="anchor", initial=free,
                           penalty=penalty, fixed={action: free.slopes[action]})
        anchor_loss = self._loss(anchor, cert, a_cert)
        free_loss = self._loss(free, cert, a_cert)
        timings["profile"] = process_time()-started

        started = process_time()
        alt = self._fit(free.chart, m, a, kind="structure", initial=free, nonlinear=True)
        var = float(np.var(cert))
        diag.status, diag.structure_delta = structure_outcome((free_loss-self._loss(alt, cert, a_cert))/var, self.cfg)
        diag.structure_delta.update(affine_converged=free.converged, nonlinear_converged=alt.converged)
        diag.reason = "heldout_trajectory_equivalence"
        if not (free.converged and alt.converged):
            diag.status, diag.reason = "STRUCTURE_INCONCLUSIVE", "structure_fit_nonconvergence"
        aff_z = self._path(prediction, sel, a_sel, fit_initial=False)
        alt_z = self._path(alt, sel, a_sel, fit_initial=False)
        diag.validation_multistep_mse = {
            "affine": float(np.mean((prediction.chart.h_inv(aff_z[:, 2:])-sel[:, 2:])**2)),
            "nonlinear": float(np.mean((alt.chart.h_inv(alt_z[:, 2:])-sel[:, 2:])**2)),
        }
        use_alt = (diag.status == "STRUCTURE_REJECTED" and
                   diag.validation_multistep_mse["nonlinear"] < diag.validation_multistep_mse["affine"])
        diag.prediction_kind = "nonlinear" if use_alt else "affine"
        self.prediction_ = alt if use_alt else prediction
        z = self.prediction_.chart.h(m)
        self.mu_, self.scale_ = float(z.mean()), float(z.std())
        self.operators_ = [] if diag.status == "STRUCTURE_REJECTED" else self._operators(self.prediction_)
        timings["structure"] = process_time()-started

        started = process_time()
        critical = float(norm.ppf(1-self.cfg.alpha/(2*self.n_actions_)))
        trans = self._fit(anchor.chart, m, a, kind="translation", initial=anchor, penalty=penalty,
                          fixed=dict.fromkeys(range(self.n_actions_), 1.0))
        diff = _paired((self._loss(trans, cert, a_cert)-anchor_loss)/var, norm.ppf(1-self.cfg.alpha))
        trans_ok = _contrast_accepted(diff, anchor.converged and trans.converged)
        diag.translation = {**diff, "accepted": trans_ok, "fit_converged": trans.converged,
                            "anchor_converged": anchor.converged}
        timings["translation"] = process_time()-started
        if diag.status != "STRUCTURE_REJECTED":
            started = process_time()
            diag.profile, diag.slope_claims = self._profile(free, anchor, action, m, a, cert, a_cert,
                                                             anchor_loss, var, penalty, critical, trans_ok)
            timings["profile"] += process_time()-started
        if self.fit_refit_candidate:
            started = process_time()
            self._fit_refit(splits[:2], PENALTIES[winner], use_alt, penalty)
            timings["refit"] = process_time()-started

    def _fit_refit(self, splits, prediction_penalty, nonlinear, profile_penalty):
        train, select = splits
        union = EpisodeBatch(np.concatenate((train.obs, select.obs)), np.concatenate((train.actions, select.actions)),
                             train.n_actions)
        measurer = COJEPALearner(enable_stage2=False, seed=self.seed)
        md = measurer.fit(union)
        info = self.diagnostics_.prediction_refit = {"episodes": union.n_episodes, "measurement_status": md.status,
                                                     "available": False}
        if md.status != "APPROVED":
            return
        m = measurer.encode(union.obs.reshape(-1, union.obs_dim)).reshape(union.obs.shape[:2])
        chart = _initial_chart(m, self.cfg, clipped=not nonlinear or self.pen_profile)
        if nonlinear:
            base = self._fit(chart, m, union.actions, kind="refit", penalty=profile_penalty)
            f = self._fit(base.chart, m, union.actions, kind="refit", initial=base, nonlinear=True)
            info["converged"] = base.converged and f.converged
        else:
            base = self._fit(chart, m, union.actions, kind="refit")
            f = base if prediction_penalty is None else self._fit(chart, m, union.actions, kind="refit",
                                                                  initial=base, penalty=prediction_penalty)
            info["converged"] = f.converged
        if info["converged"]:
            self.refit_measurer_, self.refit_ = measurer, f
            info["available"] = True

    def _operators(self, f):
        return [AffineOperator(float(g), float((d+(g-1)*self.mu_)/self.scale_)) for g, d in zip(f.slopes, f.offsets)]

    def _profile(self, free, anchor, action, m, a, cert, a_cert, ref_loss, var, penalty, critical, trans_ok):
        paths = []
        info = {"reference_action": action, "penalty": penalty, "clipped_knots": self.pen_profile,
                "free_converged": free.converged, "free_slopes": free.slopes.tolist(),
                "anchor_converged": anchor.converged, "anchor_slopes": anchor.slopes.tolist(),
                "interval_source": None, "paths": paths}
        log_start = np.log(anchor.slopes[action])
        limits = np.log(self.cfg.profile_slope_domain)
        accepted = [anchor.slopes]
        ends = []
        for direction, limit in zip((-1, 1), limits, strict=True):
            best, cur = anchor, log_start
            rows = []
            stop = "DOMAIN_BOUNDARY" if anchor.converged else "ANCHOR_NONCONVERGENCE"
            while (limit-cur)*direction > 0:
                cur = max(limit, cur-self.cfg.profile_log_step) if direction < 0 else min(limit, cur+self.cfg.profile_log_step)
                step = self._fit(best.chart, m, a, kind="profile", initial=best, penalty=penalty,
                                 fixed={action: float(np.exp(cur))})
                contrast = _paired((self._loss(step, cert, a_cert)-ref_loss)/var, critical)
                ok = _contrast_accepted(contrast, step.converged and anchor.converged)
                rows.append({"fixed_slope": float(np.exp(cur)), "slopes": step.slopes.tolist(),
                             **contrast, "accepted": ok, "converged": step.converged})
                if ok is None or not ok:
                    stop = ("ANCHOR_NONCONVERGENCE" if not anchor.converged else
                            "NONCONVERGENCE" if not step.converged else
                            "NONFINITE_CONTRAST" if ok is None else "REJECTED")
                    break
                accepted.append(step.slopes)
                best = step
            paths.append({"direction": direction, "stop": stop, "points": rows})
            if stop == "DOMAIN_BOUNDARY":
                ends.append((direction, best.slopes))

        if not anchor.converged:
            return info, None
        accepted = np.asarray(accepted)
        lo, hi = accepted.min(axis=0), accepted.max(axis=0)
        sandwich, rank = _sandwich(free, m.shape, critical) if free.converged else ([(None, None)]*len(lo), None)
        info["sandwich_rank"] = rank
        info["interval_source"] = "PROFILE_PLUS_SANDWICH" if free.converged else "PROFILE_ONLY"
        bounds = []
        for j, (slo, shi) in enumerate(sandwich):
            lo_open = any(end[j] == lo[j] and (lo[j] != hi[j] or (j == action and sign < 0)) for sign, end in ends)
            hi_open = any(end[j] == hi[j] and (lo[j] != hi[j] or (j == action and sign > 0)) for sign, end in ends)
            l, h = (lo[j], hi[j]) if slo is None else (min(lo[j], slo), max(hi[j], shi))
            if trans_ok is not False:
                l, h = min(l, 1.0), max(h, 1.0)
            bounds.append({"action": j, "scope": "conditional_on_learned_measurement",
                           "profile_lo": float(lo[j]), "profile_hi": float(hi[j]),
                           "sandwich_lo": slo, "sandwich_hi": shi if shi is not None and np.isfinite(shi) else None,
                           "lo": float(l), "hi": float(h) if np.isfinite(h) else None,
                           "lower_censored": bool(lo_open),
                           "upper_censored": bool(hi_open)})
            if trans_ok is None:
                bounds[-1]["translation_reference_unresolved"] = True
            if self.diagnostics_.status == "STRUCTURE_INCONCLUSIVE":
                bounds[-1]["structure_unconfirmed"] = True
        return info, bounds

    def rollout_latent(self, obs, actions, *, refit=False):
        f, measurer = self._prediction(refit)
        z0 = f.chart.h(measurer.encode(obs))
        z = _state_path(z0, actions, f.slopes, f.offsets, f.nonlinear, f.center, f.scale)[:, -1]
        return (z-self.mu_)/self.scale_

    def rollout_measurement(self, obs, actions):
        f = self.prediction_
        return f.chart.h_inv(self.rollout_latent(obs, actions)*self.scale_+self.mu_)
