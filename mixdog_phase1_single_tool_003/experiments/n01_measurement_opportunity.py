"""Paired non-reporting test of measurement opportunity; run as a module."""

import os
import sys
from time import perf_counter, process_time

START_CPU, START_WALL = process_time(), perf_counter()
THREAD_ENV = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
for variable in THREAD_ENV:
    os.environ[variable] = "1"

from functools import partial
from pathlib import Path
import json

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_info, threadpool_limits

from mixdog_phase1_single_tool.core.co_jepa_acor import (
    COJEPALearner,
    _eval_1step_errors,
    _eval_kstep_r2,
    _extract_kstep,
    _extract_transitions,
    _fit_operators_ols,
)
from mixdog_phase1_single_tool.core.types import AffineOperator, EpisodeBatch
from mixdog_phase1_single_tool.eval import metrics
from mixdog_phase1_single_tool_002.core.lc_jepa import LCJEPA
from mixdog_phase1_single_tool_002.eval.ngv_eval import json_compatible
from mixdog_phase1_single_tool_003.eval.opportunity_worlds import (
    REGIMES, build_opportunity_world, oracle_inverse,
)


ROOTS = tuple(range(2300400, 2300408))
LEARNER_SEED = 2300498
BOOTSTRAP_SEED = 2300499
N_BOOTSTRAP = 10000
FIXED = ("fixed_B2", "fixed_ACOR_V3", "fixed_LCJEPA")
ADAPTIVE = ("controllable_RKHS", "large_RKHS", "RFF_1536", "random_MLP_1536", "polynomial4_exact",
            "spectral_tensor")
ORACLE = "oracle_sensor_inverse"
PROBE = "oracle_fixed_feature_probe"
PRIMARY = ("target_abs_corr_static", "target_k5_nmse")
PRACTICAL = {
    "fixed_corr_max": 0.90, "oracle_corr_min": 0.97, "oracle_nmse_max": 0.08,
    "oracle_adaptive_corr_gap_min": 0.05, "adaptive_oracle_nmse_gap_min": 0.10,
}
OUTPUT = Path(__file__).resolve().parents[1] / "results" / "n01_measurement_opportunity_nonreporting.json"
DEFAULT_B2 = partial(COJEPALearner, enable_stage2=False, seed=LEARNER_SEED)


def episode_splits(batch):
    idx = np.random.default_rng(LEARNER_SEED).permutation(batch.n_episodes)
    n_tr, n_sel = round(0.60 * len(idx)), round(0.20 * len(idx))
    return idx[:n_tr], idx[n_tr:n_tr + n_sel], idx[n_tr + n_sel:]


def flat(batch):
    return batch.obs.reshape(-1, batch.obs_dim)


class ProjectedB2:
    def fit(self, batch):
        tr, _, _ = episode_splits(batch)
        data = batch.slice_episodes(tr)
        x0, a, x2 = _extract_kstep(data, 2)
        delta = x2 - x0
        group_means = np.stack([delta[a[:, 0] == i].mean(axis=0) for i in range(batch.n_actions)])
        within = delta - group_means[a[:, 0]]
        cov = within.T @ within / len(within)
        vals, vecs = np.linalg.eigh(cov)
        whitening = vecs / np.sqrt(vals + 0.05 * vals.mean())
        effect = (group_means - group_means.mean(axis=0)) @ whitening
        self.proj = whitening @ np.linalg.svd(effect, full_matrices=False)[2][:3].T
        self.base = DEFAULT_B2()
        diag = self.base.fit(EpisodeBatch(batch.obs @ self.proj, batch.actions, batch.n_actions))
        self.operators_ = self.base.operators_
        self.n_actions_ = batch.n_actions
        return diag

    def encode(self, x):
        return self.base.encode(x @ self.proj)

    rollout_latent = COJEPALearner.rollout_latent


class KernelBank:
    def __init__(self, kind, x):
        self.kind = kind
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        dim = x.shape[-1]
        rng = np.random.default_rng(np.random.SeedSequence(LEARNER_SEED, spawn_key=(1,)))
        if kind == "rff":
            standardized = self.standard(x[:300])
            sq = cdist(standardized, standardized, "sqeuclidean")
            bw = np.sqrt(np.median(sq[np.triu_indices_from(sq, 1)]))
            scales = bw * np.repeat([0.5, 1.0, 2.0], 512)
            self.w1 = rng.normal(size=(dim, 1536)) / scales
            self.b1 = rng.uniform(0, 2 * np.pi, 1536)
        elif kind == "mlp":
            self.w1 = rng.normal(size=(dim, 768)) / np.sqrt(dim)
            self.b1 = rng.normal(size=768)
            self.w2 = rng.normal(size=(768, 768)) / np.sqrt(768)
            self.b2 = rng.normal(size=768)
        elif kind == "tensor":
            centered = x - self.mean
            vals, vecs = np.linalg.eigh(centered.T @ centered / len(centered))
            self.axes = vecs[:, ::-1]
            self.axis_scale = np.sqrt(vals[::-1])
            pairs = np.triu_indices(dim, 1)
            strength = np.abs(
                np.corrcoef((centered @ self.axes / self.axis_scale).T ** 2)[pairs]
            )
            blocks = []
            for j in np.argsort(strength)[::-1]:
                a, b = pairs[0][j], pairs[1][j]
                if all(a not in pair and b not in pair for pair in blocks):
                    blocks.append((a, b))
                if len(blocks) == 4:
                    break
            self.blocks = np.asarray(blocks)

    def standard(self, x):
        return (x - self.mean) / self.scale

    def embed(self, x):
        if self.kind == "tensor":
            z = ((x - self.mean) @ self.axes / self.axis_scale)[:, self.blocks]
            z = np.clip(z, -3.0, 3.0)
            for j in range(4):
                cols = np.arange(4) != j
                amp = np.linalg.norm(z[:, cols], axis=-1, keepdims=True)
                phasors = z[:, cols] / np.maximum(amp, 0.1)
                factors = np.concatenate((z[:, j:j + 1], phasors), axis=1)
                joint = np.einsum("na,nb,nc,nd->nabcd", *factors.transpose(1, 0, 2))
                if j == 0:
                    features = [joint.reshape(len(x), -1)]
                else:
                    features.append(joint.reshape(len(x), -1))
            return np.concatenate(features, axis=1)
        z = self.standard(x)
        linear = z / np.sqrt(z.shape[1])
        if self.kind == "rff":
            nonlin = np.sqrt(2 / 1536) * np.cos(z @ self.w1 + self.b1)
            return np.column_stack((0.5 * linear, nonlin))
        if self.kind == "mlp":
            h = np.tanh(z @ self.w1 + self.b1)
            v = np.maximum(h @ self.w2 + self.b2, 0.0)
            return np.column_stack((0.5 * linear, h / np.sqrt(768), v / np.sqrt(768)))
        z = np.column_stack((linear, np.full(len(x), np.sqrt(0.5))))
        return z / np.linalg.norm(z, axis=1, keepdims=True)

    def gram(self, x, y):
        dot = x @ y.T
        return dot**4 if self.kind == "poly" else dot


def observable_scores(z0, a, z1, z02, a2, z2, ops, n_actions):
    err, blind_a, blind_x = _eval_1step_errors(z0, a, z1, ops, n_actions)
    if min(blind_a, blind_x) < 1e-10:
        return -np.inf, (-np.inf,) * 3
    values = (
        1 - err / blind_a, 1 - err / blind_x,
        _eval_kstep_r2(z02, a2, z2, ops, n_actions),
    )
    return min(values[:2]) + 0.5 * values[2], values


class InstrumentCoordinate:
    """Kernel ridge on randomized lagged actions followed by observable scalar selection."""

    def __init__(self, kind):
        self.kind = kind

    def fit(self, batch):
        tr, sel, cert = [batch.slice_episodes(i) for i in episode_splits(batch)]
        self.n_actions_ = n_act = batch.n_actions
        self.bank = KernelBank(self.kind, flat(tr))
        _, words, y2 = _extract_kstep(tr, 2)
        self.anchors = self.bank.embed(y2)
        gram = self.bank.gram(self.anchors, self.anchors)
        means = gram.mean(axis=0)
        centered = gram - means[:, None] - means[None, :] + means.mean()
        vals, vecs = np.linalg.eigh(centered)
        freq = np.eye(n_act)[words[:, 0]]
        rhs = vecs.T @ (freq - freq.mean(axis=0))

        def projected(ds):
            g = self.bank.gram(self.bank.embed(flat(ds)), self.anchors)
            return (g - g.mean(axis=1, keepdims=True) - means + means.mean()) @ vecs

        u_tr, u_sel = map(projected, (tr, sel))

        def views(ds, z):
            z = z.reshape(ds.n_episodes, ds.horizon + 1)
            a = ds.actions
            a2 = np.stack((a[:, :-1], a[:, 1:]), axis=-1).reshape(-1, 2)
            return z[:, :-1].ravel(), a.ravel(), z[:, 1:].ravel(), z[:, :-2].ravel(), a2, z[:, 2:].ravel()

        best = None
        for penalty in (0.0001, 0.001, 0.01, 0.1):
            w = rhs / (np.maximum(vals, 0.0)[:, None] + penalty * np.trace(centered))
            q = np.linalg.svd(u_tr @ w, full_matrices=False)[2].T
            for j in range(min(4, n_act - 1)):
                coef = w @ q[:, j]
                train_z = u_tr @ coef
                if train_z.std() < 1e-10:
                    continue
                train_view = views(tr, train_z)
                ops = _fit_operators_ols(*train_view[:3], n_act)
                score, _ = observable_scores(*views(sel, u_sel @ coef), ops, n_act)
                if np.isfinite(score) and (best is None or score > best[0]):
                    best = score, vecs @ coef, ops, penalty, j
        if best is None:
            return {"status": "UNAVAILABLE", "reason": "no_valid_observable_candidate"}
        _, coef, self.operators_, penalty, axis = best
        self.coef = coef - coef.mean()
        self.intercept = -means @ self.coef
        _, cert_r2 = observable_scores(*views(cert, self.encode(flat(cert))), self.operators_, n_act)
        approved = all(r >= t for r, t in zip(cert_r2, (0.70, 0.70, 0.65), strict=True))
        return {"status": "APPROVED" if approved else "ABSTAIN", "reason": "observable_cert_gate",
                "ridge": penalty, "axis": axis, "cert_r2": cert_r2}

    def encode(self, x):
        return self.bank.gram(self.bank.embed(x), self.anchors) @ self.coef + self.intercept

    rollout_latent = COJEPALearner.rollout_latent


class InverseOracle:
    def __init__(self, inverse, operators=None):
        self.encode = inverse
        self.operators_ = operators
        self.n_actions_ = 6

    def fit(self, batch):
        train = batch.slice_episodes(episode_splits(batch)[0])
        x0, a, x1 = _extract_transitions(train)
        self.operators_ = _fit_operators_ols(self.encode(x0), a, self.encode(x1), train.n_actions)
        return {"status": "ORACLE", "reason": "privileged_sensor_inverse_observation_only_at_prediction"}

    rollout_latent = COJEPALearner.rollout_latent


class ShiftCalibration:
    """Unpaired target-only refit; align gauges by matching operators for shared action IDs."""

    def fit(self, source, target):
        self.source, self.target = DEFAULT_B2(), DEFAULT_B2()
        ds, dt = self.source.fit(source), self.target.fit(target)
        if "UNAVAILABLE" in (ds.status, dt.status):
            return {"status": "UNAVAILABLE", "reason": f"source:{ds.reason};target:{dt.reason}"}
        s, t = self.source.operators_, self.target.operators_
        design = np.array([(op.b, 1 - target_op.a) for op, target_op in zip(s, t, strict=True)])
        scale, bias = np.linalg.lstsq(design, [op.b for op in t], rcond=None)[0]
        self.aligned = InverseOracle(
            lambda x: (self.target.encode(x) - bias) / scale,
            [AffineOperator(op.a, (op.b + (op.a - 1) * bias) / scale) for op in t],
        )
        return {"status": dt.status, "reason": "target_refit_with_action_gauge_alignment",
                "source_status": ds.status, "alignment_scale": scale, "alignment_bias": bias}


def fit_arm(model, *args):
    wall, cpu = perf_counter(), process_time()
    diag = model.fit(*args)
    if not isinstance(diag, dict):
        diag = {"status": diag.status, "reason": diag.reason}
    return {"fit_cpu_seconds": process_time() - cpu, "fit_wall_seconds": perf_counter() - wall, **diag}


def static_corr(model, ds):
    return metrics.coordinate_alignment(model.encode(flat(ds.batch)), ds.canonical_u.ravel())["abs_corr"]


def score(model, target_model, bundle, status):
    target_ds = bundle.eval_ood if bundle.world_type == "sensor_shift" else bundle.eval_id
    train_idx = episode_splits(bundle.train.batch)[0]
    train = bundle.train.batch.slice_episodes(train_idx)
    u_tr = bundle.train.canonical_u[train_idx].ravel()
    available = status != "UNAVAILABLE"
    gauge = metrics.fit_affine_gauge_z_to_u(model.encode(flat(train)), u_tr) if available else None
    report = {"slope_mae": metrics.slope_recovery_mae(target_model, bundle.spec) if available else None}
    for name, mdl, ds, k in (
        ("id", model, bundle.eval_id, 8),
        ("ood", target_model, bundle.eval_ood, 5),
        ("target", target_model if bundle.world_type == "sensor_shift" else model, target_ds, 5),
    ):
        u = ds.canonical_u[:, k]
        prior = float(np.mean((u - np.mean(u_tr)) ** 2) / np.var(u))
        corr = static_corr(mdl, ds) if available else None
        nmse = metrics.eval_latent_rollout_nmse(mdl.rollout_latent, *gauge, ds, k) if available else None
        report.update({
            f"{name}_abs_corr_static_raw": corr,
            f"{name}_abs_corr_static": corr if available else 0.0,
            f"{name}_k{k}_nmse_raw": nmse,
            f"{name}_k{k}_nmse": nmse if available else prior,
            f"{name}_k{k}_nmse_gated": nmse if status in ("APPROVED", "ORACLE") else prior,
        })
    if isinstance(model, LCJEPA) and available:
        filtered = model.infer_states(target_ds.batch.obs, target_ds.batch.actions, filtered=True)
        report["target_abs_corr_filtered"] = metrics.coordinate_alignment(
            filtered.ravel(), target_ds.canonical_u.ravel()
        )["abs_corr"]
    return report


def fixed_feature_probe(model, bundle):
    train_idx = episode_splits(bundle.train.batch)[0]
    train_x = flat(bundle.train.batch.slice_episodes(train_idx))
    f = model.feature_map_.transform(train_x)
    u = bundle.train.canonical_u[train_idx].ravel()
    w = np.linalg.lstsq(np.column_stack([f, np.ones(len(f))]), u, rcond=None)[0]
    ds = bundle.eval_ood if bundle.world_type == "sensor_shift" else bundle.eval_id
    view = model.feature_map_.transform(flat(ds.batch))
    return metrics.coordinate_alignment(view @ w[:-1] + w[-1], ds.canonical_u.ravel())["abs_corr"]


def evaluate(root, regime):
    world = build_opportunity_world(root, regime)
    bundle = world.bundle
    train = bundle.train.batch
    models = {
        "fixed_B2": DEFAULT_B2(),
        "fixed_ACOR_V3": COJEPALearner(seed=LEARNER_SEED),
        "fixed_LCJEPA": LCJEPA(seed=LEARNER_SEED),
        "controllable_RKHS": ProjectedB2(),
        "large_RKHS": DEFAULT_B2(n_landmarks=192, max_pca_dim=64),
        "RFF_1536": InstrumentCoordinate("rff"),
        "random_MLP_1536": InstrumentCoordinate("mlp"),
        "polynomial4_exact": InstrumentCoordinate("poly"),
        "spectral_tensor": InstrumentCoordinate("tensor"),
    }
    out = {}
    for name, model in models.items():
        result = fit_arm(model, train)
        result["metrics"] = score(model, model, bundle, result["status"])
        out[name] = result
    oracle = InverseOracle(partial(oracle_inverse, rotation=bundle.spec.rot_matrix, regime=regime))
    result = fit_arm(oracle, train)
    oracle_target = InverseOracle(
        partial(oracle_inverse, rotation=world.target_rotation, regime=regime), oracle.operators_,
    )
    result["metrics"] = score(oracle, oracle_target, bundle, result["status"])
    out[ORACLE] = result
    wall, cpu = perf_counter(), process_time()
    fmap_model = models["fixed_B2"]
    probe_available = fmap_model.feature_map_ is not None
    value = fixed_feature_probe(fmap_model, bundle) if probe_available else None
    out[PROBE] = {
        "status": "ORACLE" if probe_available else "UNAVAILABLE",
        "reason": "state_supervised_linear_readout_of_frozen_48_landmark_feature_span",
        "fit_cpu_seconds": process_time() - cpu, "fit_wall_seconds": perf_counter() - wall,
        "metrics": {"target_abs_corr_static": value},
    }
    if world.target_calibration is not None:
        calibration = ShiftCalibration()
        result = fit_arm(calibration, train, world.target_calibration)
        result["metrics"] = score(
            calibration.source, getattr(calibration, "aligned", None), bundle, result["status"],
        )
        out["target_B2_calibrated"] = result
    return {
        "obs_dim": train.obs_dim, "train_episodes": train.n_episodes,
        "train_horizon": train.horizon, "n_actions": train.n_actions,
        "stream_keys": bundle.seeds, "arms": out,
    }


def ci(sample):
    values = np.asarray(sample, dtype=float)
    finite = np.isfinite(values)
    out = dict(n_valid=int(finite.sum()), n_total=len(values), mean=None, lo=None, hi=None)
    if finite.all():
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        idx = rng.integers(0, len(values), (N_BOOTSTRAP, len(values)))
        lo, hi = np.quantile(values[idx].mean(axis=1), [0.025, 0.975])
        out.update(mean=values.mean(), lo=lo, hi=hi)
    return out


def summarize(rows, extra_adaptive=None):
    summary = {}
    for regime in REGIMES:
        runs = [r["regimes"][regime]["arms"] for r in rows]
        summary_arms, series = {}, {}
        for arm in runs[0]:
            arm_runs = [r[arm] for r in runs]
            tags = sorted({k for row in arm_runs for k in row["metrics"]})
            series[arm] = {k: np.array([r["metrics"].get(k) for r in arm_runs], dtype=float) for k in tags}
            summary_arms[arm] = {
                "metrics": {k: ci(v) for k, v in series[arm].items()},
                "status_counts": {s: sum(r["status"] == s for r in arm_runs)
                                  for s in sorted({r["status"] for r in arm_runs})},
                "fit_cpu_seconds": ci([r["fit_cpu_seconds"] for r in arm_runs]),
                "fit_wall_seconds": ci([r["fit_wall_seconds"] for r in arm_runs]),
            }
        adaptive = ADAPTIVE + (extra_adaptive or {}).get(regime, ())
        for label, pool in (("fixed_envelope", FIXED), ("adaptive_envelope", adaptive),
                            ("nongrad_envelope", FIXED + adaptive)):
            series[label] = {
                m: agg([series[a][m] for a in pool], axis=0)
                for m, agg in zip(PRIMARY, (np.max, np.min), strict=True)
            }
            summary_arms[label] = {"metrics": {k: ci(v) for k, v in series[label].items()}}
        pairs = {}
        for arm, values in series.items():
            for comparator in ("fixed_B2", "fixed_envelope", ORACLE):
                if arm != comparator:
                    pairs[f"{arm}_minus_{comparator}"] = {
                        m: ci(values[m] - series[comparator][m]) for m in PRIMARY if m in values
                    }
        corr, nmse = PRIMARY
        oracle = summary_arms[ORACLE]["metrics"]
        gap = pairs[f"nongrad_envelope_minus_{ORACLE}"]
        fixed_upper = summary_arms["fixed_envelope"]["metrics"][corr]["hi"]
        probe_upper = summary_arms[PROBE]["metrics"][corr]["hi"]
        gates = {
            "fixed_fails": fixed_upper < PRACTICAL["fixed_corr_max"],
            "fixed_span_probe_fails": probe_upper is not None and probe_upper < PRACTICAL["fixed_corr_max"],
            "oracle_succeeds": (
                oracle[corr]["lo"] > PRACTICAL["oracle_corr_min"] and oracle[nmse]["hi"] < PRACTICAL["oracle_nmse_max"]
            ),
            "nongrad_does_not_close": (
                -gap[corr]["hi"] > PRACTICAL["oracle_adaptive_corr_gap_min"]
                and gap[nmse]["lo"] > PRACTICAL["adaptive_oracle_nmse_gap_min"]
            ),
            "shared_sensor_identifiable_in_principle": regime != "sensor_shift",
        }
        summary[regime] = {
            "arms": summary_arms, "paired_differences": pairs, "gates": gates,
            "measurement_opportunity": all(gates.values()),
        }
    return summary


def main():
    rows = []
    with threadpool_limits(limits=1):
        pools = threadpool_info()
        assert pools and all(p["num_threads"] == 1 for p in pools)
        for root in ROOTS:
            regimes = {}
            for regime in REGIMES:
                regimes[regime] = evaluate(root, regime)
                assert process_time() - START_CPU < 0.4 * 3600
            rows.append({"root": root, "regimes": regimes})
            print(f"{root}: {process_time() - START_CPU:.2f} CPU s", flush=True)
        summary = summarize(rows)
    payload = {
        "study": "P1ST-003", "experiment": "N01", "nonreporting": True,
        "roots": ROOTS, "learner_seed": LEARNER_SEED, "bootstrap_seed": BOOTSTRAP_SEED,
        "regimes": REGIMES, "practical_thresholds": PRACTICAL,
        "methods": {
            "primary_target": "ID except sensor_shift, for which it is the independently rotated target.",
            "static_metric": "P1ST-002 held-out absolute Pearson correlation; unavailable mapped to 0 in primary summaries.",
            "rollout_metric": "P1ST-002 k=5 NMSE from x0; affine gauge fit evaluator-only on training split; "
                              "ungated except unavailable maps to train-mean prior; gated results also recorded.",
            "envelopes": "Per-seed max correlation/min error, separately. Test-oracle rankings only, not realizable selectors.",
            "ci": "Pointwise 95% seed-paired percentile bootstrap; 10,000 draws; no multiplicity adjustment.",
            "target_calibration": "Extra 180 independent target observation/action episodes, no pairing or state. "
                                  "Diagnostic only; excluded from source-only envelopes.",
            "feature_probe": "Oracle-only supervised affine least squares in the exact frozen B2 feature span. "
                             "Diagnostic, not an upper bound for every possible readout.",
            "oracle": "Uses privileged sensor inverse including rotation and sensor formula; same noisy observations "
                      "and OLS action operators fit from the same training split. Clean state used only by evaluator.",
            "phase_entangled": "No linear signed-state signal in population; a fourth-order multiplicative inverse "
                               "exists; spectral_tensor uses data-driven covariance axes and squared-coordinate dependence.",
            "random_banks": "RFF and random 2-layer NumPy MLP, each with 1536 random units and linear skip. "
                            "These, exact degree-4 kernel, and spectral tensor use lag-2 action ridge and observable selection.",
            "frozen_LC": "Full frozen SciPy finite-difference chart refinement; no neural training or backward pass.",
        },
        "compute": {
            "cpu_seconds": process_time() - START_CPU, "wall_seconds": perf_counter() - START_WALL,
            "cpu_budget_seconds": 0.4 * 3600,
            "thread_env": {k: os.environ[k] for k in THREAD_ENV}, "threadpools": pools,
            "torch_loaded": "torch" in sys.modules,
        },
        "runs": rows, "summary": summary,
    }
    OUTPUT.parent.mkdir(exist_ok=True)
    with OUTPUT.open("x", encoding="utf-8") as handle:
        json.dump(json_compatible(payload), handle, allow_nan=False, indent=2)
        handle.write("\n")
    for regime, result in summary.items():
        print(regime, result["gates"], flush=True)


if __name__ == "__main__":
    main()
