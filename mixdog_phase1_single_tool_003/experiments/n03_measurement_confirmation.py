"""Fixed-protocol fresh-seed confirmation with learner-visible arm selection."""

from mixdog_phase1_single_tool_003.experiments import n01_measurement_opportunity as n01
from mixdog_phase1_single_tool_003.experiments import n02_structured_measurement_controls as n02

from dataclasses import replace
from functools import partial
import json
import math
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from mixdog_phase1_single_tool.core.co_jepa_acor import COJEPALearner
from mixdog_phase1_single_tool.core.types import AffineOperator, EpisodeBatch
from mixdog_phase1_single_tool.eval import metrics
from mixdog_phase1_single_tool_002.core.lc_jepa import LCJEPA
from mixdog_phase1_single_tool_003.eval.n03_retina_worlds import RetinaInverse, build_retina_world
from mixdog_phase1_single_tool_003.eval.opportunity_worlds import (
    REGIMES as OLD_REGIMES, build_opportunity_world, oracle_inverse,
)


ROOTS = tuple(range(2300410, 2300422))
REGIMES = {**OLD_REGIMES, "retina": "48-pixel Gaussian bump target, differing from three autonomous bumps only in width."}
PROBE_EPISODES = (108, 1000)
MARGINS = {"correlation_loss": 0.05, "excess_k5_nmse": 0.10, "relative_multiplier": 1.25}
BUDGET = 900.0
FAILED_START_CPU_UPPER_BOUND = 12.0
OUTPUT = n01.OUTPUT.with_name("n03_measurement_confirmation_nonreporting.json")
FAMILIES = ("fixed", "adaptive", "any")
METRICS = n01.PRIMARY


class MatchedFilterRKHS:
    """Fixed multi-width position, peak, and soft peak pooling, then frozen B2."""

    def fit(self, batch):
        dim = batch.obs_dim
        self.positions = np.linspace(-1.0, 1.0, dim)
        offsets = np.arange(dim)[:, None] - np.arange(dim)
        banks = np.exp(-0.5 * (offsets[None] / np.geomspace(0.75, 4.5, 7)[:, None, None]) ** 2)
        self.banks = banks / np.sqrt((banks**2).sum(axis=1, keepdims=True))
        self.base = n01.DEFAULT_B2()
        diag = self.base.fit(EpisodeBatch(self.pool(batch.obs), batch.actions, batch.n_actions))
        self.n_actions_, self.operators_ = batch.n_actions, self.base.operators_
        return diag

    def pool(self, obs):
        response = np.einsum("...p,wpx->...wx", obs, self.banks)
        diff = response[..., :-1, :] - response[..., 1:, :]
        r = np.concatenate((response, diff), axis=-2)
        peak = r.max(axis=-1)
        weights = np.exp(8 * (r - peak[..., None]))
        pos = (weights @ self.positions) / weights.sum(axis=-1)
        return np.concatenate((peak, pos, self.positions[r.argmax(axis=-1)]), axis=-1)

    def encode(self, x):
        return self.base.encode(self.pool(x))

    rollout_latent = COJEPALearner.rollout_latent


def make_arms(regime):
    arms = {
        "fixed_B2": n01.DEFAULT_B2(),
        "fixed_ACOR_V3": COJEPALearner(seed=n01.LEARNER_SEED),
        "fixed_LCJEPA": LCJEPA(seed=n01.LEARNER_SEED),
        "controllable_RKHS": n01.ProjectedB2(),
        "large_RKHS": n01.DEFAULT_B2(n_landmarks=192, max_pca_dim=64),
        "RFF_1536": n01.InstrumentCoordinate("rff"),
        "random_MLP_1536": n01.InstrumentCoordinate("mlp"),
        "polynomial4_exact": n01.InstrumentCoordinate("poly"),
        "spectral_tensor": n01.InstrumentCoordinate("tensor"),
    }
    if regime in ("wide_distractors", "retina"):
        arms.update(temporal_linear=n02.TemporalCoordinate(), temporal_rank1_RKHS=n02.TemporalRKHS())
    if regime == "phase_entangled":
        arms["quadratic_null_tensor_RKHS"] = n02.QuadraticTensorRKHS()
    if regime == "retina":
        arms["matched_filter_RKHS"] = MatchedFilterRKHS()
    return arms


def selection_score(model, batch):
    z = model.encode(n01.flat(batch)).reshape(batch.n_episodes, batch.horizon + 1)
    if not np.isfinite(z).all():
        return None
    z1 = z[:, 1:].ravel()
    scale = z1.std()
    if scale < 1e-10:
        return None
    z /= scale
    a = batch.actions
    a2 = np.stack((a[:, :-1], a[:, 1:]), axis=-1).reshape(-1, 2)
    values = (z[:, :-1].ravel(), a.ravel(), z[:, 1:].ravel(), z[:, :-2].ravel(), a2, z[:, 2:].ravel())
    ops = [AffineOperator(p.a, p.b / scale) for p in model.operators_]
    score, _ = n01.observable_scores(*values, ops, batch.n_actions)
    return float(score) if np.isfinite(score) else None


def fit_and_select(arms, observed):
    sel = observed.slice_episodes(n01.episode_splits(observed)[1])
    results = {}
    for name, model in arms.items():
        result = n01.fit_arm(model, observed)
        result["D_select"] = (
            selection_score(model, sel) if result["status"] != "UNAVAILABLE" else None
        )
        results[name] = result
    pools = {
        "fixed": tuple(a for a in arms if a in n01.FIXED),
        "adaptive": tuple(a for a in arms if a not in n01.FIXED),
        "any": tuple(arms),
    }
    selected = {}
    for family, pool in pools.items():
        eligible = [a for a in pool if results[a]["D_select"] is not None]
        selected[family] = max(eligible, key=lambda a: results[a]["D_select"], default=None)
    return selected, results, pools


def encode_oracle(world):
    b = world.bundle
    if b.world_type == "retina":
        inverse = target_inverse = RetinaInverse()
    else:
        inverse = partial(oracle_inverse, rotation=b.spec.rot_matrix, regime=b.world_type)
        target_inverse = partial(oracle_inverse, rotation=world.target_rotation, regime=b.world_type)

    def decoded(ds, fn):
        obs = fn(ds.batch.obs)[..., None]
        return replace(ds, batch=EpisodeBatch(obs, ds.batch.actions, ds.batch.n_actions))

    latent = replace(
        b, train=decoded(b.train, inverse), eval_id=decoded(b.eval_id, inverse),
        eval_ood=decoded(b.eval_ood, target_inverse),
    )
    model = n01.InverseOracle(lambda x: x[..., 0])
    result = n01.fit_arm(model, latent.train.batch)
    result["metrics"] = n01.score(model, model, latent, result["status"])
    return result, latent


def span(model):
    if isinstance(model, LCJEPA):
        model = model.measurer_
    if isinstance(model, n01.ProjectedB2):
        return lambda x: model.base.feature_map_.transform(x @ model.proj)
    if isinstance(model, n02.TemporalRKHS):
        return lambda x: model.base.feature_map_.transform(model.projection.encode(x)[..., None])
    if isinstance(model, n02.QuadraticTensorRKHS):
        return lambda x: model.base.feature_map_.transform(model.projector.encode(x))
    if isinstance(model, MatchedFilterRKHS):
        return lambda x: model.base.feature_map_.transform(model.pool(x))
    if isinstance(model, n02.TemporalCoordinate):
        return lambda x: x
    if isinstance(model, n01.InstrumentCoordinate):
        return lambda x: model.bank.gram(model.bank.embed(x), model.anchors)
    return model.feature_map_.transform


def probe_lstsq(f, u):
    fm, um = f.mean(axis=0), u.mean()
    x, y = f - fm, u - um
    vals, vec = np.linalg.eigh(x.T @ x)
    valid = vals > 1e-12 * vals[-1]
    w = vec[:, valid] @ ((vec[:, valid].T @ (x.T @ y)) / vals[valid])
    return w, um - fm @ w


def canonical_metrics(z, ds, generators):
    u = ds.canonical_u
    g, b = np.asarray(generators).T
    pred = z[:, 0].copy()
    for action in ds.batch.actions[:, :5].T:
        pred = g[action] * pred + b[action]
    return {
        METRICS[0]: metrics.coordinate_alignment(z.ravel(), u.ravel())["abs_corr"],
        METRICS[1]: float(np.mean((pred - u[:, 5]) ** 2) / np.var(u[:, 5])),
    }


def attribute(model, world):
    b = world.bundle
    ds = b.eval_ood if b.world_type == "sensor_shift" else b.eval_id
    project = span(model)
    f = project(n01.flat(world.probe_data))
    target = project(n01.flat(ds.batch))
    train_idx = n01.episode_splits(b.train.batch)[0]
    tr = b.train.batch.slice_episodes(train_idx)
    u = b.train.canonical_u[train_idx].ravel()
    a, c = metrics.fit_affine_gauge_z_to_u(model.encode(n01.flat(tr)), u)
    fixed_measurement = a * model.encode(n01.flat(ds.batch)) + c
    out = {"selected_true_operators": canonical_metrics(
        fixed_measurement.reshape(ds.canonical_u.shape), ds, b.spec.generators,
    ), "feature_dimension": f.shape[1]}
    for count in PROBE_EPISODES:
        frames = count * (world.probe_data.horizon + 1)
        w, shift = probe_lstsq(f[:frames], world.probe_state[:count].ravel())
        predictions = (target @ w + shift).reshape(ds.canonical_u.shape)
        out[f"oracle_supervised_span_{count}"] = canonical_metrics(predictions, ds, b.spec.generators)
    return out


def evaluate(root, regime):
    cpu = process_time()
    builder = partial(build_opportunity_world, regime=regime) if regime != "retina" else build_retina_world
    world = builder(root, probe_episodes=PROBE_EPISODES[-1])
    b = world.bundle
    arms = make_arms(regime)
    selected, results, pools = fit_and_select(arms, b.train.batch)
    for name, model in arms.items():
        result = results[name]
        result["metrics"] = n01.score(model, model, b, result["status"])
    choices, diagnostic, optimistic = {}, {}, {}
    for family, pool in pools.items():
        choice = selected[family]
        choices[family] = (results[choice]["metrics"] if choice else n01.score(None, None, b, "UNAVAILABLE"))
        if choice and choice not in diagnostic:
            diagnostic[choice] = attribute(arms[choice], world)
        optimistic[family] = {
            METRICS[0]: max(results[a]["metrics"][METRICS[0]] for a in pool),
            METRICS[1]: min(results[a]["metrics"][METRICS[1]] for a in pool),
        }
    start = process_time()
    oracle, latent = encode_oracle(world)
    oracle["inverse_and_scoring_cpu_seconds"] = process_time() - start
    ds = latent.eval_ood if regime == "sensor_shift" else latent.eval_id
    oracle["true_operators"] = canonical_metrics(ds.batch.obs[..., 0], ds, latent.spec.generators)
    row = {
        "arms": results, "selected_names": selected, "selected_metrics": choices, "oracle": oracle,
        "optimistic_evaluation_only_upper_bound": optimistic, "diagnostic_evaluator_only": diagnostic,
        "obs_dim": b.train.batch.obs_dim, "n_train_episodes": b.train.batch.n_episodes,
        "streams": b.seeds,
    }
    if world.target_calibration is not None:
        calibration = n01.ShiftCalibration()
        result = n01.fit_arm(calibration, b.train.batch, world.target_calibration)
        result["metrics"] = n01.score(
            calibration.source, getattr(calibration, "aligned", None), b, result["status"],
        )
        row["target_B2_calibrated"] = result
    row["cpu_seconds"] = process_time() - cpu
    return row


def metric_cis(rows):
    return {k: n01.ci([r[k] if r is not None else None for r in rows]) for k in METRICS}


def paired(rows, oracle):
    c, n = METRICS
    return {
        "correlation_loss": n01.ci([o[c] - r[c] if r is not None else None for r, o in zip(rows, oracle, strict=True)]),
        "excess_k5_nmse": n01.ci([r[n] - o[n] if r is not None else None for r, o in zip(rows, oracle, strict=True)]),
        "log_k5_nmse_ratio": n01.ci([
            math.log(r[n]) - math.log(o[n]) if r is not None and min(r[n], o[n]) > 0 else None
            for r, o in zip(rows, oracle, strict=True)
        ]),
    }


def decisions(pairs, relative_threshold):
    keys = ("correlation_loss", "excess_k5_nmse")
    if all(pairs[k]["hi"] is not None and pairs[k]["hi"] <= MARGINS[k] for k in keys):
        absolute = "closed"
    elif any(pairs[k]["lo"] is not None and pairs[k]["lo"] > MARGINS[k] for k in keys):
        absolute = "open"
    else:
        absolute = "indeterminate"
    log_ci = pairs["log_k5_nmse_ratio"]
    if log_ci["hi"] is not None and log_ci["hi"] <= relative_threshold:
        relative = "closed"
    elif log_ci["lo"] is not None and log_ci["lo"] > relative_threshold:
        relative = "open"
    else:
        relative = "indeterminate"
    return {"absolute": absolute, "relative": relative, "both_closed": absolute == relative == "closed"}


def summarize(runs):
    summary = {}
    for regime in REGIMES:
        rows = [r["regimes"][regime] for r in runs]
        oracle = [r["oracle"]["metrics"] for r in rows]
        oracle_true = [r["oracle"]["true_operators"] for r in rows]
        groups = {}
        for f in FAMILIES:
            names = [r["selected_names"][f] for r in rows]
            selected = [r["selected_metrics"][f] for r in rows]
            best = [r["optimistic_evaluation_only_upper_bound"][f] for r in rows]
            diagnostic = {}
            for key in ("selected_true_operators", *(f"oracle_supervised_span_{n}" for n in PROBE_EPISODES)):
                vals = [r["diagnostic_evaluator_only"].get(a, {}).get(key) for r, a in zip(rows, names, strict=True)]
                diagnostic[key] = {"metrics": metric_cis(vals), "paired_vs_oracle_same_true_operators": paired(vals, oracle_true)}
            groups[f] = {
                "selected_metrics": metric_cis(selected), "paired_vs_oracle": paired(selected, oracle),
                "selection_counts": {str(a): names.count(a) for a in dict.fromkeys(names)},
                "optimistic_evaluation_only_upper_bound": {"metrics": metric_cis(best), "paired_vs_oracle": paired(best, oracle)},
                "oracle_diagnostic": diagnostic,
            }
        summary[regime] = {
            "groups": groups, "oracle": metric_cis(oracle), "oracle_true_operators": metric_cis(oracle_true),
            "cpu_seconds_per_seed": n01.ci([r["cpu_seconds"] for r in rows]),
        }
        if regime == "sensor_shift":
            cal = [r["target_B2_calibrated"]["metrics"] for r in rows]
            summary[regime]["target_B2_calibrated"] = {"metrics": metric_cis(cal), "paired_vs_oracle": paired(cal, oracle)}
    thresholds = {
        f: math.log(MARGINS["relative_multiplier"])
        + summary["control"]["groups"][f]["paired_vs_oracle"]["log_k5_nmse_ratio"]["hi"]
        for f in FAMILIES
    }
    for row in summary.values():
        for family, group in row["groups"].items():
            group["decisions"] = decisions(group["paired_vs_oracle"], thresholds[family])
        if "target_B2_calibrated" in row:
            cal = row["target_B2_calibrated"]
            cal["decisions_vs_adaptive_control"] = decisions(cal["paired_vs_oracle"], thresholds["adaptive"])
    return summary, thresholds


def main():
    previous_roots = set(n01.ROOTS)
    assert len(ROOTS) == 12 and not previous_roots.intersection(ROOTS)
    rows = []
    with threadpool_limits(limits=1):
        pools = threadpool_info()
        assert pools and all(p["num_threads"] == 1 for p in pools)
        for root in ROOTS:
            results = {}
            for regime in REGIMES:
                results[regime] = evaluate(root, regime)
                assert process_time() - n01.START_CPU + FAILED_START_CPU_UPPER_BOUND < BUDGET
            rows.append({"root": root, "regimes": results})
            print(f"{root}: {process_time() - n01.START_CPU:.2f} CPU s", flush=True)
        summary, thresholds = summarize(rows)
    payload = {
        "study": "P1ST-003", "experiment": "N03", "nonreporting": True, "roots": ROOTS, "regimes": REGIMES,
        "seeds": {"learner": n01.LEARNER_SEED, "bootstrap": n01.BOOTSTRAP_SEED}, "absolute_margins": MARGINS,
        "relative_log_threshold_by_family": thresholds,
        "protocol": {
            "selection": "Within each family, maximize D_select min(action/state R2)+0.5 composition R2 "
                         "in own measurement space. Exclude unavailable/ineligible arms; ties in listed order. "
                         "No certification status preference or evaluator data used. 'any' is a separate observable choice.",
            "reporting": "Paired seed bootstrap percentile 95% CIs (pointwise). Positive losses favor oracle. "
                         "Absolute closed requires both upper bounds within margins; open if a lower bound exceeds "
                         "its margin. Relative open requires lower bound > family-matched control upper bound + "
                         "log(1.25); closed requires upper bound <= that threshold; otherwise indeterminate.",
            "oracle": "Privileged calibrated sensor inverse of noisy observations (retina: known widths/count, "
                      "multi-start coordinate template matching without canonical state or nuisance labels); "
                      "same sample size for fitting affine dynamics. Oracle-supervised probes are separate.",
            "probe": "Evaluator-only affine readout in the selected frozen feature span with 108 and 1,000 "
                     "independent labeled episodes, measured with true dynamics to isolate sensor error. "
                     "Uses full raw linear class for temporal_linear; for chart-based models tests the pre-chart "
                     "span and does not rule out the nonlinear chart or alternative learned feature banks. "
                     "Separate true-operator test preserves selected measurement and evaluator affine gauge.",
            "target": "Primary target is IID except sensor_shift which uses independently rotated observations. "
                      "Independent unpaired 180-episode target refit reported separately.",
            "optimistic_upper_bound": "Uses evaluator metrics per seed after selection; not deployable, "
                                      "metric-wise best of listed arms.",
            "retina_competitors": "Shared RKHS, exact polynomial, spectral tensor, temporal and controllable "
                                  "projection, random NumPy banks, and fixed matched filters at "
                                  "seven geometrically spaced widths with position/response pooling.",
        },
        "compute": {
            "cpu_seconds": process_time() - n01.START_CPU, "wall_seconds": perf_counter() - n01.START_WALL,
            "failed_start_cpu_seconds_upper_bound": FAILED_START_CPU_UPPER_BOUND,
            "failed_start": "AttributeError: diagnostic used probe_batch instead of probe_data; no scores published.",
            "budget_cpu_seconds": BUDGET, "threadpools": pools,
            "thread_env": {v: n01.os.environ[v] for v in n01.THREAD_ENV},
            "torch_loaded": "torch" in n01.sys.modules,
        },
        "runs": rows, "summary": summary,
    }
    with OUTPUT.open("x", encoding="utf-8") as handle:
        json.dump(n01.json_compatible(payload), handle, allow_nan=False, indent=2)
        handle.write("\n")
    for r, result in summary.items():
        print(r, {f: g["decisions"] for f, g in result["groups"].items()}, flush=True)


if __name__ == "__main__":
    main()
