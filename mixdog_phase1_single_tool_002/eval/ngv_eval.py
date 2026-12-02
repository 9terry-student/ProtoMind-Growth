"""EVALUATOR_ONLY scoring, paired statistics and adjudication for P1ST-002 NGV."""

from dataclasses import asdict
import json
import math
import operator
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.stats import beta

from mixdog_phase1_single_tool.core.co_jepa_acor import COJEPALearner
from mixdog_phase1_single_tool.eval import metrics
from mixdog_phase1_single_tool.eval.baselines_nongrad import DirectKernelPredictor
from mixdog_phase1_single_tool.eval.scalar_worlds import WorldDataset
from mixdog_phase1_single_tool_002.core.lc_jepa import LCJEPA, LEARNER_FIXED_SEED_P1ST002
from mixdog_phase1_single_tool_002.eval.p1st002_worlds import WORLD_KEYS, WorldBundle, build_world_bundle

SEED_REGISTRY = Path(__file__).resolve().parents[1] / "records" / "SEED_REGISTRY.json"


def dev_reporting_roots() -> tuple[int, ...]:
    span = json.loads(SEED_REGISTRY.read_text(encoding="utf-8"))["p1st002_ngv_reporting"]["dev_reporting_roots"]
    lo, hi = map(int, span.split("-"))
    return tuple(range(lo, hi + 1))


BOOTSTRAP_SEED = 2200200
N_BOOT = 2000
PLAN_TRIALS = 40
LATENT_ARMS = ("LC_FULL", "LC_NO_COCYCLE", "LC_NO_REFINE", "B2", "ACOR_V3")
ALL_ARMS = (*LATENT_ARMS, "DIRECT_KERNEL")
NEGATIVE_ARMS = ("LC_FULL", "B2", "ACOR_V3")
STATUS_LABELS = ("APPROVED", "ABSTAIN", "UNAVAILABLE")
ROLL_OUTS = (("k5", "eval_id", 5), ("k8", "eval_id", 8), ("ood_k5", "eval_ood", 5))
BASE_METRICS = (
    "slope_mae", "slope_signed_bias", "abs_corr_static", "abs_corr_static_late", "ood_abs_corr_static",
    "nuisance_invariance_rmse", "laws_macro_f1", "transfer_nmse",
)

def _rule(path, field, op, threshold):
    return {"path": tuple(path), "field": field, "op": op, "threshold": threshold}


def _lc(world, metric, field, op, threshold):
    return _rule((world, "arms", "LC_FULL", "metrics", metric), field, op, threshold)


def _pair(world, pair, metric, kind, field, op, threshold):
    return _rule((world, "pairs", pair, metric, kind), field, op, threshold)


def _status(world, label, field, op, threshold):
    return _rule((world, "arms", "LC_FULL", "status_rates", label), field, op, threshold)


_CURVED = ("SOW2_s001", "SOW3_s001")
_POSITIVE = ("SOW1_s001", "SOW1_s008", "SOW2_s001", "SOW3_s001")

# Registered before the DEV run (docs/03_P1ST002_NGV_PREREGISTRATION_KO.md); every rule must hold.
P1ST002_PREREG = {
    "P2-H1_geometry_curved_worlds": tuple(
        rule for w in _CURVED for rule in (
            _lc(w, "slope_mae", "mean", "<=", 0.035),
            _pair(w, "LC_FULL_vs_B2", "slope_mae", "log_ratio", "mean", "<=", math.log(0.4)),
            _pair(w, "LC_FULL_vs_B2", "slope_mae", "log_ratio", "hi", "<=", math.log(0.6)),
        )
    ),
    "P2-H2_coordinate_and_composition_curved_worlds": tuple(
        rule for w in _CURVED for rule in (
            _lc(w, "abs_corr_static", "mean", ">=", 0.975),
            _pair(w, "LC_FULL_vs_B2", "k5_nmse_gated", "log_ratio", "mean", "<=", math.log(0.25)),
            _pair(w, "LC_FULL_vs_B2", "k5_nmse_gated", "log_ratio", "hi", "<=", math.log(0.5)),
        )
    ),
    "P2-H3_no_regression_canonical_world": (
        _lc("SOW1_s001", "abs_corr_static", "mean", ">=", 0.999),
        _lc("SOW1_s001", "slope_mae", "mean", "<=", 0.010),
        _pair("SOW1_s001", "LC_FULL_vs_B2", "k5_nmse_gated", "log_ratio", "hi", "<=", math.log(1.5)),
    ),
    "P2-H4_perception_through_knowledge_SOW3": (
        _lc("SOW3_s001", "abs_corr_filtered_late", "mean", ">=", 0.99),
        _pair("SOW3_s001", "LC_FULL_filtered_vs_B2_static", "abs_corr_late", "difference", "mean", ">=", 0.03),
        _pair("SOW3_s001", "LC_FULL_filtered_vs_B2_static", "abs_corr_late", "difference", "lo", ">=", 0.02),
    ),
    "P2-H5_self_falsification_with_coverage": (
        _status("SOW4_s001", "ABSTAIN", "rate", ">=", 0.90),
        _status("SOW4_s001", "ABSTAIN", "lo", ">=", 0.70),
        *(rule for w in _POSITIVE for rule in (
            _status(w, "APPROVED", "rate", ">=", 0.875),
            _status(w, "APPROVED", "lo", ">=", 0.65),
        )),
    ),
    "P2-H6_noise_robustness_SOW1_sigma008": (
        _pair("SOW1_s008", "LC_FULL_vs_B2", "k5_nmse_gated", "log_ratio", "hi", "<=", math.log(1.25)),
        _pair("SOW1_s008", "LC_FULL_filtered_vs_B2_static", "abs_corr", "difference", "lo", ">", 0.0),
    ),
    "P2-H7_component_necessity_curved_worlds": tuple(
        rule for w in _CURVED for rule in (
            # Necessity must exclude the log 1.25 band that P2-H6 treats as non-inferior.
            _pair(w, "LC_FULL_vs_LC_NO_COCYCLE", "slope_mae", "log_ratio", "hi", "<=", math.log(0.8)),
            _pair(w, "LC_FULL_vs_LC_NO_REFINE", "slope_mae", "log_ratio", "hi", "<=", math.log(0.8)),
        )
    ),
    "P2-H8_knowledge_use_curved_worlds": tuple(
        rule for w in _CURVED for rule in (
            _pair(w, "LC_FULL_vs_B2", "transfer_nmse", "log_ratio", "hi", "<=", math.log(0.5)),
            _pair(w, "LC_FULL_vs_B2", "laws_macro_f1", "difference", "lo", ">=", -0.02),
            _lc(w, "goal_planning_success", "mean", ">=", 0.90),
        )
    ),
    "P2-H9_identifiability_diagnostic_abelian_world": (
        _rule(("SOW6_abelian_s001", "arms", "LC_FULL", "diagnostics", "cocycle_cond_ratio"), "mean", "<=", 0.002),
        *(_rule((w, "arms", "LC_FULL", "diagnostics", "cocycle_cond_ratio"), "mean", ">=", 0.004) for w in _POSITIVE),
    ),
}


def _fit(model, batch):
    wall, cpu = perf_counter(), process_time()
    diag = model.fit(batch)
    return diag, {"wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu}


def _train_indices(n_episodes: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).permutation(n_episodes)[: int(round(0.60 * n_episodes))]


def _training_dataset(ds: WorldDataset, indices: np.ndarray) -> WorldDataset:
    return WorldDataset(
        ds.batch.slice_episodes(indices),
        ds.raw_s[indices],
        ds.canonical_u[indices],
        ds.nuisance[indices],
        ds.echo[indices],
    )


def _encode(model, ds: WorldDataset) -> np.ndarray:
    return model.encode(ds.batch.obs.reshape(-1, ds.batch.obs_dim)).reshape(ds.canonical_u.shape)


def _abs_corr(z: np.ndarray, u: np.ndarray) -> float | None:
    if not np.isfinite(z).all() or not np.isfinite(u).all():
        return None
    return metrics.coordinate_alignment(z.ravel(), u.ravel())["abs_corr"]


def _prior_nmse(ds: WorldDataset, k: int, prior: float) -> float | None:
    u = ds.canonical_u[:, k]
    variance = float(np.var(u))
    return float(np.mean((u - prior) ** 2) / variance) if variance >= 1e-10 else None


def _score_latent(model, status: str, bundle: WorldBundle, is_lc: bool) -> tuple[dict, dict]:
    result = dict.fromkeys(BASE_METRICS)
    if is_lc:
        result.update(abs_corr_filtered=None, abs_corr_filtered_late=None)
    if bundle.world_type != "SOW-6":
        result["goal_planning_success"] = None
    if bundle.c5_tail is not None:
        result.update(c5_tail_abs_corr_static=None, c5_tail_k1_nmse=None)

    measurer = model.measurer_ if is_lc else model
    tr = measurer.train_ep_indices_
    if tr is None:
        tr = _train_indices(bundle.train.batch.n_episodes, measurer.seed)
    u_tr = bundle.train.canonical_u[tr].ravel()
    c1, c0 = None, float(np.mean(u_tr))
    available = status != "UNAVAILABLE"
    evidence = {}
    if available:
        x_tr = bundle.train.batch.obs[tr].reshape(-1, bundle.train.batch.obs_dim)
        z_tr = model.encode(x_tr)
        c1, c0 = metrics.fit_affine_gauge_z_to_u(z_tr, u_tr)
        ds = bundle.eval_id
        z = _encode(model, ds)
        late = slice(6, 9)
        result.update(
            slope_mae=metrics.slope_recovery_mae(model, bundle.spec),
            slope_signed_bias=float(np.mean([op.a - g for op, (g, _) in zip(model.operators_, bundle.spec.generators, strict=True)])),
            abs_corr_static=_abs_corr(z, ds.canonical_u),
            abs_corr_static_late=_abs_corr(z[:, late], ds.canonical_u[:, late]),
            ood_abs_corr_static=_abs_corr(_encode(model, bundle.eval_ood), bundle.eval_ood.canonical_u),
            nuisance_invariance_rmse=metrics.eval_fixed_state_nuisance_invariance(
                model.encode, float(np.std(z_tr)), bundle.spec, np.random.default_rng(bundle.seeds["invariance"])
            ),
            laws_macro_f1=metrics.eval_algebraic_laws(
                model, bundle.spec, tol=0.12, rng=np.random.default_rng(bundle.seeds["laws"])
            )["macro_f1"],
            transfer_nmse=metrics.eval_two_pair_relational_transfer(
                model, c1, c0, bundle.spec, np.random.default_rng(bundle.seeds["transfer"])
            ),
        )
        if is_lc:
            filtered = model.infer_states(ds.batch.obs, ds.batch.actions, filtered=True)
            result.update(
                abs_corr_filtered=_abs_corr(filtered, ds.canonical_u),
                abs_corr_filtered_late=_abs_corr(filtered[:, late], ds.canonical_u[:, late]),
            )
        if bundle.world_type != "SOW-6":
            planning = metrics.eval_goal_planning(
                model, bundle.spec, np.random.default_rng(bundle.seeds["planning"]), n_trials=PLAN_TRIALS
            )
            result["goal_planning_success"] = planning["plan_success_rate"]
            evidence["goal_planning_trials_ci"] = clopper_pearson_ci(
                round(planning["plan_success_rate"] * PLAN_TRIALS), PLAN_TRIALS
            )
        tail = bundle.c5_tail
        if tail is not None:
            result.update(
                c5_tail_abs_corr_static=_abs_corr(_encode(model, tail), tail.canonical_u),
                c5_tail_k1_nmse=metrics.eval_latent_rollout_nmse(model.rollout_latent, c1, c0, tail, 1),
            )

    for key, dataset, k in ROLL_OUTS:
        ds = getattr(bundle, dataset)
        raw = metrics.eval_latent_rollout_nmse(model.rollout_latent, c1, c0, ds, k) if available else None
        result[f"{key}_nmse_raw"] = raw
        result[f"{key}_nmse_gated"] = raw if status == "APPROVED" else _prior_nmse(ds, k, c0)
    evidence["gauge"] = {"c1": c1, "c0": c0, "n_train_episodes": len(tr)}
    return result, evidence


def evaluate_world(root: int, world_key: str) -> dict:
    bundle = build_world_bundle(root, world_key)
    negative = bundle.world_type in ("SOW-4", "SOW-5")
    arms = NEGATIVE_ARMS if negative else ("LC_FULL", "B2") if bundle.world_type == "SOW-6" else ALL_ARMS
    factories = {
        "LC_FULL": LCJEPA,
        "LC_NO_COCYCLE": lambda: LCJEPA(use_cocycle=False),
        "LC_NO_REFINE": lambda: LCJEPA(use_refine=False),
        "B2": lambda: COJEPALearner(enable_stage2=False, seed=LEARNER_FIXED_SEED_P1ST002),
        "ACOR_V3": lambda: COJEPALearner(seed=LEARNER_FIXED_SEED_P1ST002),
        "DIRECT_KERNEL": lambda: DirectKernelPredictor(seed=LEARNER_FIXED_SEED_P1ST002),
    }
    results = {}
    for arm in arms:
        model = factories[arm]()
        diag, timing = _fit(model, bundle.train.batch)
        if arm == "DIRECT_KERNEL":
            train_idx = _train_indices(bundle.train.batch.n_episodes, model.seed)
            oracle = metrics.fit_oracle_obs_to_u_decoder(_training_dataset(bundle.train, train_idx))
            scores = {}
            for k in (5, 8):
                nmse = metrics.eval_direct_rollout_nmse(model, oracle, bundle.eval_id, k)
                scores.update({f"k{k}_nmse_raw": nmse, f"k{k}_nmse_gated": nmse})
            results[arm] = {
                "status": "FITTED", "fit": timing, "metrics": scores,
                "diagnostics": {"selected_reg": model.selected_reg_},
            }
        else:
            scores, evidence = ({}, {}) if negative else _score_latent(model, diag.status, bundle, isinstance(model, LCJEPA))
            results[arm] = {
                "status": diag.status, "fit": timing, "metrics": scores, "diagnostics": asdict(diag), **evidence,
            }
    return json_compatible({
        "world_type": bundle.world_type,
        "sigma": bundle.spec.obs_noise_std,
        "kappa": bundle.kappa,
        "action_perm": bundle.spec.action_perm.tolist(),
        "seeds": bundle.seeds,
        "arms": results,
    })


def evaluate_root(root: int) -> dict:
    wall, cpu = perf_counter(), process_time()
    worlds = {key: evaluate_world(root, key) for key in WORLD_KEYS}
    return {
        "root": root, "worlds": worlds,
        "wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu,
    }


def json_compatible(value):
    if isinstance(value, dict):
        return {key: json_compatible(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_compatible(item) for item in value]
    if isinstance(value, np.generic):
        return json_compatible(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _is_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def bootstrap_mean_ci(values) -> dict:
    total = len(values)
    valid = sum(_is_number(value) for value in values)
    result = {"n_valid": valid, "n_total": total, "mean": None, "lo": None, "hi": None}
    if total and valid == total:
        sample = np.asarray(values, dtype=float)
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        draws = rng.integers(0, total, size=(N_BOOT, total))
        lo, hi = np.quantile(sample[draws].mean(axis=1), [0.025, 0.975])
        result.update(mean=float(sample.mean()), lo=float(lo), hi=float(hi))
    return result


def paired_bootstrap_ci(candidate, baseline, *, log_ratio: bool = False) -> dict:
    def contrast(a, b):
        if not _is_number(a) or not _is_number(b):
            return None
        if not log_ratio:
            return a - b
        return math.log(a) - math.log(b) if a > 0 and b > 0 else None

    return bootstrap_mean_ci([contrast(a, b) for a, b in zip(candidate, baseline, strict=True)])


def clopper_pearson_ci(k: int, n: int, *, n_total: int | None = None) -> dict:
    total = n if n_total is None else n_total
    result = {"k": k, "n_valid": n, "n_total": total, "rate": None, "lo": None, "hi": None}
    if n and n == total:
        result.update(
            rate=k / n,
            lo=float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0,
            hi=float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0,
        )
    return result


def _diagnostic_series(worlds: list[dict], arm: str, runs: list[dict]) -> dict:
    diagnostics = [run["diagnostics"] for run in runs]
    scalar_keys = sorted({
        key for diag in diagnostics for key, value in diag.items()
        if value is None or _is_number(value)
    })
    stats = {key: bootstrap_mean_ci([diag.get(key) for diag in diagnostics]) for key in scalar_keys}
    if arm.startswith("LC_"):
        for base_action in range(6):
            values = []
            for world, diag in zip(worlds, diagnostics, strict=True):
                bounds = diag["cert_action_log_ratio_lo"]
                action = world["action_perm"].index(base_action)
                values.append(bounds[action] if bounds else None)
            stats[f"cert_action_log_ratio_lo_base{base_action}"] = bootstrap_mean_ci(values)
    return stats


def summarize_results(results: dict) -> dict:
    roots = results["roots"]
    if not roots or [row["root"] for row in roots] != results["run"]["roots"]:
        raise ValueError("Results must contain every requested root in order")
    if len({row["root"] for row in roots}) != len(roots):
        raise ValueError("Results contain duplicate roots")
    summary = {}
    for key in WORLD_KEYS:
        worlds = [root["worlds"][key] for root in roots]
        arms = {arm: [world["arms"][arm] for world in worlds] for arm in worlds[0]["arms"]}
        world_stats = {"arms": {}, "pairs": {}}
        metric_keys = {}
        for arm, runs in arms.items():
            labels = ("FITTED",) if arm == "DIRECT_KERNEL" else STATUS_LABELS
            statuses = [run["status"] for run in runs]
            valid = sum(label in labels for label in statuses)
            metric_keys[arm] = {key for run in runs for key in run["metrics"]}
            world_stats["arms"][arm] = {
                "status_rates": {
                    label: clopper_pearson_ci(statuses.count(label), valid, n_total=len(roots)) for label in labels
                },
                "metrics": {
                    metric: bootstrap_mean_ci([run["metrics"].get(metric) for run in runs])
                    for metric in sorted(metric_keys[arm])
                },
                "diagnostics": _diagnostic_series(worlds, arm, runs),
            }
        for baseline, runs in arms.items():
            if baseline == "LC_FULL":
                continue
            pair = {}
            for metric in sorted(metric_keys["LC_FULL"] & metric_keys[baseline]):
                a = [run["metrics"].get(metric) for run in arms["LC_FULL"]]
                b = [run["metrics"].get(metric) for run in runs]
                pair[metric] = {"difference": paired_bootstrap_ci(a, b)}
                if metric.endswith("_nmse") or "_nmse_" in metric or metric.endswith(("_rmse", "_mae")):
                    pair[metric]["log_ratio"] = paired_bootstrap_ci(a, b, log_ratio=True)
            world_stats["pairs"][f"LC_FULL_vs_{baseline}"] = pair
        if "B2" in arms and "abs_corr_filtered" in metric_keys["LC_FULL"]:
            world_stats["pairs"]["LC_FULL_filtered_vs_B2_static"] = {
                f"abs_corr{suffix}": {"difference": paired_bootstrap_ci(
                    [run["metrics"].get(f"abs_corr_filtered{suffix}") for run in arms["LC_FULL"]],
                    [run["metrics"].get(f"abs_corr_static{suffix}") for run in arms["B2"]],
                )}
                for suffix in ("", "_late")
            }
        summary[key] = world_stats
    return summary


def adjudicate(results: dict, thresholds: dict = P1ST002_PREREG) -> dict:
    """Each hypothesis is a conjunction of rules with path, field, op, and threshold.

    A path selects a statistic under the freshly computed summary, a field selects
    its mean/rate/CI endpoint, and op is one of <, <=, >, >=, ==. None is pending.
    """
    summary = summarize_results(results)
    compare = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge, "==": operator.eq}
    reporting = (
        results["run"].get("mode") == "dev" and tuple(results["run"]["roots"]) == dev_reporting_roots()
    )
    verdicts = {}
    for hypothesis, rules in thresholds.items():
        evidence = []
        for rule in rules:
            stat = summary
            for name in rule["path"]:
                stat = stat[name]
            value = stat[rule["field"]]
            threshold = rule["threshold"]
            complete = stat["n_valid"] == stat["n_total"] and stat["n_total"] > 0
            passed = complete and _is_number(value) and _is_number(threshold) and compare[rule["op"]](value, threshold)
            evidence.append({**rule, "statistic": stat, "value": value, "passed": passed})
        verdicts[hypothesis] = {
            "verdict": "SUPPORTED" if evidence and all(item["passed"] for item in evidence) else "NOT_SUPPORTED",
            "reporting_status": "REPORTING_DEV" if reporting else "NON_REPORTING",
            "evidence": evidence,
        }
        if not evidence or any(item["threshold"] is None for item in evidence):
            verdicts[hypothesis]["reason"] = "TODO_PREREG_THRESHOLDS_NOT_FROZEN"
    return verdicts
