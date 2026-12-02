"""EVALUATOR_ONLY LC2 v2 comparisons and paired non-reporting statistics."""

from dataclasses import asdict
from time import perf_counter, process_time

import numpy as np
from scipy.optimize import isotonic_regression

from mixdog_phase1_single_tool.core.co_jepa_acor import COJEPALearner
from mixdog_phase1_single_tool.eval import metrics
from mixdog_phase1_single_tool.eval.baselines_nongrad import DirectKernelPredictor
from mixdog_phase1_single_tool_002.core.lc_jepa import LCJEPA
from mixdog_phase1_single_tool_002.eval.ngv_eval import (
    ROLL_OUTS, _train_indices, _training_dataset, clopper_pearson_ci, json_compatible,
)
from mixdog_phase1_single_tool_003.core.lc2 import BOOTSTRAP_SEED, LEARNER_SEED, LC2, STRUCTURE_STATES
from mixdog_phase1_single_tool_003.eval.lc2_worlds import ABELIAN, IDENTIFIED_EVAL_WORLDS, WORLD_KEYS, build_world_bundle

FACTORIES = {
    "LC2": LC2,
    "LC2_PEN_PROFILE": lambda: LC2(pen_profile=True),
    "LC_P1ST002": lambda: LCJEPA(seed=LEARNER_SEED),
    "LC2_CLOSED": lambda: LCJEPA(seed=LEARNER_SEED, use_refine=False),
    "B2": lambda: COJEPALearner(enable_stage2=False, seed=LEARNER_SEED),
    "ACOR_V3": lambda: COJEPALearner(seed=LEARNER_SEED),
    "DIRECT_KERNEL": lambda: DirectKernelPredictor(seed=LEARNER_SEED),
}
STATUS_LABELS = (*STRUCTURE_STATES, "APPROVED", "ABSTAIN", "UNAVAILABLE", "FITTED")
N_BOOT = 2000
FIX_ROUND_ARMS = ("LC2", "LC_P1ST002", "B2")


def _nmse(pred, target):
    return float(np.mean((pred-target)**2)/np.var(target))


def rank_decoder(values, target):
    order = np.argsort(values, kind="stable")
    orientation = 1 if np.dot(np.arange(len(order))-(len(order)-1)/2, target[order]) >= 0 else -1
    levels, inverse, counts = np.unique(orientation*values, return_inverse=True, return_counts=True)
    means = np.bincount(inverse, weights=target)/counts
    fitted = isotonic_regression(means, weights=counts).x

    def decode(pred):
        p = orientation*pred
        right = np.searchsorted(levels, p, side="left").clip(0, len(levels)-1)
        left = (np.searchsorted(levels, p, side="right")-1).clip(0, len(levels)-1)
        return (fitted[left]+fitted[right])/2

    return decode


def _claims(diag, bundle, key):
    result = {"claim_emitted": diag.slope_claims is not None}
    translation = diag.translation
    if translation is not None:
        result.update(m_trans_accepted=translation["accepted"], m_trans_excess=translation["mean"])
    if diag.structure_delta is not None:
        result["structure_delta"] = diag.structure_delta["mean"]
        result["structure_delta_ci_width"] = diag.structure_delta["hi"]-diag.structure_delta["lo"]
    profile = diag.profile
    if profile:
        nonconvergence_stops = sum(path["stop"].endswith("NONCONVERGENCE") for path in profile["paths"])
        result.update(anchor_converged=profile["anchor_converged"], free_converged=profile["free_converged"],
                      profile_only=profile["interval_source"] == "PROFILE_ONLY",
                      profile_nonconvergence=bool(nonconvergence_stops), profile_nonconvergence_stops=nonconvergence_stops)
    if profile and profile["anchor_converged"] and profile["paths"]:
        points = [p for path in profile["paths"] for p in path["points"] if p["accepted"] is not None]
        accepted = [p for p in points if p["accepted"]]
        action = profile["reference_action"]
        slopes = [profile["anchor_slopes"][action], *[p["fixed_slope"] for p in accepted]]
        result.update(
            profile_accepted_log_span=float(np.log(max(slopes)/min(slopes))),
            profile_max_abs_excess=max((abs(p["mean"]) for p in points), default=None),
            profile_first_step_abs_excess=max((abs(path["points"][0]["mean"]) for path in profile["paths"]
                                               if path["points"] and path["points"][0]["accepted"] is not None), default=None),
        )
    claims = diag.slope_claims
    if claims:
        truth = [g for g, _ in bundle.spec.generators] if key in IDENTIFIED_EVAL_WORLDS else [1.0]*len(claims)
        censored = [c["lower_censored"] or c["upper_censored"] for c in claims]
        result.update(censored_fraction=float(np.mean(censored)), any_censored=any(censored))
        widths = [c["hi"]-c["lo"] for c in claims if c["hi"] is not None]
        result["reported_interval_width"] = float(np.mean(widths)) if widths else None
        if key in (IDENTIFIED_EVAL_WORLDS | ABELIAN):
            contained = [c["lo"] <= g and (c["hi"] is None or g <= c["hi"]) for c, g in zip(claims, truth, strict=True)]
            field = "canonical_slope_coverage_descriptive" if key in IDENTIFIED_EVAL_WORLDS else "contains_one"
            result[field] = float(np.mean(contained))
            result[f"{field}_joint"] = all(contained)
        if key in IDENTIFIED_EVAL_WORLDS and profile:
            err = np.asarray(profile["anchor_slopes"])-truth
            result["anchor_slope_bias"] = float(err.mean())
            result["anchor_slope_mae"] = float(np.abs(err).mean())
            result["interval_half_width"] = float(np.mean(widths)/2) if widths else None
            for j, base in enumerate(bundle.spec.action_perm):
                result[f"anchor_slope_error_base{base}"] = float(err[j])
                c = claims[j]
                if c["hi"] is not None:
                    result[f"interval_half_width_base{base}"] = (c["hi"]-c["lo"])/2
            missed = [j for j, ok in enumerate(contained) if not ok and claims[j]["hi"] is not None]
            if missed:
                result["missed_slope_mae"] = float(np.abs(err[missed]).mean())
                result["missed_slope_half_width"] = float(np.mean([(claims[j]["hi"]-claims[j]["lo"])/2 for j in missed]))
    return result


def _score(model, diag, bundle, key):
    tr = bundle.train
    if isinstance(model, DirectKernelPredictor):
        ids = _train_indices(tr.batch.n_episodes, model.seed)
        decoder = metrics.fit_oracle_obs_to_u_decoder(_training_dataset(tr, ids))
        return {f"{label}_nmse": metrics.eval_direct_rollout_nmse(model, decoder, getattr(bundle, ds), k)
                for label, ds, k in ROLL_OUTS}
    lc2 = isinstance(model, LC2)
    out = _claims(diag, bundle, key) if lc2 else {}
    if diag.status == "UNAVAILABLE":
        return out
    if lc2:
        idx = model.splits_[0]
    else:
        measurer = model.measurer_ if isinstance(model, LCJEPA) else model
        idx = measurer.train_ep_indices_
    u = tr.canonical_u[idx].ravel()
    prior = float(u.mean())
    available = diag.status in (*STRUCTURE_STATES, "APPROVED")
    obs = tr.batch.obs[idx].reshape(-1, tr.batch.obs_dim)

    def decoder(z):
        if key in ABELIAN:
            return rank_decoder(z, u)
        scale, center = metrics.fit_affine_gauge_z_to_u(z, u)
        return lambda pred: scale*pred+center

    if available:
        decode = decoder(model.encode(obs))
    refit = lc2 and model.refit_ is not None
    if refit:
        decode_refit = decoder(model.encode(obs, refit=True))
    for label, ds_name, k in ROLL_OUTS:
        ds = getattr(bundle, ds_name)
        pred = decode(model.rollout_latent(ds.batch.obs[:, 0], ds.batch.actions[:, :k])) if available else prior
        out[f"{label}_nmse"] = _nmse(pred, ds.canonical_u[:, k])
        if refit:
            pred_refit = decode_refit(model.rollout_latent(ds.batch.obs[:, 0], ds.batch.actions[:, :k], refit=True))
            out[f"refit_{label}_nmse"] = _nmse(pred_refit, ds.canonical_u[:, k])
    return out


def _evaluate_arm(bundle, world_key, arm, *, test_refit=False):
    model = LC2(fit_refit_candidate=True) if test_refit and arm == "LC2" else FACTORIES[arm]()
    cpu, wall = process_time(), perf_counter()
    diag = model.fit(bundle.train.batch)
    tracking = {"cpu_seconds": process_time()-cpu, "wall_seconds": perf_counter()-wall}
    direct = isinstance(model, DirectKernelPredictor)
    return json_compatible({
        "status": "FITTED" if direct else diag.status,
        "fit": tracking,
        "diagnostics": {"selected_reg": model.selected_reg_} if direct else asdict(diag),
        "metrics": _score(model, diag, bundle, world_key),
    })


def _world_record(bundle, records):
    return json_compatible({"world_type": bundle.world_type, "sigma": bundle.spec.obs_noise_std, "kappa": bundle.kappa,
                            "action_perm": bundle.spec.action_perm.tolist(), "seeds": bundle.seeds, "arms": records})


def evaluate_world(root, world_key, arms=tuple(FACTORIES), *, test_refit=False):
    if world_key not in WORLD_KEYS:
        raise ValueError("Only non-confirmation development worlds may be evaluated")
    bundle = build_world_bundle(root, world_key)
    return _world_record(bundle, {arm: _evaluate_arm(bundle, world_key, arm, test_refit=test_refit) for arm in arms})


def evaluate_root(root, arms=tuple(FACTORIES), *, test_refit=False):
    cpu, wall = process_time(), perf_counter()
    result = {key: evaluate_world(root, key, arms, test_refit=test_refit) for key in WORLD_KEYS}
    return {"root": root, "worlds": result, "cpu_seconds": process_time()-cpu, "wall_seconds": perf_counter()-wall}


def mean_ci(values):
    valid = np.array([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    n = len(valid)
    result = dict(n_valid=n, n_total=len(values), mean=None, lo=None, hi=None)
    if n:
        boot = np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(N_BOOT, n))
        lo, hi = np.quantile(valid[boot].mean(axis=1), [0.025, 0.975])
        result.update(mean=float(valid.mean()), lo=float(lo), hi=float(hi))
    return result


def rate_ci(flags):
    valid = [x for x in flags if x is not None]
    return {**clopper_pearson_ci(sum(valid), len(valid)), "n_total": len(flags)}


def summarize_results(roots):
    binary = {"m_trans_accepted", "claim_emitted", "any_censored", "profile_nonconvergence",
              "canonical_slope_coverage_descriptive_joint", "contains_one_joint", "anchor_converged",
              "free_converged", "profile_only"}
    summary = {}
    for key in WORLD_KEYS:
        worlds = [r["worlds"][key] for r in roots]
        arms = {}
        for arm in worlds[0]["arms"]:
            rec = [w["arms"][arm] for w in worlds]
            metrics_list = [r["metrics"] for r in rec]
            keys = sorted({m for r in metrics_list for m in r})
            arms[arm] = {
                "status_rates": {s: rate_ci([r["status"] == s for r in rec]) for s in STATUS_LABELS},
                "fit_cpu_seconds": mean_ci([r["fit"]["cpu_seconds"] for r in rec]),
                "metrics": {m: (rate_ci if m in binary else mean_ci)([r.get(m) for r in metrics_list]) for m in keys},
            }
            components = {k for r in rec for k in r["diagnostics"].get("component_cpu_seconds", {})}
            arms[arm]["component_cpu_seconds"] = {
                k: mean_ci([r["diagnostics"].get("component_cpu_seconds", {}).get(k) for r in rec])
                for k in sorted(components)}
        pairs = {}
        for other in ("LC_P1ST002", "B2"):
            pairs[other] = {}
            for label, _, _ in ROLL_OUTS:
                metric = f"{label}_nmse"
                par = [(w["arms"]["LC2"]["metrics"].get(metric), w["arms"][other]["metrics"].get(metric)) for w in worlds]
                pairs[other][metric] = mean_ci([np.log(a/b) if a and b else None for a, b in par])
        refit_pairs = {}
        for other in ("LC2", "LC_P1ST002", "B2"):
            refit_pairs[other] = {}
            for label, _, _ in ROLL_OUTS:
                metric = f"{label}_nmse"
                par = [(w["arms"]["LC2"]["metrics"].get(f"refit_{metric}"), w["arms"][other]["metrics"].get(metric))
                       for w in worlds]
                refit_pairs[other][metric] = mean_ci([np.log(a/b) if a and b else None for a, b in par])
        summary[key] = {"arms": arms, "lc2_vs_baseline_log_ratios": pairs, "refit_vs_baseline_log_ratios": refit_pairs}
    return summary
