"""Run the E-031 non-reporting probe once, without changing frozen learners."""

from time import perf_counter, process_time

START_CPU, START_WALL = process_time(), perf_counter()

import json
import os
from dataclasses import replace
from functools import partial
from pathlib import Path

THREAD_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
if __name__ == "__main__":
    os.environ.update(dict.fromkeys(THREAD_ENV, "1"))

import numpy as np

from mixdog_phase1_single_tool.core.co_jepa_acor import COJEPALearner
from mixdog_phase1_single_tool.eval.scalar_worlds import WorldSpec, sample_episodes
from mixdog_phase1_single_tool_002.eval.p1st002_worlds import TRANSLATIONS
from mixdog_phase1_single_tool_003.core.lc2 import LC2
from mixdog_phase1_single_tool_003.eval.k1_dynamics_transfer import (
    ABLATED, CORRECT, HORIZON, RANDOM, WRONG, ParentLC2, echo_counterfactuals, fit_dpr, kill_test, score,
)
from mixdog_phase1_single_tool_003.eval.lc2_worlds import FIXED_POINT, SCALINGS

CPU_LIMIT_SECONDS = 0.08 * 3600
OUTPUT = Path(__file__).resolve().parents[1] / "results" / "k1_dynamics_transfer_nonreporting.json"
SIZES = (15, 30, 60)
PARENT_EPISODES = 180
EVAL_EPISODES = 160
EVAL_HORIZON = 8
LEARNER_SEED = 2303196
GROUPS = (
    ("kill", "random_affine", 0.01, range(2303152, 2303158)),
    ("high_noise", "random_affine", 0.08, range(2303158, 2303161)),
    ("common_fixed_point", "common_fixed_point", 0.01, (2303161,)),
    ("commensurate_translation", "commensurate_translation", 0.01, (2303162,)),
)


def cpu_elapsed():
    cpu = process_time() - START_CPU
    if cpu >= CPU_LIMIT_SECONDS:
        raise RuntimeError(f"E-031 CPU limit reached: {cpu} seconds")
    return cpu


def draw_affine(rng, offset_limit):
    return np.column_stack((np.exp(rng.uniform(-np.log(1.25), np.log(1.25), 6)),
                            rng.uniform(-offset_limit, offset_limit, 6)))


def rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(10, 10)))
    return q * np.sign(np.diag(r))


def build_parent(root, world, sigma):
    rng = np.random.default_rng(root)
    if world == "random_affine":
        generators = draw_affine(rng, 0.35)
        if np.linalg.matrix_rank(np.column_stack((generators[:, 0] - 1, generators[:, 1]))) != 2:
            raise ValueError(f"Root {root} has a common fixed point")
    elif world == "common_fixed_point":
        g = np.asarray(SCALINGS)
        generators = np.column_stack((g, (1 - g) * FIXED_POINT))
    else:
        generators = np.column_stack((np.ones(6), TRANSLATIONS))
    perm = rng.permutation(6)
    parent = WorldSpec("SOW-1", root, sigma, rot_matrix=rotation(rng), action_perm=perm,
                       generators=[tuple(pair) for pair in generators[perm]])
    child = replace(parent, world_type="SOW-2", rot_matrix=rotation(rng))
    random_f = draw_affine(rng, 0.70)

    base = 2303163 + 3 * (root - 2303152)
    seeds = {"world_and_random_f": root, "parent_train": base, "child_train": base + 1, "eval_id": base + 2}
    parent_train = sample_episodes(parent, PARENT_EPISODES, HORIZON, np.random.default_rng(seeds["parent_train"]))
    model = ParentLC2()
    model.seed = LEARNER_SEED
    started = process_time()
    diag = model.fit(parent_train.batch)
    operators = model.selected_affine_f(parent_train.batch)
    record = {
        "status": diag.status, "reason": diag.reason, "selected_affine_candidate": diag.selected_candidate,
        "fit_cpu_seconds": process_time() - started, "F": None if operators is None else operators.tolist(),
    }
    cpu_elapsed()
    return child, random_f, seeds, record


def unavailable(status, reason):
    return {"status": status, "reason": reason, "k5_nmse": None, "echo_spread": None,
            "resid_corr_nu2": None, "slope_on_u": None, "residual_target_ratio": None}


def score_dpr(fitted, train, eval_id, echo_obs, *, ablated=False):
    if fitted is None:
        return unavailable("UNAVAILABLE", "no_selected_affine_parent_f")
    rollout = partial(fitted.rollout_latent, ablate_initial=ablated)
    return {
        "status": "FITTED", "residual_target_ratio": fitted.residual_target_ratio,
        **score(fitted.encode, rollout, train, eval_id, echo_obs),
    }


def scratch(arm, train, eval_id, echo_obs):
    model = LC2() if arm == "scratch_lc2" else COJEPALearner(enable_stage2=False, seed=LEARNER_SEED)
    model.seed = LEARNER_SEED
    started = process_time()
    diag = model.fit(train.batch)
    fit_cpu = process_time() - started
    available = model.prediction_ is not None if arm == "scratch_lc2" else bool(model.operators_)
    metrics = unavailable(diag.status, diag.reason)
    if available:
        metrics.update(score(model.encode, model.rollout_latent, train, eval_id, echo_obs))
    cpu_elapsed()
    return {**metrics, "fit_cpu_seconds": fit_cpu}


def evaluate_child(root, parent, wrong_root, wrong_parent):
    started = process_time()
    spec, random_f, seeds, parent_record = parent
    train = sample_episodes(spec, max(SIZES), HORIZON, np.random.default_rng(seeds["child_train"]))
    eval_rng = np.random.default_rng(seeds["eval_id"])
    eval_id = sample_episodes(spec, EVAL_EPISODES, EVAL_HORIZON, eval_rng)
    echo_obs = echo_counterfactuals(spec, eval_id, eval_rng)
    sources = {CORRECT: parent_record["F"], WRONG: wrong_parent[3]["F"], RANDOM: random_f}
    children = {}
    for n in SIZES:
        dataset = replace(train, batch=train.batch.slice_episodes(np.arange(n)), raw_s=train.raw_s[:n],
                          canonical_u=train.canonical_u[:n], nuisance=train.nuisance[:n], echo=train.echo[:n])
        fits = {arm: None if f is None else fit_dpr(dataset.batch, *np.asarray(f).T) for arm, f in sources.items()}
        arms = {arm: score_dpr(fit, dataset, eval_id, echo_obs) for arm, fit in fits.items()}
        arms[ABLATED] = score_dpr(fits[CORRECT], dataset, eval_id, echo_obs, ablated=True)
        if n >= 25:
            arms["scratch_lc2"] = scratch("scratch_lc2", dataset, eval_id, echo_obs)
        arms["scratch_b2"] = scratch("scratch_b2", dataset, eval_id, echo_obs)
        children[str(n)] = arms
    return {
        "root": root, "seeds": seeds, "generators_in_action_order": spec.generators,
        "action_perm": spec.action_perm.tolist(), "other_world_f_root": wrong_root,
        "random_f": random_f.tolist(), "parent": parent_record, "children": children,
        "child_cpu_seconds": process_time() - started,
    }


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    parents = {root: build_parent(root, world, sigma) for _, world, sigma, roots in GROUPS for root in roots}
    groups = {}
    for label, world, sigma, root_ids in GROUPS:
        roots = tuple(root_ids)
        wrong_roots = roots[1:] + roots[:1] if len(roots) > 1 else (GROUPS[0][3][0],)
        groups[label] = {
            "world": world, "sigma": sigma, "descriptive_only": label != "kill",
            "roots": [evaluate_child(root, parents[root], wrong, parents[wrong])
                      for root, wrong in zip(roots, wrong_roots, strict=True)],
        }

    decision = kill_test(groups["kill"]["roots"])
    result = {
        "registration": "E-031", "reporting_status": "NON_REPORTING", "scoring": "EVALUATOR_ONLY",
        "design": {
            "parent_sensor": "SOW-1", "child_sensor": "SOW-2", "parent_episodes": PARENT_EPISODES,
            "child_episodes": SIZES, "train_horizon": HORIZON, "eval_id_episodes": EVAL_EPISODES,
            "eval_id_horizon": EVAL_HORIZON, "learner_seed": LEARNER_SEED,
            "thread_env": dict.fromkeys(THREAD_ENV, "1"), "backward_passes": 0, "optimizer_steps": 0,
            "dpr": "OLS on raw x and lag-1 action indicators; per-episode gain projected out on t>=1; "
                   "deploy mean lag coefficient; ablate to zero in the centered parent coordinate",
            "gauge": "Affine fit to canonical u on all child training observations, separately by encoder",
            "residual_target_ratio": "Squared energy after projecting out both gains and lag indicators "
                                     "divided by squared target energy after projecting out gains only",
            "echo_spread": "RMS across-action standard deviation of the latent at fixed eval_id initial "
                           "state and nuisance, without observation noise",
            "resid_corr_nu2": "Pearson correlation of eval_id latent residual after regressing on u with "
                             "the static nuisance nu2",
            "slope_on_u": "OLS slope of raw encoded latent on canonical u over eval_id",
        },
        "groups": groups, "kill_rule": decision, "cpu_limit_seconds": CPU_LIMIT_SECONDS,
        "wall_seconds": perf_counter() - START_WALL,
    }
    result["cpu_seconds"] = cpu_elapsed()
    result["cpu_hours"] = result["cpu_seconds"] / 3600
    payload = json.dumps(result, indent=2, allow_nan=False)
    with OUTPUT.open("x", encoding="utf-8") as out:
        out.write(payload + "\n")
    print(json.dumps({k: decision[k] for k in ("passed", "total", "required", "outcome")}))
    print(f'{result["cpu_seconds"]:.3f} CPU seconds')


if __name__ == "__main__":
    main()
