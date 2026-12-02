"""EVALUATOR_ONLY measurement-weight and chart-resolution coverage interventions."""

from mixdog_phase1_single_tool_003.experiments.run_lc2 import REPO, RESULTS, _publish, run_metadata

from copy import copy
from dataclasses import replace
import hashlib
import json
from time import process_time

import numpy as np

from mixdog_phase1_single_tool.core.co_jepa_acor import COJEPALearner, _extract_kstep, _extract_transitions
from mixdog_phase1_single_tool.eval.scalar_worlds import sample_episodes
from mixdog_phase1_single_tool_003.core.lc2 import LC2, LC2Config, LC2Diagnostics, LEARNER_SEED
from mixdog_phase1_single_tool_003.eval.lc2_eval import rate_ci
from mixdog_phase1_single_tool_003.eval.lc2_worlds import build_world_bundle

INPUT = RESULTS / "lc2_devtune_v2_fix_2300212-2300219.json"
OUTPUT = RESULTS / "lc2_devtune_v2_coverage_diagnosis_2300212-2300219.json"
WORLDS = ("SOW1_s001", "SOW2_s001", "SOW3_s001")
ORACLE_EPISODES = 3200


def oracle_weights(normal, train, world):
    seed = np.random.SeedSequence([world.seeds["spec"], 37])
    independent = sample_episodes(world.spec, ORACLE_EPISODES, train.horizon, np.random.default_rng(seed)).batch
    tr = independent.slice_episodes(np.arange(2400))
    sel = independent.slice_episodes(np.arange(2400, ORACLE_EPISODES))
    transform = normal.feature_map_.transform
    x, a, y = _extract_transitions(tr)
    xs, ac, ys = _extract_transitions(sel)
    p, ac2, q = _extract_kstep(sel, 2)
    weights, _ = normal._fit_acor_stage(
        transform(x), a, transform(y), transform(xs), ac, transform(ys), transform(p), ac2, transform(q),
        (normal.diagnostics_.selected_reg,), "s1",
    )
    if weights is None:
        raise RuntimeError("Independent B2 weights are unavailable")
    oracle = copy(normal)
    oracle.w_ = weights[1]
    obs = train.obs[normal.train_ep_indices_].reshape(-1, train.obs_dim)
    encoded = transform(obs) @ oracle.w_
    oracle.z_mean_, oracle.z_std_ = float(encoded.mean()), float(encoded.std())
    return oracle


def _diagnostic(splits, measurer, cfg):
    model = LC2(cfg)
    model.n_actions_ = splits[0].n_actions
    model.measurer_ = measurer
    model.diagnostics_ = LC2Diagnostics(measurement_status=measurer.diagnostics_.status)
    if measurer.diagnostics_.status == "APPROVED":
        model._fit_geometry(splits, model.diagnostics_)
    return model.diagnostics_


def _claims(status, profile, intervals, truth):
    if intervals is None:
        return {"status": status, "joint_coverage": None, "actions": []}
    rows = []
    for g, x, ci in zip(truth, profile["anchor_slopes"], intervals, strict=True):
        lo, hi = ci["lo"], ci["hi"]
        width = None if hi is None else (hi-lo)/2
        err = abs(x-g)
        rows.append({"canonical_slope": g, "anchor_slope": x, "covered": lo <= g and (hi is None or g <= hi),
                     "abs_error": err, "half_width": width,
                     "abs_error_over_half_width": err/width if width else None,
                     "zero_width_nonzero_error": width == 0 and err > 0,
                     "censored": ci["lower_censored"] or ci["upper_censored"]})
    return {"status": status, "joint_coverage": all(r["covered"] for r in rows), "actions": rows}


def _summary(rows):
    actions = [a for r in rows for a in r["actions"]]
    ratios = [a["abs_error_over_half_width"] for a in actions if a["abs_error_over_half_width"] is not None]
    zero_inf = sum(a["zero_width_nonzero_error"] for a in actions)
    return {"joint_coverage": rate_ci([r["joint_coverage"] for r in rows]),
            "ratio_median": float(np.median(ratios)) if ratios else None,
            "ratio_max": max(ratios) if ratios and not zero_inf else None,
            "ratio_infinite_count": zero_inf, "ratio_defined_finite_count": len(ratios),
            "censored_action_count": sum(a["censored"] for a in actions),
            "median_abs_error": float(np.median([a["abs_error"] for a in actions])) if actions else None,
            "median_finite_half_width": float(np.median([a["half_width"] for a in actions if a["half_width"] is not None]))
            if any(a["half_width"] is not None for a in actions) else None}


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    prior = json.loads(INPUT.read_text(encoding="utf-8"))
    meta = run_metadata("devtune", prior["run"]["roots"], probe="f19_coverage_diagnosis.py")
    start = process_time()
    output = {}
    for key in WORLDS:
        three = {k: [] for k in ("current", "independent_oracle_weights", "knots12")}
        for row in prior["roots"]:
            root = row["root"]
            world = build_world_bundle(root, key)
            batch = world.train.batch
            indices = np.random.default_rng(LEARNER_SEED).permutation(batch.n_episodes)
            splits = tuple(batch.slice_episodes(k) for k in np.split(indices, [108, 144]))
            truth = [g for g, _ in world.spec.generators]
            current = row["worlds"][key]["arms"]["LC2"]["diagnostics"]
            three["current"].append({"root": root, **_claims(current["status"], current["profile"], current["slope_claims"], truth)})
            m = COJEPALearner(enable_stage2=False, seed=LEARNER_SEED)
            md = m.fit(splits[0])
            if md.status != current["measurement_status"]:
                raise ArithmeticError("Historical measurement gate does not reproduce")
            oracle = oracle_weights(m, splits[0], world)
            for arm, measurer, cfg in (("independent_oracle_weights", oracle, LC2Config()),
                                       ("knots12", m, replace(LC2Config(), n_rho_interior=12))):
                t = process_time()
                d = _diagnostic(splits, measurer, cfg)
                three[arm].append({"root": root, **_claims(d.status, d.profile, d.slope_claims, truth),
                                   "fit_cpu_seconds": process_time()-t})
            print(f"{key}/{root}: {process_time()-start:.2f} cumulative CPU s", flush=True)
        output[key] = {a: {"summary": _summary(rows), "roots": rows} for a, rows in three.items()}
    _publish(OUTPUT, {"run": meta, "worlds": output, "baseline_artifact": INPUT.relative_to(REPO).as_posix(),
                     "baseline_sha256": hashlib.sha256(INPUT.read_bytes()).hexdigest(),
                     "oracle": {"label": "EVALUATOR_ONLY", "independent_training_episodes": 2400,
                                "independent_selection_episodes": 800, "changed": "B2 weight estimate only",
                                "held_fixed": "RKHS feature map, regularization, standardization sample, LC2 episodes and chart config"},
                     "cpu_seconds": process_time()-start})


if __name__ == "__main__":
    main()
