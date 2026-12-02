"""Separate the measurement and geometry changes in the postdecision refit."""

from mixdog_phase1_single_tool_003.experiments.run_lc2 import REPO, RESULTS, _publish, registered_roots

import hashlib
import json
from pathlib import Path
from time import process_time

import numpy as np

from mixdog_phase1_single_tool.core.co_jepa_acor import COJEPALearner
from mixdog_phase1_single_tool_002.eval.ngv_eval import ROLL_OUTS
from mixdog_phase1_single_tool_003.core.lc2 import LEARNER_SEED, LC2, LC2Diagnostics, _initial_chart
from mixdog_phase1_single_tool_003.eval.lc2_eval import _score, mean_ci
from mixdog_phase1_single_tool_003.eval.lc2_worlds import build_world_bundle

TARGETS = {"SOW1_s008": "k8_nmse", "SOW3_s001": "k5_nmse", "SOW5_k1_s001": "k5_nmse", "SOW8i_s001": "ood_k5_nmse"}
INPUT = RESULTS / "lc2_devtune_v2_fix_2300212-2300219.json"


def _cells(root, key, record):
    world = build_world_bundle(root, key)
    batch = world.train.batch
    perm = np.random.default_rng(LEARNER_SEED).permutation(batch.n_episodes)
    train = perm[:round(0.6*len(perm))]
    union = perm[:round(0.8*len(perm))]
    original = record["diagnostics"]
    if original["prediction_kind"] != "affine":
        raise ValueError("The attribution probe is for the four observed affine choices")
    candidate = original["selected_candidate"]
    penalty = None if candidate == "C0" else float(candidate.removeprefix("pen"))
    result = {}
    for m_tag, measurement_rows in (("train", train), ("union", union)):
        model = LC2()
        model.n_actions_ = batch.n_actions
        model.splits_ = (train,)
        model.refit_ = None
        model.diagnostics_ = LC2Diagnostics(status=record["status"])
        model.measurer_ = COJEPALearner(enable_stage2=False, seed=LEARNER_SEED)
        gate = model.measurer_.fit(batch.slice_episodes(measurement_rows))
        for g_tag, geometry_rows in (("train", train), ("union", union)):
            name = f"measurement_{m_tag}_geometry_{g_tag}"
            if gate.status != "APPROVED":
                result[name] = None
                continue
            geom = batch.slice_episodes(geometry_rows)
            m = model._measure_batch(geom)
            chart = _initial_chart(m, model.cfg, clipped=True)
            kind = "selection" if m_tag == g_tag == "train" else "refit"
            f = model._fit(chart, m, geom.actions, kind=kind)
            if penalty is not None:
                f = model._fit(chart, m, geom.actions, kind=kind, initial=f, penalty=penalty)
            if not f.converged:
                result[name] = None
                continue
            model.prediction_ = f
            z = f.chart.h(m)
            model.mu_, model.scale_ = float(z.mean()), float(z.std())
            scored = _score(model, model.diagnostics_, world, key)
            result[name] = {f"{label}_nmse": scored[f"{label}_nmse"] for label, _, _ in ROLL_OUTS}
    for tag, prefix in (("train", ""), ("union", "refit_")):
        fitted = result[f"measurement_{tag}_geometry_{tag}"]
        if fitted is None or any(not np.isclose(val, record["metrics"][prefix+k], rtol=1e-8)
                                 for k, val in fitted.items()):
            raise ArithmeticError(f"Does not reproduce the observed paired endpoint: {root}/{key}/{tag}")
    return result


def main():
    prior = json.loads(INPUT.read_text(encoding="utf-8"))
    roots = prior["run"]["roots"]
    registered_roots("devtune", roots)
    out = RESULTS / "lc2_devtune_v2_fix_refit_attribution_2300212-2300219.json"
    if out.exists():
        raise FileExistsError(out)
    start = process_time()
    evidence = {}
    for key, metric in TARGETS.items():
        rows = [{"root": r["root"], "cells": _cells(r["root"], key, r["worlds"][key]["arms"]["LC2"])}
                for r in prior["roots"]]
        marginals = {}
        for changed, held in (("measurement", "geometry"), ("geometry", "measurement")):
            for condition in ("train", "union"):
                left = f"measurement_union_geometry_{condition}" if changed == "measurement" else f"measurement_{condition}_geometry_union"
                right = f"measurement_train_geometry_{condition}" if changed == "measurement" else f"measurement_{condition}_geometry_train"
                d = [(r["cells"][left], r["cells"][right]) for r in rows]
                marginals[f"{changed}_effect_given_{held}_{condition}"] = mean_ci(
                    [float(np.log(a[metric]/b[metric])) if a and b else None for a, b in d])
        evidence[key] = {"metric": metric, "effect_log_ratios": marginals, "roots": rows}
    _publish(out, {"roots": roots, "source_run": INPUT.relative_to(REPO).as_posix(),
                   "source_run_sha256": hashlib.sha256(INPUT.read_bytes()).hexdigest(),
                   "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   "worlds": evidence, "cpu_seconds": process_time()-start})
    print({k: v["effect_log_ratios"] for k, v in evidence.items()}, flush=True)


if __name__ == "__main__":
    main()
