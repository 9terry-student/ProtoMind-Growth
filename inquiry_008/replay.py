"""Experiment A (Section 6): Identical-Experience Replay across Representation Learners.

Feeds the EXACT SAME sealed observation stream (strictly on live contexts; zero sealed holdout
observations) to FIX-A, FIX-BIG-A, TREE-A, GROW, and RAND-GROW, and executes GROW-ABLATE
causal interventions on the shared sealed holdout panel.
"""
import json
import math
from pathlib import Path
import time

import numpy as np

from inquiry_007.learner import StructuralSubsetLearner
from world_discovery_b.worlds import stream
from .representation import AdaptiveTreeBaseline, CounterexampleGrowthLearner, eval_tree_dict
from .world import RepresentationWorld, int_to_bits

EPS = 1e-6


def generate_sealed_experience_stream(world, stream_kind, prefix="di8"):
    """Generate one deterministic sealed observation stream of exact max_actions budget
    strictly on live contexts (zero sealed holdout leakage).
    """
    rng = stream(world.ident, f"{prefix}-replay-{stream_kind}")
    live = world.live_contexts
    k = world.n_sensors
    obs = []
    used = 0
    step = 0
    # Warmup: identical low-weight contexts
    for step in range(world.warmup_probes):
        idx = step % (k + 1)
        c = (1 << (k - 1 - idx)) if idx < k else 0
        if c in world.sealed_set:
            c = live[step % len(live)]
        a = step % world.n_actions
        cost = 2 + bin(c).count("1")
        if used + cost > world.max_actions:
            break
        y = world.outcome(int_to_bits(c, k), a, rng, used_actions=used)
        obs.append((c, a, y, used, cost))
        used += cost

    # Active phase: balanced_random vs stratified_coverage over live contexts
    visits = np.zeros((world.n_contexts, world.n_actions), dtype=np.int32)
    for c, a, _, _, _ in obs:
        visits[c, a] += 1

    while used + 2 <= world.max_actions:
        if stream_kind == "balanced_random":
            aff = [c for c in live if 2 + bin(c).count("1") <= world.max_actions - used]
            if not aff:
                break
            c = aff[rng.randrange(len(aff))]
            a = rng.randrange(world.n_actions)
        elif stream_kind == "coverage_shared":
            aff = [c for c in live if 2 + bin(c).count("1") <= world.max_actions - used]
            if not aff:
                break
            # Least-visited (c, a) among affordable live contexts (ties broken by rng)
            best_v = min(int(visits[c, a]) for c in aff for a in range(world.n_actions))
            cands = [(c, a) for c in aff for a in range(world.n_actions) if int(visits[c, a]) == best_v]
            c, a = cands[rng.randrange(len(cands))]
        else:
            raise ValueError(stream_kind)
        cost = 2 + bin(c).count("1")
        y = world.outcome(int_to_bits(c, k), a, rng, used_actions=used)
        obs.append((c, a, y, used, cost))
        visits[c, a] += 1
        used += cost
    return obs, used


def score_sealed_panel(forecasts, sealed_panel, sealed_contexts, discoverable_actions):
    sb = sll = sexb = 0.0
    n = 0
    disc_b = disc_exb = 0.0
    disc_n = 0
    disc_set = set(discoverable_actions)
    for c in sealed_contexts:
        for a in range(len(sealed_panel[c])):
            cell = sealed_panel[c][a]
            p = min(max(float(forecasts[c][a]), EPS), 1.0 - EPS)
            y_bar = cell["ones"] / float(cell["draws"])
            b = y_bar * (1.0 - p) ** 2 + (1.0 - y_bar) * (p ** 2)
            ll = -(y_bar * math.log(p) + (1.0 - y_bar) * math.log(1.0 - p))
            exb = (p - cell["truth"]) ** 2
            sb += b; sll += ll; sexb += exb; n += 1
            if a in disc_set:
                disc_b += b; disc_exb += exb; disc_n += 1
    return {
        "sealed_brier": sb / n,
        "sealed_log_loss": sll / n,
        "sealed_excess_brier": sexb / n,
        "sealed_disc_brier": (disc_b / disc_n) if disc_n > 0 else None,
        "sealed_disc_excess_brier": (disc_exb / disc_n) if disc_n > 0 else None,
    }


def run_replay_experiment(worlds, contract, prefix="di8"):
    t0 = time.perf_counter()
    results = {}
    stream_kinds = ("balanced_random", "coverage_shared")
    k = int(contract["world_spec"]["n_sensors"])
    ctx_bits = np.array([int_to_bits(c, k) for c in range(1 << k)], dtype=np.int32)

    for w in worlds:
        sealed_panel = w.sealed_holdout_panel(draws=int(contract["holdout_draws"]), prefix=prefix)
        disc_actions = w.discoverable_actions()
        results[w.ident] = {"family": w.family, "streams": {}}

        for sk in stream_kinds:
            obs, used_act = generate_sealed_experience_stream(w, sk, prefix=prefix)
            stream_res = {"used_actions": used_act, "n_obs": len(obs), "learners": {}}

            learners = {
                "FIX-A": StructuralSubsetLearner(k, w.n_actions, contract["fix_small_learner"]),
                "FIX-BIG-A": StructuralSubsetLearner(k, w.n_actions, contract["fix_big_learner"]),
                "TREE-A": AdaptiveTreeBaseline(k, w.n_actions, contract["tree_baseline"]),
                "GROW": CounterexampleGrowthLearner(k, w.n_actions, contract["growth"], random_proposals=False),
                "RAND-GROW": CounterexampleGrowthLearner(k, w.n_actions, contract["growth"], random_proposals=True),
            }

            for lname, lrn in learners.items():
                lt0 = time.process_time()
                for step_i, (c, a, y, _, _) in enumerate(obs):
                    if isinstance(lrn, CounterexampleGrowthLearner):
                        lrn.observe(c, a, y, step=step_i)
                    else:
                        lrn.observe(c, a, y)
                cpu_s = time.process_time() - lt0
                grid = lrn.predict_grid()
                sc = score_sealed_panel(grid, sealed_panel, w.sealed_contexts, disc_actions)
                entry = {
                    **sc,
                    "cpu_seconds": cpu_s,
                    "storage": lrn.storage(),
                }
                if lname == "GROW":
                    exp = lrn.export_state()
                    ctables = {int(cid): np.array(m["table"], dtype=np.int32) for cid, m in exp["concepts"].items()}
                    # Causal ablations on identical replay GROW model
                    g_all = np.stack([
                        eval_tree_dict(exp["trees"][a], ctx_bits, ctables, ablate_all=True)
                        for a in range(w.n_actions)
                    ], axis=1).tolist()
                    g_reuse = np.stack([
                        eval_tree_dict(exp["trees"][a], ctx_bits, ctables, ablate_reuse=True)
                        for a in range(w.n_actions)
                    ], axis=1).tolist()
                    sc_all = score_sealed_panel(g_all, sealed_panel, w.sealed_contexts, disc_actions)
                    sc_reuse = score_sealed_panel(g_reuse, sealed_panel, w.sealed_contexts, disc_actions)
                    entry["ablate_all_grown"] = {
                        "sealed_brier": sc_all["sealed_brier"],
                        "degradation_brier": sc_all["sealed_brier"] - sc["sealed_brier"],
                    }
                    entry["ablate_reuse_only"] = {
                        "sealed_brier": sc_reuse["sealed_brier"],
                        "degradation_brier": sc_reuse["sealed_brier"] - sc["sealed_brier"],
                    }
                stream_res["learners"][lname] = entry

            results[w.ident]["streams"][sk] = stream_res

    # Aggregate across families and overall
    agg = {}
    for sk in stream_kinds:
        agg[sk] = {"overall": {}, "by_family": {}, "non_low_order_structured": {}}
        non_low = set(contract["efficiency"]["non_low_order_structured_families"])
        for lname in contract["replay_learners"]:
            all_rows = [results[w.ident]["streams"][sk]["learners"][lname] for w in worlds]
            nl_rows = [results[w.ident]["streams"][sk]["learners"][lname] for w in worlds if w.family in non_low]
            if all_rows:
                agg[sk]["overall"][lname] = _avg_replay(all_rows)
            if nl_rows:
                agg[sk]["non_low_order_structured"][lname] = _avg_replay(nl_rows)
        for fam in contract["families"]:
            f_ws = [w for w in worlds if w.family == fam]
            if not f_ws:
                continue
            agg[sk]["by_family"][fam] = {}
            for lname in contract["replay_learners"]:
                f_rows = [results[w.ident]["streams"][sk]["learners"][lname] for w in f_ws]
                agg[sk]["by_family"][fam][lname] = _avg_replay(f_rows)

    return {
        "experiment": "Experiment A: Identical-Experience Replay (Section 6)",
        "wall_seconds": time.perf_counter() - t0,
        "aggregate": agg,
        "worlds": results,
    }


def _avg_replay(rows):
    n = len(rows)
    out = {
        "n_worlds": n,
        "sealed_brier": sum(r["sealed_brier"] for r in rows) / n,
        "sealed_log_loss": sum(r["sealed_log_loss"] for r in rows) / n,
        "sealed_excess_brier": sum(r["sealed_excess_brier"] for r in rows) / n,
        "total_cpu_seconds": sum(r["cpu_seconds"] for r in rows),
        "total_candidate_evaluations": sum(r["storage"].get("candidate_evaluations", 0) for r in rows),
        "mean_internal_splits": sum(r["storage"].get("total_internal_splits", 0) for r in rows) / n,
        "total_retained": sum(r["storage"].get("retained_total", 0) for r in rows),
        "total_reused_retained": sum(r["storage"].get("reused_splits_retained", 0) for r in rows),
        "total_pruned": sum(r["storage"].get("pruned_total", 0) for r in rows),
    }
    if "ablate_all_grown" in rows[0]:
        out["mean_ablate_all_degradation"] = sum(r["ablate_all_grown"]["degradation_brier"] for r in rows) / n
        out["mean_ablate_reuse_degradation"] = sum(r["ablate_reuse_only"]["degradation_brier"] for r in rows) / n
    return out
