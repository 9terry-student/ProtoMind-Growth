"""P18 H014 multi-phase experimental runner with OS-isolated evaluator & SHA-256 locks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from itertools import product
from uuid import uuid4

import numpy as np
import psutil

from .audit import PKG, load, sha
from .core import (
    Warm,
    HypothesisCore,
    canonical,
    digest,
    synthesize_hypotheses,
    fixed_matched_specs,
    random_matched_specs,
    score_queries,
    xrows,
)
from .rivals import (
    fit_generic_feature_search,
    fit_adaptive_neural,
    build_generic_model_ensemble,
    fit_symbolic_regression_matched,
    fit_local_ood_regression,
)


def atomic(path: Path, data):
    tmp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    with tmp.open("wb") as f:
        f.write(canonical(data) + b"\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


class RPC:
    def __init__(self, path: Path):
        self.log = path.open("xb")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "p18_discovery_core_h014.evaluator"],
            cwd=PKG.parent,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        self.seq = 0

    def record(self, event: str, data: dict, durable: bool = False):
        self.log.write(canonical({"event": event, "data": data}) + b"\n")
        self.log.flush()
        if durable:
            os.fsync(self.log.fileno())

    def call(self, op: str, **kw):
        self.seq += 1
        q = {"op": op} | kw
        locked = op in ("score", "query", "act")
        self.record("lock" if locked else "request", {"seq": self.seq, "sha256": digest(q), "request": q}, locked)
        self.proc.stdin.write(json.dumps(q) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(self.proc.stderr.read())
        r = json.loads(line)
        self.record("response", {"seq": self.seq, "response": r})
        if not r["ok"]:
            raise RuntimeError(r)
        return r["data"]

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=10)
        self.log.close()


def tstart():
    return time.process_time(), time.perf_counter()


def usage(t):
    mem = psutil.Process().memory_info()
    return {
        "cpu_s": time.process_time() - t[0],
        "wall_s": time.perf_counter() - t[1],
        "rss_end": mem.rss,
        "lifetime_peak_working_set": getattr(mem, "peak_wset", None),
    }


def checkpoint(folder: Path, data: dict) -> str:
    path = folder / (data["sha256"] + ".json")
    if not path.is_file():
        atomic(path, data)
    return data["sha256"]


def assess_core(ev: RPC, core: HypothesisCore, hold: list, arm: str, *, blocked_names=None, arch_content=None, perturb_scope=None):
    fc = core.forecast(hold, blocked_names=blocked_names, archive_content_override=arch_content, perturb_scope_override=perturb_scope)
    obs_sd = np.sqrt(fc["epi_sd"] ** 2 + fc["noise_sd"] ** 2)
    sc = ev.call(
        "score",
        arm=arm,
        predict=fc["mean"].tolist(),
        mean_sd=fc["epi_sd"].tolist(),
        observation_sd=obs_sd.tolist(),
        abstain=fc["abstain"].tolist(),
    )
    sc["scope_label_counts"] = {lbl: int(fc["scope_labels"].count(lbl)) for lbl in set(fc["scope_labels"])}
    sc["support"] = {nm: float(w) for nm, w in zip(core.modes, fc["support"])}
    return sc


def acquire_loop(
    ev: RPC,
    warm: Warm,
    models_dir: Path,
    p: dict,
    menu: list,
    probe_rows: list,
    ref_pool: list,
    arm: str,
    *,
    dynamic: bool,
    policy: str,
    budget: int,
    allow_repeats: bool = False,
    blocked_names=None,
    seed_offset: int = 0,
):
    """Run sequential inquiry loop from shared warm + d_probe state."""
    t0 = tstart()
    synth_cpu = 0.0
    virt_cpu = 0.0
    if dynamic:
        ts = time.process_time()
        specs, synth_diag = synthesize_hypotheses(warm, probe_rows, max_k=p["matched_candidate_cap_k"], step_created=0)
        synth_cpu += time.process_time() - ts
    else:
        specs = fixed_matched_specs(p["matched_candidate_cap_k"])
        synth_diag = {"fixed": True}

    core = HypothesisCore(warm, specs, use_archive=True, scope_aware_archive=True, seed_offset=seed_offset)
    for r in probe_rows:
        core.update(r)
    initial_sha = checkpoint(models_dir, core.seal())

    competitor = None
    if policy == "ENSEMBLE_DISAGREEMENT":
        competitor = build_generic_model_ensemble(warm, seed_offset=seed_offset + 50)
        for r in probe_rows:
            competitor.update(r)

    repeat_counts = {}
    acquired_rows = []
    trace = []
    stopped_early = False
    stop_reason = None
    first_step_scores = None
    resynth_events = []

    for step in range(budget):
        q_id, lock, all_scores, vcpu = score_queries(
            core,
            menu,
            repeat_counts,
            policy,
            ref_pool=ref_pool,
            query_cost=p["query_cost_equiv_mse"],
            blocked_names=blocked_names,
            allow_repeats=allow_repeats,
            competitor=competitor,
        )
        virt_cpu += vcpu
        if step == 0:
            first_step_scores = all_scores
        if q_id is None:
            stopped_early = True
            stop_reason = lock.get("reason", "stop")
            trace.append({"step": step, "decision": "STOP", "reason": stop_reason, "lock": lock})
            break
        rep = repeat_counts.get(q_id, 0)
        before_sha = core.seal()["sha256"]
        res = ev.call("query", arm=arm, id=q_id, repeat=rep, question=lock)
        obs = res["observation"]
        repeat_counts[q_id] = rep + 1
        acquired_rows.append(obs)
        core.update(obs)
        if competitor is not None:
            competitor.update(obs)
        # Dynamic hypothesis refinement once midway (step 3) if residuals still elevated!
        if dynamic and step == 3:
            ts = time.process_time()
            new_specs, diag2 = synthesize_hypotheses(warm, probe_rows + acquired_rows, max_k=p["matched_candidate_cap_k"], step_created=4)
            synth_cpu += time.process_time() - ts
            core.replace_dynamic_specs(new_specs, probe_rows + acquired_rows)
            resynth_events.append({"step": step + 1, "specs": new_specs, "diag": diag2})
        trace.append({
            "step": step,
            "decision": "QUERY",
            "id": q_id,
            "repeat": rep,
            "lock": lock,
            "observed": obs,
            "before_sha": before_sha,
            "after_sha": core.seal()["sha256"],
            "support_after": core.empirical_support().tolist(),
        })

    final_sha = checkpoint(models_dir, core.seal())
    return {
        "arm": arm,
        "dynamic": dynamic,
        "policy": policy,
        "budget": budget,
        "n_queries": len(acquired_rows),
        "repeat_queries": sum(max(0, c - 1) for c in repeat_counts.values()),
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "initial_sha": initial_sha,
        "final_sha": final_sha,
        "specs_initial": specs,
        "synth_diag_initial": synth_diag,
        "resynth_events": resynth_events,
        "acquired_rows": acquired_rows,
        "evidence_sha256": digest(acquired_rows),
        "first_step_scores": first_step_scores,
        "trace": trace,
        "synth_cpu_s": synth_cpu,
        "virtual_learning_cpu_s": virt_cpu,
        "online_params": core.online_param_count(),
        "candidates": len(core.specs),
        **usage(t0),
    }, core


def online_goals(ev: RPC, p: dict, arm: str, core: HypothesisCore):
    t0 = tstart()
    logs = []
    action_changes = 0
    total_replans = 0
    for g in range(p["goals"]):
        gid = f"{arm}-g{g}"
        s = ev.call("goal_start", id=gid, i=g)
        x = s["x"]
        prev_plan = None
        traj = []
        for j in range(p["horizon"]):
            seqs = np.asarray(list(product(range(3), repeat=min(2, p["horizon"] - j))))
            states = np.repeat(np.asarray(x)[None, :], len(seqs), axis=0)
            costs = np.zeros(len(seqs), dtype=float)
            for col in seqs.T:
                rows = [{"x": st.tolist(), "a": int(ac)} for st, ac in zip(states, col)]
                fc = core.forecast(rows)
                y, states, ale = fc["mean"], fc["x_next"], fc["noise_sd"]
                costs += (y[:, 0] - s["target"]) ** 2 + p["action_surcharge"] * (col != 1) + ale[:, 0] ** 2
            k = int(np.argmin(costs))
            a = int(seqs[k, 0])
            if prev_plan is not None:
                total_replans += 1
                if a != prev_plan:
                    action_changes += 1
            prev_plan = int(seqs[k, 1]) if seqs.shape[1] > 1 else None
            obs = ev.call("act", id=gid, a=a, decision={"x": x, "short_plan": seqs[k].tolist(), "est_cost": float(costs[k])})
            traj.append({"x": x, "a": a, "next": obs["x"], "cost": obs["cost"]})
            x = obs["x"]
        logs.append(ev.call("goal_end", id=gid) | {"trajectory": traj})
    return {
        "goals": logs,
        "success": float(np.mean([r["success"] for r in logs])),
        "regret": float(np.mean([r["info_regret"] for r in logs])),
        "clairvoyant_regret": float(np.mean([r["clairvoyant_regret"] for r in logs])),
        "replans": total_replans,
        "replan_action_changes": action_changes,
        **usage(t0),
    }


def run_world(root: Path, family: str, seed: int, p: dict, fp: str, phase: str, prior_root: Path = None):
    receipt = root / f"{family}_{seed}.json"
    if receipt.is_file():
        s = load(receipt)
        if s["fingerprint"] != fp:
            raise ValueError(f"Fingerprint mismatch for {receipt}")
        return receipt.name

    folder = root / (receipt.stem + "_" + uuid4().hex[:10])
    folder.mkdir()
    models = folder / "checkpoints"
    models.mkdir()
    ev = RPC(folder / "EXCHANGE.jsonl")
    summary = {}
    extra = {}
    try:
        ev.call("open", family=family, seed=seed)
        menu = ev.call("menu")["conditions"]
        hold = ev.call("hold", n=p["holdout_rows"])["inputs"]
        design_audit = ev.call("audit_design")

        if prior_root is None:
            w_rows = [ev.call("warm", stage=st, n=n)["rows"] for st, n in zip("ABC", p["warm_rows_per_stage"])]
            cal = ev.call("calibration", n=p["calibration_conditions"], repeats=p["calibration_repeats"])["rows"]
            probe = ev.call("d_probe", n=p["d_initial_probe_rows"])["rows"]
            tw = tstart()
            warm = Warm.train(seed, w_rows, cal, p["warm_training_steps"])
            warm_cost = usage(tw)
        else:
            prior = load(prior_root / receipt.name)
            if prior["fingerprint"] != fp:
                raise ValueError("Cannot mix different frozen contracts")
            src_dir = prior_root / prior["attempt"]
            warm = Warm(load(src_dir / "WARM.json"))
            probe = load(src_dir / "PROBE.json")
            warm_cost = prior["warm_cost"]

        atomic(folder / "WARM.json", warm.seal)
        atomic(folder / "PROBE.json", probe)
        ref_pool = [{"x": r["x"], "a": r["a"]} for r in warm.rows[::5]] + [{"x": m["x"], "a": m["a"]} for m in menu[::2]]
        summary["warm_cost"] = warm_cost
        summary["baseline_before_d"] = assess_core(ev, HypothesisCore(warm, [], use_archive=False), hold, "BEFORE_D")

        # --- PHASE 1: Dynamic Hypothesis Synthesis vs 8 Matched Rivals + 7 Causal Ablations ---
        if phase in ("diagnostic", "phase1"):
            acq_full, core_full = acquire_loop(
                ev, warm, models, p, menu, probe, ref_pool, "DYNAMIC_HYPOTHESIS_FULL",
                dynamic=True, policy="EXPECTED_FUTURE_LOSS_REDUCTION", budget=p["query_budget"], seed_offset=1,
            )
            all_d = probe + acq_full["acquired_rows"]
            # Evaluate DYNAMIC_HYPOTHESIS_FULL and all matched-capacity rivals on IDENTICAL D evidence!
            p1_arms = {}
            p1_arms["DYNAMIC_HYPOTHESIS_FULL"] = assess_core(ev, core_full, hold, "P1/DYNAMIC_HYPOTHESIS_FULL") | {
                "online_params": core_full.online_param_count(), "candidates": len(core_full.specs),
                "cpu_s": acq_full["cpu_s"], "synth_cpu_s": acq_full["synth_cpu_s"],
                "virtual_learning_cpu_s": acq_full["virtual_learning_cpu_s"], "final_sha": acq_full["final_sha"],
            }

            # 2. DYNAMIC_FORMATION_BLOCK (no dynamic hypotheses)
            t1 = tstart()
            c_blk = HypothesisCore(warm, [], use_archive=True, scope_aware_archive=True, seed_offset=2)
            for r in all_d:
                c_blk.update(r)
            p1_arms["DYNAMIC_FORMATION_BLOCK"] = assess_core(ev, c_blk, hold, "P1/DYNAMIC_FORMATION_BLOCK") | {
                "online_params": 0, "candidates": 0, "final_sha": checkpoint(models, c_blk.seal()), **usage(t1)
            }

            # 3. FIXED_TEMPLATE_MATCHED (exact same K=4 & 40 weights)
            t1 = tstart()
            c_fix = HypothesisCore(warm, fixed_matched_specs(p["matched_candidate_cap_k"]), use_archive=True, scope_aware_archive=True, seed_offset=3)
            for r in all_d:
                c_fix.update(r)
            p1_arms["FIXED_TEMPLATE_MATCHED"] = assess_core(ev, c_fix, hold, "P1/FIXED_TEMPLATE_MATCHED") | {
                "online_params": c_fix.online_param_count(), "candidates": len(c_fix.specs),
                "final_sha": checkpoint(models, c_fix.seal()), **usage(t1)
            }

            # 4. RANDOM_STRUCTURE_MATCHED (exact same K=4 & primitive space)
            t1 = tstart()
            rand_specs = random_matched_specs(np.random.default_rng(seed + 404), p["matched_candidate_cap_k"])
            c_rnd = HypothesisCore(warm, rand_specs, use_archive=True, scope_aware_archive=True, seed_offset=4)
            for r in all_d:
                c_rnd.update(r)
            p1_arms["RANDOM_STRUCTURE_MATCHED"] = assess_core(ev, c_rnd, hold, "P1/RANDOM_STRUCTURE_MATCHED") | {
                "online_params": c_rnd.online_param_count(), "candidates": len(c_rnd.specs),
                "final_sha": checkpoint(models, c_rnd.seal()), **usage(t1)
            }

            # 5. GENERIC_FEATURE_SEARCH (OMP)
            pred_omp, meta_omp = fit_generic_feature_search(warm, all_d, hold, max_terms=8)
            p1_arms["GENERIC_FEATURE_SEARCH"] = ev.call("score", arm="P1/GENERIC_FEATURE_SEARCH", predict=pred_omp.tolist()) | meta_omp

            # 6. ADAPTIVE_NEURAL (Huber + replay)
            pred_nn, meta_nn = fit_adaptive_neural(warm, all_d, hold, steps=p["adaptive_neural_steps"])
            p1_arms["ADAPTIVE_NEURAL"] = ev.call("score", arm="P1/ADAPTIVE_NEURAL", predict=pred_nn.tolist()) | meta_nn

            # 7. GENERIC_MODEL_ENSEMBLE (K=4 general Ridge ensemble)
            t1 = tstart()
            c_ens = build_generic_model_ensemble(warm, seed_offset=7)
            for r in all_d:
                c_ens.update(r)
            p1_arms["GENERIC_MODEL_ENSEMBLE"] = assess_core(ev, c_ens, hold, "P1/GENERIC_MODEL_ENSEMBLE") | {
                "online_params": c_ens.online_param_count(), "candidates": len(c_ens.specs),
                "final_sha": checkpoint(models, c_ens.seal()), **usage(t1)
            }

            # 8. SYMBOLIC_REGRESSION_MATCHED
            pred_sr, meta_sr = fit_symbolic_regression_matched(warm, all_d, hold, max_k=p["matched_candidate_cap_k"])
            p1_arms["SYMBOLIC_REGRESSION_MATCHED"] = ev.call("score", arm="P1/SYMBOLIC_REGRESSION_MATCHED", predict=pred_sr.tolist()) | meta_sr

            # --- 7 Causal Ablations of Dynamically Formed Top Hypothesis (Section 6) ---
            dyn_names = [sp["name"] for sp in core_full.specs]
            sup = core_full.empirical_support()
            dyn_sups = [(float(sup[core_full.modes.index(nm)]), nm) for nm in dyn_names]
            dyn_sups.sort(reverse=True)
            top_dyn = dyn_sups[0][1]
            irrel_dyn = dyn_sups[-1][1]

            ablations = {}
            # (a) Formation block (already computed above)
            ablations["FORMATION_BLOCK"] = {"mse": p1_arms["DYNAMIC_FORMATION_BLOCK"]["mse"], "blocked": dyn_names}
            # (b) Query path only block: allow dynamic formation, but block top_dyn from query selection ONLY,
            #     then evaluate final prediction WITH full dynamic core on the resulting evidence!
            acq_qb, c_qb = acquire_loop(
                ev, warm, models, p, menu, probe, ref_pool, "ABL/QUERY_PATH_BLOCK",
                dynamic=True, policy="EXPECTED_FUTURE_LOSS_REDUCTION", budget=p["query_budget"],
                blocked_names=[acq_full["specs_initial"][0]["name"]], seed_offset=1,
            )
            ablations["QUERY_PATH_ONLY_BLOCK"] = {
                "mse": assess_core(ev, c_qb, hold, "ABL/QUERY_PATH_ONLY_BLOCK")["mse"],
                "queries_differ_from_full": [t.get("id") for t in acq_qb["trace"]] != [t.get("id") for t in acq_full["trace"]],
                "blocked_initial_spec": acq_full["specs_initial"][0]["name"],
            }
            # (c) Final prediction path only block (block top_dyn at prediction time only)
            ablations["FINAL_PRED_ONLY_BLOCK"] = {
                "mse": assess_core(ev, core_full, hold, "ABL/FINAL_PRED_ONLY_BLOCK", blocked_names=[top_dyn])["mse"],
                "blocked": top_dyn,
            }
            # (d) Irrelevant (lowest-support) dynamic hypothesis block
            ablations["IRRELEVANT_HYP_BLOCK"] = {
                "mse": assess_core(ev, core_full, hold, "ABL/IRRELEVANT_HYP_BLOCK", blocked_names=[irrel_dyn])["mse"],
                "blocked": irrel_dyn,
            }
            # (e) Equal-complexity random structure swap for top_dyn ONLY
            swapped_specs = [
                (rand_specs[0] if sp["name"] == top_dyn else sp) for sp in core_full.specs
            ]
            c_swap = HypothesisCore(warm, swapped_specs, use_archive=True, scope_aware_archive=True, seed_offset=1)
            for r in all_d:
                c_swap.update(r)
            ablations["EQUAL_COMPLEXITY_RANDOM_SWAP"] = {
                "mse": assess_core(ev, c_swap, hold, "ABL/RANDOM_SWAP")["mse"],
                "replaced": top_dyn,
            }
            # (f) Exact original hypothesis restore (verify SHA-256 identical!)
            c_rest = HypothesisCore.restore(warm, load(models / (acq_full["final_sha"] + ".json")))
            assert c_rest.seal()["sha256"] == acq_full["final_sha"]
            ablations["EXACT_ORIGINAL_RESTORE"] = {
                "mse": assess_core(ev, c_rest, hold, "ABL/EXACT_RESTORE")["mse"],
                "sha_exact_match": True,
                "sha256": c_rest.seal()["sha256"],
            }
            # (g) Equal-budget retrain without top_dyn (remaining 3 dynamic specs retrained on all_d)
            rem_specs = [sp for sp in core_full.specs if sp["name"] != top_dyn]
            c_ret = HypothesisCore(warm, rem_specs, use_archive=True, scope_aware_archive=True, seed_offset=1)
            for r in all_d:
                c_ret.update(r)
            ablations["EQUAL_BUDGET_RETRAIN"] = {
                "mse": assess_core(ev, c_ret, hold, "ABL/EQUAL_BUDGET_RETRAIN")["mse"],
                "removed": top_dyn,
            }

            summary["phase1"] = p1_arms
            summary["phase1_ablations"] = ablations
            extra["phase1_acq"] = acq_full

        # --- PHASE 2: 2x2 Factorial + 6 Inquiry Policies + Expected-vs-Realized + Crossover ---
        if phase in ("diagnostic", "phase2"):
            # 2x2 Factorial (exact same K=4 capacity, budget=8)
            f_arms = {}
            f_specs = [
                ("STATIC_DISAGREEMENT", False, "ENSEMBLE_DISAGREEMENT", 11),
                ("STATIC_EVOI", False, "EXPECTED_FUTURE_LOSS_REDUCTION", 12),
                ("DYNAMIC_DISAGREEMENT", True, "ENSEMBLE_DISAGREEMENT", 13),
                ("DYNAMIC_EVOI", True, "EXPECTED_FUTURE_LOSS_REDUCTION", 14),
            ]
            f_acqs = {}
            for name, dyn, pol, so in f_specs:
                acq, cr = acquire_loop(ev, warm, models, p, menu, probe, ref_pool, f"P2/{name}", dynamic=dyn, policy=pol, budget=p["query_budget"], seed_offset=so)
                f_acqs[name] = acq
                f_arms[name] = assess_core(ev, cr, hold, f"P2/{name}") | {
                    "cpu_s": acq["cpu_s"], "synth_cpu_s": acq["synth_cpu_s"],
                    "virtual_learning_cpu_s": acq["virtual_learning_cpu_s"], "n_queries": acq["n_queries"],
                    "evidence_sha256": acq["evidence_sha256"],
                }

            # All 6 Inquiry Policies on dynamic core
            pol_arms = {}
            pol_acqs = {
                "EXPECTED_FUTURE_LOSS_REDUCTION": f_acqs["DYNAMIC_EVOI"],
                "ENSEMBLE_DISAGREEMENT": f_acqs["DYNAMIC_DISAGREEMENT"],
            }
            pol_arms["EXPECTED_FUTURE_LOSS_REDUCTION"] = f_arms["DYNAMIC_EVOI"]
            pol_arms["ENSEMBLE_DISAGREEMENT"] = f_arms["DYNAMIC_DISAGREEMENT"]
            for pol, so in (
                ("RANDOM_QUERY", 15),
                ("H013_NOISE_NORMALIZED", 16),
                ("EXPECTED_INFORMATION_GAIN", 17),
                ("NO_QUERY", 18),
            ):
                acq, cr = acquire_loop(ev, warm, models, p, menu, probe, ref_pool, f"P2/{pol}", dynamic=True, policy=pol, budget=p["query_budget"], seed_offset=so)
                pol_acqs[pol] = acq
                pol_arms[pol] = assess_core(ev, cr, hold, f"P2/{pol}") | {
                    "cpu_s": acq["cpu_s"], "virtual_learning_cpu_s": acq["virtual_learning_cpu_s"],
                    "n_queries": acq["n_queries"], "evidence_sha256": acq["evidence_sha256"],
                }

            # Evidence Crossover: 4 sources x 4 receivers (uncapped + 0.12s matched CPU cap!)
            x_sources = {
                "SRC_DYNAMIC_EVOI": probe + f_acqs["DYNAMIC_EVOI"]["acquired_rows"],
                "SRC_STATIC_EVOI": probe + f_acqs["STATIC_EVOI"]["acquired_rows"],
                "SRC_ENSEMBLE_DISAGREE": probe + f_acqs["DYNAMIC_DISAGREEMENT"]["acquired_rows"],
                "SRC_RANDOM": probe + pol_acqs["RANDOM_QUERY"]["acquired_rows"],
            }
            crossover = {}
            crossover_capped = {}
            for src_nm, d_rows in x_sources.items():
                crossover[src_nm] = {}
                crossover_capped[src_nm] = {}
                for capped, dest in ((False, crossover[src_nm]), (True, crossover_capped[src_nm])):
                    cap = p["matched_cpu_cap_s"] if capped else p["arm_cpu_cap_s"]
                    tag = "CAP" if capped else "FULL"
                    # Receiver 1: DYNAMIC_HYPOTHESIS_FULL
                    t1 = tstart()
                    stop = t1[0] + cap
                    sp_d, _ = synthesize_hypotheses(warm, d_rows[: p["d_initial_probe_rows"]], max_k=p["matched_candidate_cap_k"])
                    c1 = HypothesisCore(warm, sp_d, use_archive=True, scope_aware_archive=True, seed_offset=31)
                    hit1 = False
                    for r in d_rows:
                        if time.process_time() >= stop:
                            hit1 = True
                            break
                        c1.update(r)
                    dest["DYNAMIC_HYPOTHESIS_FULL"] = assess_core(ev, c1, hold, f"X/{tag}/{src_nm}/DYN") | {"hit_cap": hit1, "online_params": c1.online_param_count(), **usage(t1)}
                    # Receiver 2: FIXED_TEMPLATE_MATCHED
                    t1 = tstart()
                    stop = t1[0] + cap
                    c2 = HypothesisCore(warm, fixed_matched_specs(p["matched_candidate_cap_k"]), use_archive=True, scope_aware_archive=True, seed_offset=32)
                    hit2 = False
                    for r in d_rows:
                        if time.process_time() >= stop:
                            hit2 = True
                            break
                        c2.update(r)
                    dest["FIXED_TEMPLATE_MATCHED"] = assess_core(ev, c2, hold, f"X/{tag}/{src_nm}/FIX") | {"hit_cap": hit2, "online_params": c2.online_param_count(), **usage(t1)}
                    # Receiver 3: GENERIC_MODEL_ENSEMBLE
                    t1 = tstart()
                    stop = t1[0] + cap
                    c3 = build_generic_model_ensemble(warm, seed_offset=33)
                    hit3 = False
                    for r in d_rows:
                        if time.process_time() >= stop:
                            hit3 = True
                            break
                        c3.update(r)
                    dest["GENERIC_MODEL_ENSEMBLE"] = assess_core(ev, c3, hold, f"X/{tag}/{src_nm}/ENS") | {"hit_cap": hit3, "online_params": c3.online_param_count(), **usage(t1)}
                    # Receiver 4: ADAPTIVE_NEURAL
                    t1 = tstart()
                    pred_nn, meta_nn = fit_adaptive_neural(warm, d_rows, hold, steps=p["adaptive_neural_steps"], cutoff=t1[0] + cap)
                    dest["ADAPTIVE_NEURAL"] = ev.call("score", arm=f"X/{tag}/{src_nm}/NN", predict=pred_nn.tolist()) | meta_nn

            # Post-episode EVALUATOR-ONLY realized query value diagnostic (NEVER visible during inquiry!)
            oracle_truth = ev.call("oracle_menu_truth")
            hold_y = np.asarray(oracle_truth["hold_truth"], dtype=float)
            menu_y0 = oracle_truth["menu_obs0"]
            # Reconstruct exact step-0 dynamic core before query 0
            c0 = HypothesisCore.restore(warm, load(models / (f_acqs["DYNAMIC_EVOI"]["initial_sha"] + ".json")))
            base_mse_0 = float(np.mean((c0.forecast(hold)["mean"] - hold_y) ** 2))
            realized_gains = []
            for idx, m in enumerate(menu):
                c_tmp = HypothesisCore.restore(warm, c0.seal())
                c_tmp.update({"x": m["x"], "a": m["a"], "y": menu_y0[idx]})
                mse_after = float(np.mean((c_tmp.forecast(hold)["mean"] - hold_y) ** 2))
                realized_gains.append(base_mse_0 - mse_after)

            expected_vs_realized = {
                "base_mse_step0": base_mse_0,
                "evoi_scores_step0": f_acqs["DYNAMIC_EVOI"]["first_step_scores"],
                "eig_scores_step0": pol_acqs["EXPECTED_INFORMATION_GAIN"]["first_step_scores"],
                "disagree_scores_step0": f_acqs["DYNAMIC_DISAGREEMENT"]["first_step_scores"],
                "h013_scores_step0": pol_acqs["H013_NOISE_NORMALIZED"]["first_step_scores"],
                "realized_mse_reduction_step0": realized_gains,
                "oracle_best_id": int(np.argmax(realized_gains)),
                "oracle_best_gain": float(np.max(realized_gains)),
                "evoi_chosen_id": int(np.argmax(f_acqs["DYNAMIC_EVOI"]["first_step_scores"])),
                "evoi_realized_gain": float(realized_gains[int(np.argmax(f_acqs["DYNAMIC_EVOI"]["first_step_scores"]))]),
                "disagree_realized_gain": float(realized_gains[int(np.argmax(f_acqs["DYNAMIC_DISAGREEMENT"]["first_step_scores"]))]),
                "h013_realized_gain": float(realized_gains[int(np.argmax(pol_acqs["H013_NOISE_NORMALIZED"]["first_step_scores"]))]),
            }

            summary["phase2_factorial"] = f_arms
            summary["phase2_policies"] = pol_arms
            summary["phase2_crossover"] = crossover
            summary["phase2_crossover_capped"] = crossover_capped
            summary["phase2_expected_vs_realized"] = expected_vs_realized
            extra["phase2_acqs"] = {k: v for k, v in (f_acqs | pol_acqs).items()}

        # --- PHASE 3: Autonomous Stopping & Query Cost ---
        if phase in ("diagnostic", "phase3"):
            p3 = {}
            c_cost = p["query_cost_equiv_mse"]
            for arm_nm, pol, bgt, allow_rep, so in (
                ("FIXED_8", "EXPECTED_FUTURE_LOSS_REDUCTION", p["query_budget"], False, 41),
                ("FIXED_3", "EXPECTED_FUTURE_LOSS_REDUCTION", p["small_query_budget"], False, 42),
                ("NO_QUERY", "NO_QUERY", 0, False, 43),
                ("UNCERTAINTY_THRESHOLD_STOP", "UNCERTAINTY_THRESHOLD_STOP", p["query_budget"], False, 44),
                ("EVOI_STOP", "EVOI_STOP", p["query_budget"], False, 45),
                ("EVOI_STOP_WITH_REPEATS", "EVOI_STOP", p["query_budget"], True, 46),
            ):
                acq, cr = acquire_loop(ev, warm, models, p, menu, probe, ref_pool, f"P3/{arm_nm}", dynamic=True, policy=pol, budget=bgt, allow_repeats=allow_rep, seed_offset=so)
                sc = assess_core(ev, cr, hold, f"P3/{arm_nm}")
                p3[arm_nm] = sc | {
                    "n_queries": acq["n_queries"],
                    "repeat_queries": acq["repeat_queries"],
                    "stopped_early": acq["stopped_early"],
                    "stop_reason": acq["stop_reason"],
                    "total_utility_cost": float(sc["mse"] + c_cost * acq["n_queries"]),
                    "cpu_s": acq["cpu_s"],
                    "virtual_learning_cpu_s": acq["virtual_learning_cpu_s"],
                }
            # Cost-matched random baseline using exact same query count as EVOI_STOP!
            n_match = p3["EVOI_STOP"]["n_queries"]
            acq_cm, cr_cm = acquire_loop(ev, warm, models, p, menu, probe, ref_pool, "P3/COST_MATCHED_RANDOM", dynamic=True, policy="RANDOM_QUERY", budget=n_match, seed_offset=47)
            sc_cm = assess_core(ev, cr_cm, hold, "P3/COST_MATCHED_RANDOM")
            p3["COST_MATCHED_RANDOM"] = sc_cm | {
                "n_queries": acq_cm["n_queries"],
                "repeat_queries": 0,
                "stopped_early": False,
                "stop_reason": None,
                "total_utility_cost": float(sc_cm["mse"] + c_cost * acq_cm["n_queries"]),
                "cpu_s": acq_cm["cpu_s"],
            }
            # Per-step MSE curve on FIXED_8 evidence (0..8 queries)
            acq_f8, _ = acquire_loop(ev, warm, models, p, menu, probe, ref_pool, "P3/CURVE_SRC", dynamic=True, policy="EXPECTED_FUTURE_LOSS_REDUCTION", budget=p["query_budget"], seed_offset=41)
            curve_core = HypothesisCore(warm, acq_f8["specs_initial"], use_archive=True, scope_aware_archive=True, seed_offset=41)
            for r in probe:
                curve_core.update(r)
            curve = [assess_core(ev, curve_core, hold, "P3/CURVE_0")["mse"]]
            for k_i, r in enumerate(acq_f8["acquired_rows"], 1):
                curve_core.update(r)
                curve.append(assess_core(ev, curve_core, hold, f"P3/CURVE_{k_i}")["mse"])
            summary["phase3"] = p3
            summary["phase3_query_curve"] = curve

        # --- PHASE 4: Learned Applicability Scope & Past Knowledge (8 Comparisons) ---
        if phase in ("diagnostic", "phase4"):
            # Use shared D evidence (probe + 6 EVOI queries) for clean controlled scope comparison
            acq_s, _ = acquire_loop(ev, warm, models, p, menu, probe, ref_pool, "P4/SHARED_EVIDENCE", dynamic=True, policy="EXPECTED_FUTURE_LOSS_REDUCTION", budget=6, seed_offset=60)
            d_rows = probe + acq_s["acquired_rows"]
            sp_dyn, _ = synthesize_hypotheses(warm, probe, max_k=p["matched_candidate_cap_k"])
            p4 = {}

            # 1. SCOPE_AWARE_REUSE
            t1 = tstart()
            c_sc = HypothesisCore(warm, sp_dyn, use_archive=True, scope_aware_archive=True, seed_offset=61)
            for r in d_rows:
                c_sc.update(r)
            sc_sha = checkpoint(models, c_sc.seal())
            p4["SCOPE_AWARE_REUSE"] = assess_core(ev, c_sc, hold, "P4/SCOPE_AWARE_REUSE") | {"sha256": sc_sha, **usage(t1)}

            # 2. GLOBAL_REUSE (unconditional archive reuse, scope_aware=False)
            t1 = tstart()
            c_gl = HypothesisCore(warm, sp_dyn, use_archive=True, scope_aware_archive=False, seed_offset=61)
            for r in d_rows:
                c_gl.update(r)
            p4["GLOBAL_REUSE"] = assess_core(ev, c_gl, hold, "P4/GLOBAL_REUSE") | usage(t1)

            # 3. MEMORY_BLOCK (no archived model)
            t1 = tstart()
            c_mb = HypothesisCore(warm, sp_dyn, use_archive=False, scope_aware_archive=False, seed_offset=61)
            for r in d_rows:
                c_mb.update(r)
            p4["MEMORY_BLOCK"] = assess_core(ev, c_mb, hold, "P4/MEMORY_BLOCK") | usage(t1)

            # 4. CONTENT_PERTURB (archive content swapped, scope intact!)
            t1 = tstart()
            c_cp = HypothesisCore(warm, sp_dyn, use_archive=True, scope_aware_archive=True, archive_content="swap", seed_offset=61)
            for r in d_rows:
                c_cp.update(r)
            p4["CONTENT_PERTURB"] = assess_core(ev, c_cp, hold, "P4/CONTENT_PERTURB") | usage(t1)

            # 5. SCOPE_ONLY_PERTURB (archive content intact, ONLY scope perturbed!)
            t1 = tstart()
            c_sp = HypothesisCore(warm, sp_dyn, use_archive=True, scope_aware_archive=True, perturb_archive_scope=True, seed_offset=61)
            for r in d_rows:
                c_sp.update(r)
            p4["SCOPE_ONLY_PERTURB"] = assess_core(ev, c_sp, hold, "P4/SCOPE_ONLY_PERTURB") | usage(t1)

            # 6. EXACT_RESTORE (exact SHA restore of SCOPE_AWARE_REUSE)
            t1 = tstart()
            c_rs = HypothesisCore.restore(warm, load(models / (sc_sha + ".json")))
            assert c_rs.seal()["sha256"] == sc_sha
            p4["EXACT_RESTORE"] = assess_core(ev, c_rs, hold, "P4/EXACT_RESTORE") | {"sha_exact_match": True, **usage(t1)}

            # 7. EXPERIENCE_REPLAY (general Huber replay neural net)
            pred_rep, meta_rep = fit_adaptive_neural(warm, d_rows, hold, steps=p["adaptive_neural_steps"])
            p4["EXPERIENCE_REPLAY"] = ev.call("score", arm="P4/EXPERIENCE_REPLAY", predict=pred_rep.tolist()) | meta_rep

            # 8. LOCAL_OOD_REGRESSION (kNN OOD + local kernel regression)
            pred_ood, meta_ood = fit_local_ood_regression(warm, d_rows, hold)
            p4["LOCAL_OOD_REGRESSION"] = ev.call("score", arm="P4/LOCAL_OOD_REGRESSION", predict=pred_ood.tolist()) | meta_ood

            summary["phase4"] = p4

        # --- PHASE 5 (Gated): End-to-End Sequential Discovery + Closed-Loop Goal Execution ---
        if phase == "phase5":
            # Single Core instance: Warm -> D probe -> Failure -> Dynamic Synthesis -> EVOI_STOP -> Online Goals
            acq_e2e, cr_e2e = acquire_loop(
                ev, warm, models, p, menu, probe, ref_pool, "P5/E2E_DYNAMIC_EVOI_STOP",
                dynamic=True, policy="EVOI_STOP", budget=p["query_budget"], allow_repeats=True, seed_offset=81,
            )
            acq_stat, cr_stat = acquire_loop(
                ev, warm, models, p, menu, probe, ref_pool, "P5/STATIC_DISAGREE_FIXED8",
                dynamic=False, policy="ENSEMBLE_DISAGREEMENT", budget=p["query_budget"], allow_repeats=False, seed_offset=82,
            )
            acq_rnd, cr_rnd = acquire_loop(
                ev, warm, models, p, menu, probe, ref_pool, "P5/RANDOM_FIXED8",
                dynamic=True, policy="RANDOM_QUERY", budget=p["query_budget"], allow_repeats=False, seed_offset=83,
            )
            p5 = {}
            for nm, acq, cr in (
                ("E2E_DYNAMIC_EVOI_STOP", acq_e2e, cr_e2e),
                ("STATIC_DISAGREE_FIXED8", acq_stat, cr_stat),
                ("RANDOM_FIXED8", acq_rnd, cr_rnd),
            ):
                sc = assess_core(ev, cr, hold, f"P5/{nm}")
                gl = online_goals(ev, p, f"P5/{nm}", cr)
                p5[nm] = sc | gl | {
                    "n_queries": acq["n_queries"],
                    "stopped_early": acq["stopped_early"],
                    "stop_reason": acq["stop_reason"],
                    "acq_cpu_s": acq["cpu_s"],
                    "total_utility_cost": float(sc["mse"] + p["query_cost_equiv_mse"] * acq["n_queries"]),
                }
            summary["phase5"] = p5
            extra["phase5_trace"] = {
                "warm_sha": warm.seal["sha256"],
                "probe_sha": digest(probe),
                "e2e_acq": acq_e2e,
            }

        atomic(folder / "EXTRA.json", extra)
        perf = ev.call("cost")
    except Exception:
        import traceback
        (folder / "FAILED.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        ev.close()

    files = {str(q.relative_to(folder).as_posix()): sha(q.read_bytes()) for q in folder.rglob("*") if q.is_file()}
    summary |= {
        "family": family,
        "seed": seed,
        "phase": phase,
        "fingerprint": fp,
        "attempt": folder.name,
        "files": files,
        "evaluator": perf,
        "design_audit": design_audit,
    }
    atomic(receipt, summary)
    return receipt.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("diagnostic", "phase1", "phase2", "phase3", "phase4", "phase5"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    p = load(PKG / "H014_PROTOCOL.json")
    audited = load(args.audit)
    expected_roots = sorted(s for sec in ("tuning", "families") for xs in p[sec].values() for s in xs)
    assert audited["passed"] and audited["roots"] == expected_roots, "Seed audit mismatch!"

    code = {f.name: sha(f.read_bytes()) for f in sorted(PKG.glob("*.py"))}
    fp = digest({"sources": code, "protocol": p, "python": sys.version})

    out = args.out / args.phase
    out.mkdir(parents=True, exist_ok=True)
    prior_root = None
    if args.phase in ("phase2", "phase3", "phase4", "phase5"):
        prior_root = args.out / "phase1"
        assert load(prior_root / "COMPLETE.json")["fingerprint"] == fp, "Phase 1 frozen fingerprint mismatch!"

    lock = out / "ACTIVE.lock"
    with lock.open("x") as f:
        f.write(str(os.getpid()))
    try:
        t0 = time.perf_counter()
        table = p["tuning"] if args.phase == "diagnostic" else p["families"]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(run_world, out, fam, sd, p, fp, args.phase, prior_root) for fam, sds in table.items() for sd in sds]
            results = [f.result() for f in futs]
        atomic(out / "COMPLETE.json", {"worlds": results, "fingerprint": fp, "hashes": code, "wall_s": time.perf_counter() - t0})
        print(args.phase, len(results), round(time.perf_counter() - t0, 2), fp[:16], flush=True)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
